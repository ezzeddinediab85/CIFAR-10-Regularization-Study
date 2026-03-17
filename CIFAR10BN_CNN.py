import random
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


SEED = 42
EPOCHS = 50
BATCH_SIZE = 128
NUM_WORKERS = 2
NUM_CLASSES = 10
VALIDATION_SIZE = 10000
OUTPUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUTPUT_DIR / "data"
PREVIEW_PATH = OUTPUT_DIR / "cifar10_augmentation_preview.png"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def denormalize(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    image_tensor = image_tensor.cpu() * std + mean
    image_tensor = image_tensor.clamp(0, 1)
    return image_tensor.permute(1, 2, 0).numpy()


def preview_augmentations(dataset, transform) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("CIFAR-10: Original Images (Top) vs Augmented Images (Bottom)", fontsize=12)

    for idx in range(5):
        original_image, _ = dataset[idx]
        augmented_tensor = transform(original_image)

        axes[0, idx].imshow(np.array(original_image))
        axes[0, idx].set_title("Original")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(denormalize(augmented_tensor))
        axes[1, idx].set_title("Augmented")
        axes[1, idx].axis("off")

    plt.tight_layout()
    plt.savefig(PREVIEW_PATH, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


class CIFAR10DropoutCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.20),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.30),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.40),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.50),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def create_dataloaders():
    train_transform, eval_transform = build_transforms()

    preview_dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    preview_augmentations(preview_dataset, train_transform)

    full_train_augmented = datasets.CIFAR10(
        root=DATA_DIR, train=True, transform=train_transform, download=True
    )
    full_train_eval = datasets.CIFAR10(
        root=DATA_DIR, train=True, transform=eval_transform, download=False
    )
    test_dataset = datasets.CIFAR10(
        root=DATA_DIR, train=False, transform=eval_transform, download=True
    )

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(full_train_augmented), generator=generator).tolist()
    val_indices = indices[:VALIDATION_SIZE]
    train_indices = indices[VALIDATION_SIZE:]

    train_dataset = Subset(full_train_augmented, train_indices)
    val_dataset = Subset(full_train_eval, val_indices)

    use_cuda = torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": use_cuda,
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def run_epoch(model, dataloader, criterion, optimizer, device, scaler, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)

        if training:
            optimizer.zero_grad(set_to_none=True)

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if device.type == "cuda"
            else nullcontext()
        )

        with torch.set_grad_enabled(training):
            with autocast_context:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_examples += images.size(0)

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples
    return average_loss, accuracy


def train_model(model, train_loader, val_loader, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, scaler, training=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, scaler, training=False
        )
        
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    return history


def evaluate(model, dataloader, device):
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = run_epoch(
        model, dataloader, criterion, optimizer=None, device=device, scaler=None, training=False
    )
    return test_loss, test_acc


def print_dropout_summary():
    print("\nDropout placement")
    print("After conv block 1 (2 convs): p=0.20")
    print("After conv block 2 (2 convs): p=0.30")
    print("After conv block 3 (2 convs): p=0.40")
    print("Before final classifier: p=0.50")


def print_commentary(history, test_loss, test_acc):
    print("\nTraining summary")
    print(f"Final training loss:     {history['train_loss'][-1]:.4f}")
    print(f"Final training accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final validation loss:   {history['val_loss'][-1]:.4f}")
    print(f"Final validation acc:    {history['val_acc'][-1]:.4f}")
    print(f"Test loss:               {test_loss:.4f}")
    print(f"Test accuracy:           {test_acc:.4f}")

    print("\nBrief commentary")
    print(
        "I chose horizontal flipping, rotation, and color jitter because CIFAR-10 images are small and objects can "
        "appear with different orientations and lighting, so these augmentations add realistic variation without changing the class."
    )
    print(
        "Dropout is applied after each convolutional block and again before the final classifier to reduce overfitting by making the model rely on distributed features instead of memorizing the training set."
    )
    print(
        "The usual tradeoff is slightly slower or noisier convergence, but better generalization when the validation accuracy stays closer to the training accuracy."
    )


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader = create_dataloaders()
    print(f"Augmentation preview saved to: {PREVIEW_PATH}")

    model = CIFAR10DropoutCNN().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    print(model)
    print_dropout_summary()

    history = train_model(model, train_loader, val_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, device)
    print_commentary(history, test_loss, test_acc)


if __name__ == "__main__":
    main()

#Training summary
#Final training loss:     0.3525
#Final training accuracy: 0.8766
#Final validation loss:   0.3300
#Final validation acc:    0.8866
#Test loss:               0.3433
#Test accuracy:           0.8851

#Brief commentary
#I chose horizontal flipping, rotation, and color jitter because CIFAR-10 images are small and objects can appear with different orientations and lighting, so these augmentations add realistic variation without changing the class.
#Dropout is applied after each convolutional block and again before the final classifier to reduce overfitting by making the model rely on distributed features instead of memorizing the training set.
#The usual tradeoff is slightly slower or noisier convergence, but better generalization when the validation accuracy stays closer to the training accuracy.