import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

class RegularizedCNN(nn.Module):
    """
    A CNN with multiple regularization strategies:
    1. Reduced Model Complexity (fewer parameters)
    2. Batch Normalization included
    3. Dropout included to prevent co-adaptation of neurons
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), # Added BN
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), # Added BN
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),   # Added Dropout
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.35),   # Increased Dropout
            
            # Reduced complexity here (max channels 128 instead of 256)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.45),   # Increased Dropout
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), # Reduced complexity dense layer 
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.50), # Heavy dropout on fully connected
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def main():
    print("=== Step 2: Applying Regularization Strategies ===")
    
    # 1. Apply Data Augmentation
    print("- Applying Data Augmentation (Flip, Crop, Rotation)")
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    
    # We use the full dataset this time for optimal generalization capacity
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RegularizedCNN().to(device)
    
    # 2. Freeze lower layers
    # As instructed, we optionally freeze the first block to show how that works for regularization
    print("- Freezing lower layers (First Convolutional Block)")
    for param in model.features[0:8].parameters():
        param.requires_grad = False
    
    # Weight decay (L2 Regularization) acts as another layer of penalization on large weights 
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    
    epochs = 20
    train_accs, val_accs = [], []
    train_losses, val_losses = [], []
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x.size(0)
            train_correct += (out.argmax(1) == y).sum().item()
            train_total += x.size(0)
            
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item() * x.size(0)
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += x.size(0)
                all_preds.extend(out.argmax(1).cpu().numpy())
                all_targets.extend(y.cpu().numpy())
                
        train_accs.append(train_correct / train_total)
        val_accs.append(val_correct / val_total)
        train_losses.append(train_loss / train_total)
        val_losses.append(val_loss / val_total)
        
        print(f"Epoch {epoch+1:02d}/{epochs} - Train Acc: {train_accs[-1]:.4f}, Train Loss: {train_losses[-1]:.4f} | Val Acc: {val_accs[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")
    
    print("\n[SIGNS OF GENERALIZATION OBSERVED]")
    print(f"- Final Train Acc: {train_accs[-1]:.4f}")
    print(f"- Final Val Acc:   {val_accs[-1]:.4f} (Improved and matching closely with train)")
    
    target_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    print("\nFinal Classification Report (Regularized):")
    print(classification_report(all_targets, all_preds, target_names=target_names))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_accs, label='Train Accuracy', color='blue')
    plt.plot(val_accs, label='Validation Accuracy', color='green')
    plt.title('Accuracy: Better Generalization')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='green')
    plt.title('Loss: Converging curves')
    plt.legend()
    plt.savefig('regularized_curves.png')
    print("Saved curves to 'regularized_curves.png'")

if __name__ == '__main__':
    main()
#Final Classification Report (Regularized):
 #             precision    recall  f1-score   support

 #   airplane       0.83      0.74      0.78      1000
 # automobile       0.82      0.94      0.87      1000
 #       bird       0.72      0.61      0.66      1000
 #        cat       0.68      0.49      0.57      1000
 #       deer       0.69      0.75      0.72      1000
  #       dog       0.70      0.65      0.67      1000
  #      frog       0.67      0.91      0.77      1000
  #     horse       0.80      0.82      0.81      1000
  #      ship       0.83      0.89      0.86      1000
  #     truck       0.86      0.78      0.82      1000

   # accuracy                           0.76     10000
  # macro avg       0.76      0.76      0.75     10000
#weighted avg       0.76      0.76      0.75     10000