import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import numpy as np

class OverfittingCNN(nn.Module):
    """
    A large Custom CNN designed without any form of regularization
    (No Batch Normalization, No Dropout) to demonstrate overfitting.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def main():
    print("=== Step 1: Observing Overfitting ===")
    
    # 1. No Data Augmentation, just normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    # Use a chunk of the dataset to force the model to overfit faster
    subset_indices = np.random.RandomState(42).permutation(len(train_dataset))[:10000]
    train_subset = torch.utils.data.Subset(train_dataset, subset_indices)
    
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OverfittingCNN().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 15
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
    
    print("\n[SIGNS OF OVERFITTING OBSERVED]")
    print(f"- Final Train Acc: {train_accs[-1]:.4f} (Very High)")
    print(f"- Final Val Acc:   {val_accs[-1]:.4f} (Stagnated/Low)")
    
    target_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    print("\nFinal Classification Report (Overfitted):")
    print(classification_report(all_targets, all_preds, target_names=target_names))
    
    # Saving initial weights to simulate fine-tuning lower layers next, if needed
    torch.save(model.state_dict(), "overfitted_cnn_weights.pth")

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_accs, label='Train Accuracy', color='blue')
    plt.plot(val_accs, label='Validation Accuracy', color='orange')
    plt.title('Accuracy: Severe Overfitting')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='orange')
    plt.title('Loss: Diverging curves')
    plt.legend()
    plt.savefig('overfitting_curves.png')
    print("Saved curves to 'overfitting_curves.png'")

if __name__ == '__main__':
    main()
# airplane       0.56      0.76      0.64      1000
  #automobile       0.88      0.69      0.77      1000
 #       bird       0.44      0.61      0.51      1000
 #        cat       0.43      0.46      0.44      1000
 #       deer       0.62      0.47      0.54      1000
 #        dog       0.55      0.52      0.54      1000
  #     horse       0.66      0.66      0.66      1000
  #      ship       0.73      0.75      0.74      1000
  #     truck       0.84      0.66      0.74      1000

  #  accuracy                           0.63     10000
  # macro avg       0.65      0.63      0.63     10000
#weighted avg       0.65      0.63      0.63     10000

