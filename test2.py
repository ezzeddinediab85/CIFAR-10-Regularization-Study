import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import torch.nn.functional as F

iris = load_iris()
X = iris.data            
y = iris.target
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

def mixup_data(x, y, alpha=0.4, training=True):
    """
    Returns mixed inputs, pairs of targets, and lambda.
    Mixup is only applied if training is True and alpha > 0.
    """
    if not training or alpha <= 0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

class IrisNet(nn.Module):
    def __init__(self):
        super(IrisNet, self).__init__()
        self.hidden = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )
        self.output = nn.Linear(16, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x

# --- THE FIX: TRAINING WITH MIXUP BEGINS HERE ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = IrisNet().to(device)

X_train_tensor = X_train_tensor.to(device)
y_train_tensor = y_train_tensor.to(device)
X_test_tensor = X_test_tensor.to(device)
y_test_tensor = y_test_tensor.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

epochs = 20
print("\nStarting Training with Mixup Augmented Data...")

for epoch in range(epochs):
    model.train()
    
    # 1. We pass the training data through your new mixup_data function!
    mixed_X, y_a, y_b, lam = mixup_data(X_train_tensor, y_train_tensor, alpha=0.4, training=True)
    
    # 2. Forward Pass on the *mixed* data
    outputs = model(mixed_X)
    
    # 3. Calculate Mixup Loss
    # Because the data is blended by a ratio (lam), the loss must also be a blend of the two exact same ratios
    loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
    
    # 4. Backward Pass & Optimize
    optimizer.zero_grad()  
    loss.backward()        
    optimizer.step()       
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

# Evaluate the Model (No mixup during testing!)
model.eval() 
with torch.no_grad():
    # Evaluate on the clean, un-mixed test set
    test_outputs = model(X_test_tensor)
    test_loss = criterion(test_outputs, y_test_tensor)
    
    _, predicted = torch.max(test_outputs, 1)
    
    correct = (predicted == y_test_tensor).sum().item()
    test_acc = correct / y_test_tensor.size(0)

print(f"\nTest Loss: {test_loss.item():.4f}")
print(f"Test Accuracy: {test_acc:.4f}")