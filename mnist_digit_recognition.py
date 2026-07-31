"""
Handwritten Digit Recognition using the MNIST Dataset
CSC 821 — Module 6 Assignment

Steps covered:
  1. Load the MNIST dataset and split into training / testing sets
  2. Preprocess: normalize pixel values to [0, 1] and reshape images
  3. Build and train a simple feedforward neural network
  4. Evaluate accuracy and loss on the test set
"""

import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

torch.manual_seed(SEED)


# ---------------------------------------------------------------------------
# 1. Load the MNIST dataset (train / test split provided by the dataset)
# ---------------------------------------------------------------------------
# ToTensor() converts PIL images to tensors and scales pixels from [0, 255]
# to [0.0, 1.0] — fulfilling the normalization requirement.
transform = transforms.Compose([
    transforms.ToTensor(),  # shape: (1, 28, 28), values in [0, 1]
])

train_dataset = datasets.MNIST(
    root=DATA_DIR, train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root=DATA_DIR, train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Device: {DEVICE}")
print(f"Training samples: {len(train_dataset)}")
print(f"Testing samples:  {len(test_dataset)}")
print(f"Image shape:      {train_dataset[0][0].shape}")  # (1, 28, 28)
print(f"Pixel range:      [{train_dataset[0][0].min():.1f}, {train_dataset[0][0].max():.1f}]")


# ---------------------------------------------------------------------------
# 2. Preprocess note
# ---------------------------------------------------------------------------
# Images arrive as (batch, 1, 28, 28) with values already in [0, 1].
# Inside the network we flatten each image to a 784-dimensional vector
# so a fully connected (dense) architecture can process them.


# ---------------------------------------------------------------------------
# 3. Build a simple neural network
# ---------------------------------------------------------------------------
class DigitClassifier(nn.Module):
    """Simple multilayer perceptron for MNIST digit classification."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),                 # (batch, 1, 28, 28) -> (batch, 784)
            nn.Linear(28 * 28, 128),      # hidden layer 1
            nn.ReLU(),
            nn.Linear(128, 64),           # hidden layer 2
            nn.ReLU(),
            nn.Linear(64, 10),            # output: 10 digit classes (0–9)
        )

    def forward(self, x):
        return self.network(x)


model = DigitClassifier().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("\nModel architecture:")
print(model)


# ---------------------------------------------------------------------------
# Train the model
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


print(f"\nTraining for {EPOCHS} epochs...")
history = {"train_loss": [], "train_acc": []}

for epoch in range(1, EPOCHS + 1):
    loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    history["train_loss"].append(loss)
    history["train_acc"].append(acc)
    print(f"  Epoch {epoch}/{EPOCHS}  |  Loss: {loss:.4f}  |  Accuracy: {acc:.2f}%")


# ---------------------------------------------------------------------------
# 4. Evaluate on the test set
# ---------------------------------------------------------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

print("\n" + "=" * 50)
print("TEST SET RESULTS")
print("=" * 50)
print(f"  Test Loss:     {test_loss:.4f}")
print(f"  Test Accuracy: {test_acc:.2f}%")
print("=" * 50)


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(range(1, EPOCHS + 1), history["train_loss"], marker="o")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, EPOCHS + 1), history["train_acc"], marker="o", color="green")
axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "training_curves.png"), dpi=120)
print("\nSaved training_curves.png")

# Show a few sample predictions
model.eval()
sample_images, sample_labels = next(iter(test_loader))
sample_images = sample_images[:10].to(DEVICE)
with torch.no_grad():
    preds = torch.argmax(model(sample_images), dim=1).cpu()

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(sample_images[i].cpu().squeeze(), cmap="gray")
    ax.set_title(f"True: {sample_labels[i]}  Pred: {preds[i]}")
    ax.axis("off")

plt.suptitle("Sample Predictions on Test Digits")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "sample_predictions.png"), dpi=120)
print("Saved sample_predictions.png")
print("\nDone.")
