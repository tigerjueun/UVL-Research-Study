# <Practice 10: CNN Architecture & Classification>
# 1. CNN Architecture
# -> Input => Conv => Activation => Pooling => Flatten => FC -> Logits
# -> Learnsble params: Conv2d & Linear
# 
# 2. Flatten & Fully Connected
#   1) Flatten: 다차원 Tensor를 벡터(2D)로 변환     ->  (N,C,H,W) => (N, C*H*W)
#   2) Fully Connected Layer: 모든 입력 특징을 연결하여 새로운 특징 또는 예측값 생성
# 
# 3. Logits & Softmax
# -> Logits: 정규화되지 않은 Class별 출력 점수
# -> Softmax Output Sum = 1
# 
# 4. Cross Entropy Loss
# -> Pytorch CrossEntropyLLoss에는 Raw Logits를 입력
# 
# 5. Trainning Pipeline
# -> Forward => Loss => Backward => Optimizer Step => Repeaet
# 
# 6. Evaluation
# -> Accuracy = (N_correct / N_total)*100
# -> model.eval() + torch.no_grad()



import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

import matplotlib.pyplot as plt
from pathlib import Path


# 1. Hyperparameters
torch.manual_seed(42)

batch_size = 64
epochs = 2
learning_rate = 0.001

device = torch.device("cpu")


# 2. Directory settings
lecture_dir = (
    Path(__file__).resolve().parent.parent
)

result_dir = lecture_dir / "results"
result_dir.mkdir(exist_ok=True)

# Store dataset outside the Git repository
data_dir = Path.home() / ".cache" / "uvl_datasets"


# 3. Image preprocessing
transform = transforms.ToTensor()


# 4. Load MNIST dataset
train_dataset = datasets.MNIST(
    root=str(data_dir),
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root=str(data_dir),
    train=False,
    download=True,
    transform=transform
)

# Use a random subset for fast CPU training
indices = torch.randperm(
    len(train_dataset)
)[:10000].tolist()

train_dataset = Subset(
    train_dataset, indices
)


# 5. DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)


# 6. Define CNN architecture
model = nn.Sequential(

    # Input: (N, 1, 28, 28)
    nn.Conv2d(
        1, 32, 3,
        padding=1
    ),

    nn.ReLU(),

    nn.MaxPool2d(2, stride=2),

    # Shape: (N, 32, 14, 14)
    nn.Conv2d(
        32, 64, 3,
        padding=1
    ),

    nn.ReLU(),

    nn.MaxPool2d(2, stride=2),

    # Shape: (N, 64, 7, 7)
    nn.Flatten(start_dim=1),

    # Shape: (N, 3136)
    nn.Linear(64 * 7 * 7, 128),

    nn.ReLU(),

    # Output: (N, 10)
    nn.Linear(128, 10)

).to(device)


# 7. Model information
print("===== CNN Architecture =====")
print(model)

print(
    "Total Parameters:",
    sum(p.numel() for p in model.parameters())
)


# 8. Verify layer shapes
print("\n===== Tensor Shapes =====")

dummy = torch.zeros(
    1, 1, 28, 28
).to(device)

with torch.no_grad():

    for layer in model:

        dummy = layer(dummy)

        print(
            layer.__class__.__name__,
            tuple(dummy.shape)
        )


# 9. Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# 10. Training history
loss_history = []
accuracy_history = []


# 11. Training loop
for epoch in range(epochs):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(
        train_loader
    ):

        images = images.to(device)
        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward propagation
        logits = model(images)

        # Loss calculation
        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Parameter update
        optimizer.step()

        # Training statistics
        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = logits.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        if (batch_idx + 1) % 50 == 0:

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_idx + 1}/"
                f"{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    loss_history.append(epoch_loss)
    accuracy_history.append(epoch_accuracy)

    print(
        f"\nEpoch {epoch + 1} Complete | "
        f"Loss: {epoch_loss:.4f} | "
        f"Accuracy: {epoch_accuracy:.2f}%\n"
    )


# 12. Test evaluation
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        predictions = logits.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

test_accuracy = 100 * correct / total

print("===== Test Results =====")
print(f"Test Accuracy: {test_accuracy:.2f}%")


# 13. Training curves
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4)
)

steps = range(1, epochs + 1)

axes[0].plot(
    steps, loss_history,
    marker="o"
)

axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")

axes[1].plot(
    steps, accuracy_history,
    marker="o"
)

axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")

for ax in axes:
    ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    result_dir / "10_training_curves.png",
    dpi=150,
    bbox_inches="tight"
)


# 14. Visualize predictions
images, labels = next(iter(test_loader))

with torch.no_grad():

    logits = model(images.to(device))

    predictions = logits.argmax(dim=1).cpu()

fig, axes = plt.subplots(
    2, 5, figsize=(12, 5)
)

for i, ax in enumerate(axes.ravel()):

    ax.imshow(
        images[i].squeeze(),
        cmap="gray"
    )

    pred = predictions[i].item()
    true = labels[i].item()

    ax.set_title(
        f"Pred: {pred}\nTrue: {true}",
        color="green" if pred == true else "red"
    )

    ax.axis("off")

fig.tight_layout()

fig.savefig(
    result_dir / "10_cnn_predictions.png",
    dpi=150,
    bbox_inches="tight"
)


# 15. Save trained weights outside repository
model_path = data_dir / "lecture02_mnist_cnn.pth"

torch.save(
    model.state_dict(),
    model_path
)

print("Model saved:", model_path)

plt.show()
