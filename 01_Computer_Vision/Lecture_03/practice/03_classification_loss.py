# <Practice 03: Classification & Loss Function>
# 1. Problem Types
#   1) Regression                   => 연속적인 수치 예측
#   2) Binary Classification        => 두 class 중 하나를 선택
#   3) Multi-class Classification   => 여러 Class 중 하나를 선택
#   4) Multi-label Classification   => 여러 Class를 동시에 선택 가능
# 
# 2. Sigmoid & Softmax
#   1) Sigmoid: Independent Probability
#   2) Softmax: Relative Probability, Sum = 1
# 
# 3. Loss Functions
# -> MSE, BCE, Cross Entropy
# 
# 4. Label Encoding
# -> Class Index    => 1
# -> One-hot        => [0,1,0]
# -> Multi-hot      => [1,1,0]
# 
# 5. Model Output & Loss Selection
#   1) Regression   => Raw Value => MSE
#   2) BBinary      => Sigmoid   => BCE
#   3) Multi-class  => Softmax   => CE
#   4) Multi-label  => Sigmoid   => BCE
# -> BCEWithLogitsLoss 및 CrossEntropyLoss에는 Raw Logits 입력
# 
# 6. Cross Entropy Gradient
# -> 단일 데이터 기준. Batch 평균 Loss는 N으로 나누다.
# -> Input => Linear => Logits => Loss => Backpropagation => Parameter Update 


import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path


# =====================================
# 1. MSE Loss
# =====================================

prediction = torch.tensor([
    [3.0],
    [5.0],
    [8.0]
])

target = torch.tensor([
    [5.0],
    [7.0],
    [9.0]
])

mse = nn.MSELoss()

mse_loss = mse(prediction, target)

manual_mse = ((prediction - target) ** 2).mean()

print("===== MSE Loss =====")

print("Prediction Shape:", prediction.shape)
print("Target Shape:", target.shape)

print("PyTorch MSE:", mse_loss.item())
print("Manual MSE:", manual_mse.item())


# =====================================
# 2. Binary Cross Entropy
# =====================================

binary_logits = torch.tensor([
    [-2.0],
    [2.0],
    [1.0]
])

binary_labels = torch.tensor([
    [0.0],
    [1.0],
    [1.0]
])

binary_probs = torch.sigmoid(binary_logits)

bce = nn.BCELoss()
bce_logits = nn.BCEWithLogitsLoss()

loss_bce = bce(binary_probs, binary_labels)

loss_bce_logits = bce_logits(
    binary_logits,
    binary_labels
)

print("\n===== Binary Classification =====")

print("Logits:", binary_logits.flatten())
print("Probabilities:", binary_probs.flatten())
print("Labels:", binary_labels.flatten())

print("BCE Loss:", loss_bce.item())

print(
    "BCEWithLogits Loss:",
    loss_bce_logits.item()
)

print(
    "Same Result:",
    torch.allclose(loss_bce, loss_bce_logits)
)


# =====================================
# 3. Multi-class Classification
# =====================================

logits = torch.tensor([
    [1.0, 3.0, 2.0],
    [4.0, 1.0, 0.0],
    [0.0, 1.0, 3.0]
], requires_grad=True)

labels = torch.tensor(
    [1, 0, 2],
    dtype=torch.int64
)

probabilities = torch.softmax(
    logits,
    dim=1
)

criterion = nn.CrossEntropyLoss()

ce_loss = criterion(logits, labels)

print("\n===== Multi-class Classification =====")

print("Logits Shape:", logits.shape)
print("Labels Shape:", labels.shape)

print("Probabilities:")
print(probabilities.detach())

print("Probability Sum:")
print(probabilities.sum(dim=1).detach())

print("Cross Entropy Loss:", ce_loss.item())

predictions = logits.argmax(dim=1)

print("Predictions:", predictions)
print("Ground Truth:", labels)


# =====================================
# 4. One-hot Encoding
# =====================================

one_hot = F.one_hot(
    labels,
    num_classes=3
).float()

manual_ce = -(
    one_hot * torch.log(probabilities)
).sum(dim=1).mean()

print("\n===== One-hot Encoding =====")

print(one_hot)

print("Manual CE:", manual_ce.item())

print(
    "Same Result:",
    torch.allclose(ce_loss, manual_ce)
)


# =====================================
# 5. Cross Entropy Gradient
# =====================================

ce_loss.backward()

print("\n===== Gradient =====")

print(logits.grad)

manual_gradient = (
    probabilities.detach() - one_hot
) / labels.numel()

print(
    "Gradient Match:",
    torch.allclose(logits.grad, manual_gradient)
)


# =====================================
# 6. Multi-label Classification
# =====================================

multi_logits = torch.tensor([
    [3.0, 2.0, -2.0]
])

multi_labels = torch.tensor([
    [1.0, 1.0, 0.0]
])

multi_probs = torch.sigmoid(multi_logits)

multi_loss = bce_logits(
    multi_logits,
    multi_labels
)

multi_predictions = (
    multi_probs >= 0.5
).float()

print("\n===== Multi-label Classification =====")

print("Probabilities:", multi_probs)
print("Predictions:", multi_predictions)
print("Labels:", multi_labels)

print("Multi-label Loss:", multi_loss.item())


# =====================================
# 7. Visualization
# =====================================

z = torch.linspace(-6, 6, 300)

p = torch.linspace(0.01, 0.99, 300)

sample_logits = torch.tensor([
    1.0, 3.0, 2.0
])

fig, axes = plt.subplots(
    1, 3, figsize=(14, 4)
)

# MSE curve

axes[0].plot(z, z ** 2)
axes[0].set_title("MSE Loss")
axes[0].set_xlabel("Prediction Error")
axes[0].set_ylabel("Loss")
axes[0].grid(alpha=0.3)


# Cross Entropy curve

axes[1].plot(
    p,
    -torch.log(p)
)

axes[1].set_title("Cross Entropy Loss")
axes[1].set_xlabel("Correct Class Probability")
axes[1].set_ylabel("Loss")
axes[1].grid(alpha=0.3)


# Sigmoid vs Softmax

positions = torch.arange(3)

axes[2].bar(
    positions - 0.18,
    torch.sigmoid(sample_logits),
    width=0.36,
    label="Sigmoid"
)

axes[2].bar(
    positions + 0.18,
    torch.softmax(sample_logits, dim=0),
    width=0.36,
    label="Softmax"
)

axes[2].set_xticks(
    positions,
    ["Cat", "Dog", "Bird"]
)

axes[2].set_ylim(0, 1)
axes[2].set_title("Sigmoid vs Softmax")
axes[2].legend()

plt.tight_layout()


# =====================================
# 8. Save Results
# =====================================

result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "03_classification_loss.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
