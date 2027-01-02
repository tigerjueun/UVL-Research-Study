# <Practice 02: Linear & Logistic Regeression>
# 1. Linear Regression
# -> 연속적인 수치를 예측하는 모델
# -> Input => Linear => Prediction => MSE Loss
# 
# 2. Logistic Regression
# -> Sigmod를 이용한 이진 분류 모델
# -> Input => Linear => Logits => Probability
# 
# 3. Decision Boundary
# -> w1x1 + w2x2 + b = 0
# -> Weight: 경계 방향 결정 / Bias: 경계 위치 결정
# 
# 4. Loss Function
#   1) MSE              => Regression                       => Prediction
#   2) BCE              => Binary Classification            => Probability
#   3) BCEWithLogits    => Binary Classification            => Logits
#   4) CrossEntropy     => Multi-class Classification       => Logits
# 
# 5. Concentenation
# -> Tensor 연결이며 덧셈과 다름


import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path


torch.manual_seed(42)


# =====================================
# 1. Linear Regression Dataset
# =====================================

X = torch.randn(100, 3)

w_true = torch.tensor([
    [1.0],
    [2.0],
    [3.0]
])

b_true = 5.0

y = X @ w_true + b_true


# =====================================
# 2. Linear Regression Model
# =====================================

linear_model = nn.Linear(3, 1)

linear_loss_fn = nn.MSELoss()

linear_optimizer = torch.optim.SGD(
    linear_model.parameters(),
    lr=0.1
)

linear_losses = []


# =====================================
# 3. Linear Regression Training
# =====================================

for epoch in range(100):

    linear_optimizer.zero_grad()

    prediction = linear_model(X)

    loss = linear_loss_fn(prediction, y)

    loss.backward()

    linear_optimizer.step()

    linear_losses.append(loss.item())

    if (epoch + 1) % 20 == 0:

        print(
            f"Linear Epoch {epoch + 1:3d} | "
            f"Loss: {loss.item():.6f}"
        )


print("\n===== Linear Regression =====")

print("True Weight:", w_true.flatten())

print(
    "Learned Weight:",
    linear_model.weight.detach().flatten()
)

print("True Bias:", b_true)

print(
    "Learned Bias:",
    linear_model.bias.detach()
)


# =====================================
# 4. Logistic Regression Dataset
# =====================================

class0 = torch.randn(100, 2) - 2

class1 = torch.randn(100, 2) + 2

X_cls = torch.cat(
    [class0, class1],
    dim=0
)

y_cls = torch.cat([
    torch.zeros(100, 1),
    torch.ones(100, 1)
], dim=0)


# =====================================
# 5. Logistic Regression Model
# =====================================

logistic_model = nn.Linear(2, 1)

logistic_loss_fn = nn.BCEWithLogitsLoss()

logistic_optimizer = torch.optim.SGD(
    logistic_model.parameters(),
    lr=0.1
)

logistic_losses = []


# =====================================
# 6. Logistic Regression Training
# =====================================

for epoch in range(100):

    logistic_optimizer.zero_grad()

    logits = logistic_model(X_cls)

    loss = logistic_loss_fn(
        logits,
        y_cls
    )

    loss.backward()

    logistic_optimizer.step()

    logistic_losses.append(loss.item())

    if (epoch + 1) % 20 == 0:

        print(
            f"Logistic Epoch {epoch + 1:3d} | "
            f"Loss: {loss.item():.6f}"
        )


# =====================================
# 7. Classification Evaluation
# =====================================

with torch.no_grad():

    logits = logistic_model(X_cls)

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).float()

    accuracy = (
        predictions == y_cls
    ).float().mean().item() * 100


print("\n===== Logistic Regression =====")

print("Weight:", logistic_model.weight)

print("Bias:", logistic_model.bias)

print(f"Training Accuracy: {accuracy:.2f}%")


# =====================================
# 8. Visualization
# =====================================

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4)
)

axes[0].plot(linear_losses)
axes[0].set_title("Linear Regression Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].grid(alpha=0.3)

axes[1].plot(logistic_losses)
axes[1].set_title("Logistic Regression Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("BCE Loss")
axes[1].grid(alpha=0.3)


# Classification scatter plot

axes[2].scatter(
    class0[:, 0],
    class0[:, 1],
    label="Class 0"
)

axes[2].scatter(
    class1[:, 0],
    class1[:, 1],
    label="Class 1"
)


# Decision boundary

w = logistic_model.weight.detach().flatten()

b = logistic_model.bias.item()

x1 = torch.linspace(-5, 5, 100)

if abs(w[1].item()) > 1e-8:

    x2 = -(w[0] * x1 + b) / w[1]

    axes[2].plot(
        x1, x2,
        linestyle="--",
        label="Decision Boundary"
    )

else:

    if abs(w[0].item()) > 1e-8:

        axes[2].axvline(
            -b / w[0].item(),
            linestyle="--",
            label="Decision Boundary"
        )


axes[2].set_title("Binary Classification")
axes[2].set_xlabel("Feature x1")
axes[2].set_ylabel("Feature x2")
axes[2].set_xlim(-5, 5)
axes[2].set_ylim(-5, 5)
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()


# =====================================
# 9. Save Results
# =====================================

result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "02_linear_logistic_regression.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
