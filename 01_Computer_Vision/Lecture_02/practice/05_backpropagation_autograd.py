# <Practice 05: Backpropagation & Autogard>
# 
# 
# 
# 
# 
# 
# 
# 
# 
# #



import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# Experiment 01: Automatic Differentiation
# ==========================================

x = torch.tensor(-2.0, requires_grad=True)
y = torch.tensor(5.0, requires_grad=True)
z = torch.tensor(-4.0, requires_grad=True)

# Forward propagation
q = x + y
f = q * z

# Retain intermediate gradient
q.retain_grad()

print("===== Experiment 01: Autograd =====")

print("Forward Output:", f.item())
print("q.grad_fn:", q.grad_fn)
print("f.grad_fn:", f.grad_fn)

# Backward propagation
f.backward()

print("df/dx:", x.grad.item())
print("df/dy:", y.grad.item())
print("df/dz:", z.grad.item())
print("df/dq:", q.grad.item())


# ==========================================
# Experiment 02: Gradient Accumulation
# ==========================================

a = torch.tensor(2.0, requires_grad=True)

print("\n===== Experiment 02: Accumulation =====")

for i in range(3):

    output = a ** 2

    output.backward()

    print(
        f"Backward {i + 1}: "
        f"Gradient = {a.grad.item()}"
    )

# Reset gradient
a.grad.zero_()

print("After Reset:", a.grad.item())


# ==========================================
# Experiment 03: PyTorch Training
# ==========================================

# Input and ground truth
x_train = torch.tensor(2.0)
y_true = torch.tensor(5.0)

# Learnable parameters
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# Hyperparameters
learning_rate = 0.05
iterations = 20

# Define optimizer
optimizer = torch.optim.SGD(
    [w, b],
    lr=learning_rate
)

# Training history
loss_history = []
weight_history = []
bias_history = []
prediction_history = []

print("\n===== Experiment 03: Training =====")

# Training loop
for i in range(iterations):

    # 1. Reset gradients
    optimizer.zero_grad()

    # 2. Forward propagation
    y_pred = w * x_train + b

    # 3. Loss calculation
    loss = (y_pred - y_true) ** 2

    # 4. Automatic differentiation
    loss.backward()

    # Save training history
    loss_history.append(loss.item())
    weight_history.append(w.item())
    bias_history.append(b.item())
    prediction_history.append(y_pred.item())

    # Print training log
    print(
        f"Iteration {i + 1:02d} | "
        f"Weight: {w.item():.4f} | "
        f"Bias: {b.item():.4f} | "
        f"Prediction: {y_pred.item():.4f} | "
        f"Loss: {loss.item():.6f}"
    )

    # 5. Parameter update
    optimizer.step()


# Final evaluation
with torch.no_grad():

    final_prediction = w * x_train + b

    final_loss = (
        final_prediction - y_true
    ) ** 2

print("\n===== Final Results =====")

print(f"Weight: {w.item():.6f}")
print(f"Bias: {b.item():.6f}")
print(f"Prediction: {final_prediction.item():.6f}")
print(f"Loss: {final_loss.item():.10f}")


# ==========================================
# Visualization
# ==========================================

steps = np.arange(1, iterations + 1)

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4)
)

# Training loss
axes[0].plot(
    steps,
    loss_history,
    marker="o"
)

axes[0].set_title("PyTorch Training Loss")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Loss")

# Parameter changes
axes[1].plot(
    steps,
    weight_history,
    label="Weight"
)

axes[1].plot(
    steps,
    bias_history,
    label="Bias"
)

axes[1].set_title("Parameter Updates")
axes[1].set_xlabel("Iteration")
axes[1].legend()

# Prediction convergence
axes[2].plot(
    steps,
    prediction_history,
    label="Prediction"
)

axes[2].axhline(
    y=y_true.item(),
    color="red",
    linestyle="--",
    label="Ground Truth"
)

axes[2].set_title("Prediction Convergence")
axes[2].set_xlabel("Iteration")
axes[2].legend()

for ax in axes:
    ax.grid(alpha=0.3)

plt.tight_layout()


# Save results
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "05_backpropagation_autograd.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
