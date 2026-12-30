# <Practice 05: Backpropagation & Autogard>
# 1. Tensor & Automatic Differentiation
# -> Tensor: 다차원 수치 배열을 표현하는 Pytorch의 기본 자료구조
# -> 0D: Scalar / 1D: Vector / 2D: Matrix / nD: Tensor
# -> Autograd: Forward 과정에서 Computational Graph를 구성하고 Chain Rule을 
#              이용하여 Gradient 자동으로 계산하는 시스템
# 
# 2. Computational Graph & Gradient Tracking
#   1) requires_grad = True: 자동 미분을 위한 연산 추적 활성롸 
#   2) grad_fn : Tensor를 생성한 연산의 역전파 관련 객체
#   3) Leaf Tensor: 연산으로 생성되지 않은 사용자 정의 Tensor 등 계산 그래프의 말단 Rensor
# -> Pytorch는 기본적으로 requires_grad = True인 Leaf Tensor의 Gradient를 .grad에 저장한다.
# -> backward() -> Gradient Calculation  / .grad -> Stored Gradient
# 
# 3. Graient Accumulation
# -> Backward를 반복 실행하면 기존 Gradient에 새로운 Gradient가 합산된다.
# -> 이전 Gradient가 의도치 않게 누적되면 잘못된 Parameter Update가 발생할 수 있다.
# -> optimizer.zero_grad() -> Reset Gradient
# 
# 4. Pytorch Trainning Loop
# -> Optimizer: 계산된 Gradient를 이용하여 Parameter를 갱신하는 알고리즘
# -> Reset => Forward => Loss => Backward => Update => Repeat
# -> Backward()와 optimizer.step()은 서로 다른 역할을 수행한다.
# 
# 5. Trainning vs Inference
#   1) Trainning: Loss와 Gradient를 이용하여 Parameter를 학습하는 과정
#   2) Inference: 학습된 Parameter를 이용하여 예측값을 계산하는 과정
# -> Inference에서는 일반적으로 Gradient 계산이 필요하지 않으므로 연산 기록을 비활성화할 수 있다.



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
