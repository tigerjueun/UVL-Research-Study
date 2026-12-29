# <Practice 02: Differentiable Layers>
# 1. differential layer 
# -> 입력과 parameter에 대한 미분을 계산할 수 있는 신경망 계층
# -> 각 parameter가 최종 Loss에 얼마나 영향을 주는지 계싼 가능 
# 
# 2. Three Rules od Differential Layer
#   1) Forward Rule(순전파 규칙)
#     -> y = f(X;e)
#     -> 입력값과 현재 parameter를 이용해 출력값을 계산
#     -> Practice 01; y = wx + b
#   2) Backward Rule(역전파 규칙)
#     -> 현재 layer의 입력이 변했을 때 출력이 얼마나 변하는지 계산
#   3) Parameter Update Rule(파라미터 갱싱 규칙)
#     -> Parameter가 최종 Loss에 얼마나 영향을 미치는지 계산하고, 
#        Loss가 감소하는 방향으로 Parameter를 변경
#     
# 3. Loss Function
# -> Prediction과 Ground truth 사이의 오차를 수치화하는 함수
# -> Mean Squared Error(MSE)


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define input and ground truth
x = 2.0
y_true = 5.0

# 2. Initialize learnable parameters
w = 1.0
b = 0.0

# 3. Define hyperparameters
learning_rate = 0.05
iterations = 20

# 4. Store training history
loss_history = []
weight_history = []
bias_history = []   
prediction_history = []

# 5. Training loop
for i in range(iterations):

    # Forward propagation
    y_pred = w * x + b

    # Loss calculation
    loss = (y_pred - y_true) ** 2

    # Gradient calculation
    dL_dy = 2 * (y_pred - y_true)

    dy_dw = x
    dy_db = 1

    # Chain rule
    dL_dw = dL_dy * dy_dw
    dL_db = dL_dy * dy_db

    # Save current results
    loss_history.append(loss)
    weight_history.append(w)
    bias_history.append(b)
    prediction_history.append(y_pred)

    print(
        f"Iteration {i + 1:02d} | "
        f"Weight: {w:.4f} | "
        f"Bias: {b:.4f} | "
        f"Prediction: {y_pred:.4f} | "
        f"Loss: {loss:.6f}"
    )

    # Parameter update
    w = w - learning_rate * dL_dw
    b = b - learning_rate * dL_db

# 6. Final prediction
final_prediction = w * x + b
final_loss = (final_prediction - y_true) ** 2

print("\nFinal Results")
print(f"Weight: {w:.6f}")
print(f"Bias: {b:.6f}")
print(f"Prediction: {final_prediction:.6f}")
print(f"Loss: {final_loss:.10f}")

# 7. Visualization
steps = np.arange(1, iterations + 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Loss curve
axes[0].plot(steps, loss_history, marker="o")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Loss")

# Parameter changes
axes[1].plot(steps, weight_history, label="Weight")
axes[1].plot(steps, bias_history, label="Bias")
axes[1].set_title("Parameter Updates")
axes[1].set_xlabel("Iteration")
axes[1].legend()

# Prediction changes
axes[2].plot(
    steps, prediction_history,
    label="Prediction"
)

axes[2].axhline(
    y=y_true,
    linestyle="--",
    color="red",
    label="Ground Truth"
)

axes[2].set_title("Prediction Convergence")
axes[2].set_xlabel("Iteration")
axes[2].legend()

for ax in axes:
    ax.grid(alpha=0.3)

plt.tight_layout()

# 8. Save results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "02_differentiable_layer.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
