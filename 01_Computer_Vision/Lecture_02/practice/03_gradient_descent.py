# <Practice 03: Gradient Descent>
# 1. Gradient Descent & Optimization
# -> Loss Function의 Gradient 반대 방향으로 Parameter를 반복 갱신하여, Loss를 최소화하는 최적화 방법
# 
# 2. Learning Rate & Convergence 
# -> Learning Rate: GRadinet에 따른 Parameter 갱신 크기를 결정하는 Hyperparameter
# -> 적절한 Learning Rate는 Loss Function, Optimizer, Model Architecture 등에 따라 달라진다.
# 
# 3. Loss landscape
#   1) Local Meninum: 주변 영역의 최솟값
#   2) Global Maximun: 전체 영역의 최솟값 
#   3) Saddle Point: 방향에 따라 함수가 증가하거나 감소하는 정지점
# -> Gradient = 0이라고 반드시 Glocal Min.은 아님
# 
# 4. Optimizer & Learning Rate Scheduler
#   1) Optimizer: Gradient를 이용하여 Parameter를 최적화하는 알고리즘 -> Parameter Update
#   2) Scheduler: 학습 진행에 따라 Learning Rate를 변경하는 방법 -> Learning Rate Update



import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Define loss function
def loss_function(w):
    return (w - 3) ** 2


# 2. Define gradient
def gradient(w):
    return 2 * (w - 3)


# 3. Initialize hyperparameters
initial_w = -2.0
iterations = 20

learning_rates = [
    0.01, 0.2, 0.5,
    0.8, 1.0, 1.1
]


# 4. Define gradient descent function
def gradient_descent(initial_w, lr, iterations):

    w = initial_w

    weight_history = [w]
    loss_history = [loss_function(w)]

    for i in range(iterations):

        grad = gradient(w)

        w = w - lr * grad

        weight_history.append(w)
        loss_history.append(loss_function(w))

    return (
        np.array(weight_history),
        np.array(loss_history)
    )


# 5. Generate loss landscape
w_values = np.linspace(-3, 9, 500)
loss_values = loss_function(w_values)


# 6. Create visualization
fig, axes = plt.subplots(
    2, 3, figsize=(15, 9)
)


# 7. Compare different learning rates
for ax, lr in zip(axes.ravel(), learning_rates):

    weights, losses = gradient_descent(
        initial_w, lr, iterations
    )

    # Print training results
    print(
        f"LR: {lr:.2f} | "
        f"Final Weight: {weights[-1]:.6f} | "
        f"Final Loss: {losses[-1]:.6f}"
    )

    # Plot loss landscape
    ax.plot(
        w_values, loss_values,
        label="Loss Function"
    )

    # Plot optimization trajectory
    ax.plot(
        weights, losses,
        marker="o",
        markersize=3,
        label="Gradient Descent"
    )

    # Global minimum
    ax.scatter(
        3, 0,
        color="green",
        s=80,
        label="Minimum"
    )

    ax.set_title(f"Learning Rate = {lr}")
    ax.set_xlabel("Weight")
    ax.set_ylabel("Loss")

    ax.set_xlim(-3, 9)
    ax.set_ylim(-1, 40)

    ax.legend()
    ax.grid(alpha=0.3)


plt.tight_layout()


# 8. Compare loss curves
plt.figure(figsize=(10, 6))

for lr in learning_rates:

    weights, losses = gradient_descent(
        initial_w, lr, iterations
    )

    plt.plot(
        np.arange(iterations + 1),
        losses,
        marker="o",
        markersize=3,
        label=f"LR = {lr}"
    )

plt.title("Learning Rate Comparison")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.yscale("symlog")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# 9. Save experimental results
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

fig.savefig(
    result_dir / "03_gradient_descent.png",
    dpi=150,
    bbox_inches="tight"
)

plt.savefig(
    result_dir / "03_learning_rate_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
