# Practice 01: Deep Learning & Artificial Neuron
# 
# 
# 
# 
# 
# 


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define input data
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# 2. Define ground truth labels
y_and = np.array([0, 0, 0, 1])
y_or = np.array([0, 1, 1, 1])
y_xor = np.array([0, 1, 1, 0])

# 3. Define the step activation function
def step(z):
    return np.where(z >= 0, 1, 0)

# 4. Implement a perceptron
def perceptron(x, w, b):
    z = np.dot(x, w) + b
    return step(z)

# 5. Define weights and biases
w = np.array([1.0, 1.0])

b_and = -1.5
b_or = -0.5
b_xor = -0.5

# 6. Forward propagation
pred_and = perceptron(X, w, b_and)
pred_or = perceptron(X, w, b_or)
pred_xor = perceptron(X, w, b_xor)

# 7. Calculate classification accuracy
def accuracy(pred, target):
    return np.mean(pred == target) * 100

print("AND Prediction:", pred_and)
print("AND Accuracy:", accuracy(pred_and, y_and))

print("OR Prediction:", pred_or)
print("OR Accuracy:", accuracy(pred_or, y_or))

print("XOR Prediction:", pred_xor)
print("XOR Accuracy:", accuracy(pred_xor, y_xor))

# 8. Create a coordinate grid
xx, yy = np.meshgrid(
    np.linspace(-0.5, 1.5, 200),
    np.linspace(-0.5, 1.5, 200)
)

# 9. Visualize decision boundaries
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

settings = [
    ("AND", y_and, b_and),
    ("OR", y_or, b_or),
    ("XOR", y_xor, b_xor)
]

for ax, (name, target, bias) in zip(axes, settings):

    z = w[0] * xx + w[1] * yy + bias
    decision = step(z)

    ax.contourf(
        xx, yy, decision,
        levels=[-0.5, 0.5, 1.5],
        cmap="coolwarm",
        alpha=0.2
    )

    ax.contour(
        xx, yy, z,
        levels=[0],
        colors="black"
    )

    ax.scatter(
        X[:, 0], X[:, 1],
        c=target,
        cmap="coolwarm",
        vmin=0, vmax=1,
        s=100,
        edgecolors="black"
    )

    ax.set_title(name)
    ax.set_xlabel("Input x1")
    ax.set_ylabel("Input x2")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

plt.tight_layout()

# 10. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "01_perceptron.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
