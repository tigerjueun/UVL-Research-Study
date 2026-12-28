# <Practice 01: Deep Learning & Artificial Neuron>

# 1. Classical CV vs Deep Learning
# Classical CV: Handcrafted Feature -> 사람이 직접 특징 추출 방법을 설계하는 방식
# Deep Learning: Learned Feature -> 학습 데이터를 기반으로 모델이 필요한 특징을 스스로 학습하는 방식
# End to End learning: 입력부터 최종 출력까지 연결된 모델을 최종학습 목표에 맞춰 함께 최적화하는 방식

# 2. Artificial Learning
# Artificial Learning: 여러 input을 받아 각각의 weight를 곱하고, 
#                       Bias를 더한 뒤 Activation Function을 통해 Output을 생성하는 신경망의 기본 연산 단위
#                       1) weighted sum         2) Activation

# 3. Perceptron & Single-Layer perceptron
# Perception: Weighted Sum과 Step Activation Function을 이용하여 Binary Classification을 수행하는 기본 신경망 모델
#             1) Decision bounday: 서로 다른 class 구분 경계
# Lim. Single-Layer perceptron은 non-linearity한 XOR 같은 비선형 분류 문제를 해결할 수 없다.
# Sol. 비선형 활성화 함수가 없다면, 여러 Affine Layer를 쌓아, Affine Transformation으로 표현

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
