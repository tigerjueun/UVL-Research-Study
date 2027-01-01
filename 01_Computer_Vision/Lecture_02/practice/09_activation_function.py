# <Practice 09: Activation FFunction>
# 1. Activation Function
# -> 뉴럼의 가중합을 출력으로 변환하는 함수 
# -> 비선형 Activation이 없다면 여러 Affine Layer를 하나의 Affine Layer로 표현할 수 있다.
# 
# 2. sigmoid
# -> Output Range: (0,1)
# -> Maximum Gradient = 0.25 / Vanishing Gradient
# 
# 3. Tanh
# -> Output Range: (-1, 1), Zero-centered
# -> Vanishing Gradient
# 
# 4. ReLU
# -> 양수영역에서 gradient 유지
# -> Dying ReLU: 지속적인 음수 입력으로 Gradient가 0이 되는 문제
# 
# 5. Vanidhing Gradient
# -> Backpropagation에서 작은 Gradient가 반복적으로 곱해져 앞쪽 Layer의 학습이 어려워지는 현상
# 
# 6. SiLU & Modern CNN
# -> Smooth Activation Function / YOLOv8 사용
# 
# 7. Tensor Shape & Parameters
# -> Tensor Shape 유지 / Learnable Parameters = 0
# -> Convolution => Activation => Pooling


import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Input values
z = torch.linspace(-6, 6, 500)


# 2. Define activation functions
activations = {
    "Sigmoid": nn.Sigmoid(),
    "Tanh": nn.Tanh(),
    "ReLU": nn.ReLU(),
    "SiLU": nn.SiLU()
}


# 3. Visualization
fig, axes = plt.subplots(
    2, 2, figsize=(12, 8)
)


# 4. Compare activation and gradient
for ax, (name, activation) in zip(
    axes.ravel(),
    activations.items()
):

    x = z.clone().requires_grad_(True)

    # Forward propagation
    y = activation(x)

    # Backward propagation
    y.sum().backward()

    # Convert tensors to NumPy
    x_values = x.detach().numpy()
    y_values = y.detach().numpy()
    gradients = x.grad.numpy()

    # Plot activation
    ax.plot(
        x_values,
        y_values,
        label="Activation"
    )

    # Plot derivative
    ax.plot(
        x_values,
        gradients,
        linestyle="--",
        label="Gradient"
    )

    ax.axhline(0, color="black", alpha=0.3)
    ax.axvline(0, color="black", alpha=0.3)

    ax.set_title(name)
    ax.set_xlabel("Input z")
    ax.legend()
    ax.grid(alpha=0.3)


# 5. Numerical comparison
test_values = torch.tensor([
    -5.0, -1.0, 0.0, 1.0, 5.0
])

for name, activation in activations.items():

    x = test_values.clone().requires_grad_(True)

    y = activation(x)

    y.sum().backward()

    print(f"\n===== {name} =====")

    print("Input:", x.detach().numpy())
    print("Output:", y.detach().numpy())
    print("Gradient:", x.grad.numpy())


# 6. Save results
plt.tight_layout()

result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "09_activation_function.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
