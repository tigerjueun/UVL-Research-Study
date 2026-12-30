# <Practice 06: Convolution & Padding & Stride>
# 1. CNN & Learnable Kernel
# -> CNN: 학습 가능한 Convolution Filter를 이용하여 입력 데이터의 공간적 특징을 추출하는 신경망
# -> Classical CV => Fixed Kernel    //    CNN => Learnable Kernel
# -> Weight Sharing: 동일한 Kernel Weihjt를 모든 공간 위치에서 공유
# -> Local Connectivity: 각 Output이 입력의 국소 영역에 연결되는 구조
# 
# 2. 2D Convolution
# -> Kernel을 입력 위에서 이동시키면서 곱셈과 합산을 수행하여 Feature Map을 생성
# -> CNN에서 사용하는 Convolution은 일반적으로 Kernel을 뒤집지 않는 Cross-correlation이다.
# 
# 3. Padding
# -> 입력의 외곽을 확장하여 Output 크기 및 경계 정보 손실을 조절하는 방법 
# 
# 4. Stride
# -> Kernel이 이동하는 간격
# -> Stride 증가 => Downsampling => 연산량 감소
# -> Trade-off: 공간 해상도 및 세밀한 정보 감소 가능
# 
# 5. Output Feature Map Size
# -> O = (N + 2P - K)/S + 1
# -> Height, Width 각각 적용
# 
# 6. CNN Training Pipeline
# -> Input => Convolution => Feature Map => Loss => Backpropagation => Kernel Update
# -> CNN의 Kernel도 일반적인 신경망의 Learnable Parameter와 동일한 방식으로 최적화된다.


import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Define input image
image = np.array([
    [1, 1, 0, 1, 2],
    [2, 0, 0, 1, 0],
    [0, 0, 2, 2, 1],
    [0, 0, 0, 2, 0],
    [0, 0, 2, 1, 1]
], dtype=np.float32)


# 2. Define filter kernel
kernel = np.array([
    [0,  0, -1],
    [1, -1,  0],
    [0,  1, -1]
], dtype=np.float32)


# 3. Manual 2D convolution
def convolution2d(image, kernel,
                  padding=0, stride=1):

    padded = np.pad(
        image,
        pad_width=padding,
        mode="constant",
        constant_values=0
    )

    H, W = padded.shape
    KH, KW = kernel.shape

    out_h = (H - KH) // stride + 1
    out_w = (W - KW) // stride + 1

    output = np.zeros(
        (out_h, out_w),
        dtype=np.float32
    )

    for i in range(out_h):
        for j in range(out_w):

            row = i * stride
            col = j * stride

            region = padded[
                row:row + KH,
                col:col + KW
            ]

            output[i, j] = np.sum(
                region * kernel
            )

    return output


# 4. Convert image into PyTorch Tensor
x = torch.tensor(image)

x = x.unsqueeze(0).unsqueeze(0)


# 5. Experimental settings
settings = [
    (0, 1),
    (1, 1),
    (0, 2),
    (1, 2)
]

results = []


# 6. Compare NumPy and PyTorch
for padding, stride in settings:

    manual = convolution2d(
        image,
        kernel,
        padding=padding,
        stride=stride
    )

    conv = nn.Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        padding=padding,
        stride=stride,
        bias=False
    )

    # Set identical kernel weights
    with torch.no_grad():

        conv.weight.copy_(
            torch.tensor(kernel).reshape(
                1, 1, 3, 3
            )
        )

    # Forward propagation
    with torch.no_grad():
        output = conv(x)

    torch_result = output.squeeze().numpy()

    print(
        f"\nPadding={padding}, "
        f"Stride={stride}"
    )

    print("Output Shape:", manual.shape)
    print(manual)

    print(
        "NumPy == PyTorch:",
        np.allclose(manual, torch_result)
    )

    results.append(manual)


# 7. Learnable kernel gradient
conv = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    bias=False
)

with torch.no_grad():

    conv.weight.copy_(
        torch.tensor(kernel).reshape(
            1, 1, 3, 3
        )
    )

optimizer = torch.optim.SGD(
    conv.parameters(),
    lr=0.01
)

optimizer.zero_grad()

output = conv(x)

# Artificial target feature map
target = torch.zeros_like(output)

loss = ((output - target) ** 2).mean()

loss.backward()

print("\n===== Learnable Kernel =====")

print("Initial Kernel:")
print(conv.weight.detach().squeeze())

print("Kernel Gradient:")
print(conv.weight.grad.squeeze())

print("Initial Loss:", loss.item())

optimizer.step()

print("Updated Kernel:")
print(conv.weight.detach().squeeze())

with torch.no_grad():

    new_output = conv(x)

    new_loss = (
        (new_output - target) ** 2
    ).mean()

print("Updated Loss:", new_loss.item())


# 8. Visualization
fig, axes = plt.subplots(
    2, 3, figsize=(12, 8)
)

images = [image, kernel] + results

titles = [
    "Input Image",
    "Kernel",
    "Padding=0, Stride=1",
    "Padding=1, Stride=1",
    "Padding=0, Stride=2",
    "Padding=1, Stride=2"
]

for ax, data, title in zip(
    axes.ravel(), images, titles
):

    ax.imshow(data, cmap="gray")

    ax.set_title(title)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            ax.text(
                j, i,
                f"{data[i, j]:.0f}",
                ha="center",
                va="center",
                color="red"
            )

    ax.axis("off")

plt.tight_layout()


# 9. Save results
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir /
    "06_convolution_padding_stride.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
