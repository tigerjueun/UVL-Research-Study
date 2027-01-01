# <Practice 08: Pooling Layer>
# 1. Pooling Layer
# -> Pooling: Feature Map의 국소 영역에서 대표값을 추출하여 특징을 요약하는 연산
# -> convolution => Feature Map => Pooling => Downsampling
# -> Purpose: 공간 해상도 및 이후 연산량 감소
# 
# 2. Max & Average Pooling
#   1) Max Pooling      -> 강한 특징 유지
#   2) Average Pooling  -> 전체적인 특징 요약
# 
# 3. Output Tensor Shape
# -> O = (I + 2P - K)/S + 1
# -> Batch Size & Channel Count 유지
# -> Learnable Parameters = 0
# 
# 4. Backpropagation
# -> Max Pooling => 선택된 Maximum 위치에 Gradient 전달
# -> Average Pooling => Gradient 균등 분배
# -> Limitation: 공간 해상도 및 세부 정보 손실


import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Input feature map
image = np.array([
    [1, 3, 2, 1],
    [4, 2, 5, 3],
    [1, 2, 3, 4],
    [2, 1, 6, 2]
], dtype=np.float32)


# 2. Manual pooling
def pooling2d(image, kernel_size=2,
              stride=2, mode="max"):

    H, W = image.shape

    out_h = (H - kernel_size) // stride + 1
    out_w = (W - kernel_size) // stride + 1

    output = np.zeros(
        (out_h, out_w),
        dtype=np.float32
    )

    for i in range(out_h):
        for j in range(out_w):

            row = i * stride
            col = j * stride

            region = image[
                row:row + kernel_size,
                col:col + kernel_size
            ]

            if mode == "max":
                output[i, j] = np.max(region)

            elif mode == "avg":
                output[i, j] = np.mean(region)

    return output


# 3. Manual pooling results
manual_max = pooling2d(image, mode="max")
manual_avg = pooling2d(image, mode="avg")


# 4. PyTorch input (NCHW)
x = torch.tensor(image)
x = x.unsqueeze(0).unsqueeze(0)


# 5. PyTorch pooling
max_pool = nn.MaxPool2d(2, stride=2)
avg_pool = nn.AvgPool2d(2, stride=2)

torch_max = max_pool(x).squeeze().numpy()
torch_avg = avg_pool(x).squeeze().numpy()

print("Input Shape:", x.shape)

print("\n===== Max Pooling =====")
print(manual_max)

print("\n===== Average Pooling =====")
print(manual_avg)

print("\n===== Verification =====")
print("Max Match:", np.allclose(
    manual_max, torch_max
))
print("Avg Match:", np.allclose(
    manual_avg, torch_avg
))


# 6. Backpropagation experiment
a = torch.tensor(
    [[[[1.0, 3.0],
       [4.0, 2.0]]]],
    requires_grad=True
)

b = a.detach().clone().requires_grad_(True)

max_output = max_pool(a)
avg_output = avg_pool(b)

max_output.backward(
    torch.full_like(max_output, 8.0)
)

avg_output.backward(
    torch.full_like(avg_output, 8.0)
)

print("\n===== Max Pooling Gradient =====")
print(a.grad.squeeze())

print("\n===== Average Pooling Gradient =====")
print(b.grad.squeeze())


# 7. Visualization
fig, axes = plt.subplots(
    1, 3, figsize=(10, 4)
)

images = [image, manual_max, manual_avg]
titles = [
    "Input Feature Map",
    "Max Pooling",
    "Average Pooling"
]

for ax, data, title in zip(
    axes, images, titles
):

    ax.imshow(data, cmap="viridis")
    ax.set_title(title)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            ax.text(
                j, i,
                f"{data[i, j]:g}",
                ha="center",
                va="center",
                color="white"
            )

    ax.axis("off")

plt.tight_layout()


# 8. Save result
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "08_pooling_layer.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
