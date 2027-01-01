# <Practice 07: Multi-Channel Convolution>
# 1. Multi-channel Convolution
# -> 여러 Input Channel에 대응하는 Kernel 연산을 수행하고, 그 결과를 합산하여 하나의 Output
# -> RGB Convolution: O = I_R*K_R + I_B*K_B + I_G*K_G
# -> 하나의 Filter는 모든 Input Channel의 정보를 결합한다.
#
# 2. Multiple Filter & Output Channels 
# -> 서로 다른 Filter를 적용하여 Feature map 생성
# 
# 3. Tensor Shape
# -> NCHW: Pytorch CNN에서 일반적으로 사용하는 Batch Tensor의 차원 순서
# -> N: Batch size, C: Channels, H: Height, W: width
# 
# 4. Batch size & Training
#   1) Batch size: 한 번의 Forward 연산에서 함께 처리하는 데이터 개수
#   2) Iteration: 한 Batch의 학습 반복 단위
#   3) Epoch: 전체 학습 데이터를 한 번 순회하는 과정
# -> Batch size가 증가해도 Model Parameter 개수는 증가하지 않는다.
# 
# 5. CNN Parameter Count
#   1) weight Tensor Shape: (C_out, C_in, K_H, K_W)
#   2) Weight Count: C_out * C_in * K_H * K_W
#   3) Total Parameter Count: C_out(C_in * K_H * K_W + 1)
# -> Input image size 및 Batch size와 무관하다.
# -> Parameter Count가 동일하더라도 Input size가 커지면 연산량과 
#    Feature Map 메모리 사용량은 증가할 수 있다.
# 
# =========================================================================================
# => Weight count, Total param., Input image -> Conv1 -> Conv2 문제 직접 풀고 값 찾아보기!! 
# => 문제를 직접 풀어보면서 기억할 것!!!

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Define RGB input image (HWC)
image = np.zeros((5, 5, 3), dtype=np.float32)

# Red channel: vertical pattern
image[:, 2:, 0] = 1.0

# Green channel: horizontal pattern
image[2:, :, 1] = 1.0

# Blue channel: central square
image[1:4, 1:4, 2] = 1.0

print("Original Image Shape:", image.shape)


# 2. Convert HWC to CHW
image_chw = image.transpose(2, 0, 1)

print("CHW Image Shape:", image_chw.shape)


# 3. Define filters
# Shape: (out_channels, in_channels, KH, KW)

filters = np.zeros(
    (3, 3, 3, 3),
    dtype=np.float32
)

# Filter 1: vertical edge from red channel
filters[0, 0] = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

# Filter 2: horizontal edge from green channel
filters[1, 1] = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

# Filter 3: combine all RGB channels
filters[2] = 1.0 / 27.0

print("Filter Shape:", filters.shape)


# 4. Manual multi-channel convolution
def multi_channel_conv(
    image, filters, padding=1, stride=1
):

    C, H, W = image.shape
    C_out, C_in, KH, KW = filters.shape

    assert C == C_in

    padded = np.pad(
        image,
        (
            (0, 0),
            (padding, padding),
            (padding, padding)
        ),
        mode="constant"
    )

    out_h = (H + 2 * padding - KH) // stride + 1
    out_w = (W + 2 * padding - KW) // stride + 1

    output = np.zeros(
        (C_out, out_h, out_w),
        dtype=np.float32
    )

    for f in range(C_out):

        for i in range(out_h):

            for j in range(out_w):

                row = i * stride
                col = j * stride

                region = padded[
                    :,
                    row:row + KH,
                    col:col + KW
                ]

                output[f, i, j] = np.sum(
                    region * filters[f]
                )

    return output


# 5. Manual convolution
manual_output = multi_channel_conv(
    image_chw,
    filters,
    padding=1,
    stride=1
)

print("\n===== Manual Convolution =====")
print("Output Shape:", manual_output.shape)


# 6. Convert HWC image to NCHW Tensor
x = torch.tensor(image)

x = x.permute(2, 0, 1)

x = x.unsqueeze(0)

print("\n===== PyTorch Input =====")
print("Input Shape:", x.shape)


# 7. Define PyTorch convolution layer
conv = nn.Conv2d(
    in_channels=3,
    out_channels=3,
    kernel_size=3,
    padding=1,
    stride=1,
    bias=False
)

# Copy the manually defined filters
with torch.no_grad():

    conv.weight.copy_(
        torch.tensor(filters)
    )

    torch_output = conv(x)

torch_result = torch_output.squeeze(0).numpy()


# 8. Verify manual and PyTorch results
print("\n===== PyTorch Convolution =====")

print("Weight Shape:", conv.weight.shape)
print("Output Shape:", torch_output.shape)

print(
    "NumPy == PyTorch:",
    np.allclose(
        manual_output,
        torch_result,
        atol=1e-6
    )
)

print(
    "Maximum Error:",
    np.max(
        np.abs(manual_output - torch_result)
    )
)


# 9. Parameter count
parameter_count = sum(
    p.numel() for p in conv.parameters()
)

print("\n===== Parameter Count =====")
print("Total Parameters:", parameter_count)

# Compare with bias enabled
conv_bias = nn.Conv2d(
    3, 3, 3,
    padding=1,
    bias=True
)

print(
    "Parameters with Bias:",
    sum(p.numel() for p in conv_bias.parameters())
)


# 10. Batch size experiment
print("\n===== Batch Size Experiment =====")

for batch_size in [1, 4, 8, 16]:

    batch = x.repeat(
        batch_size, 1, 1, 1
    )

    with torch.no_grad():
        batch_output = conv(batch)

    print(
        f"Batch Size: {batch_size:02d} | "
        f"Input: {tuple(batch.shape)} | "
        f"Output: {tuple(batch_output.shape)}"
    )


# 11. Visualization
fig, axes = plt.subplots(
    3, 3,
    figsize=(12, 10)
)

# Original RGB image
axes[0, 0].imshow(image)
axes[0, 0].set_title("RGB Input")

# Input channel visualization
axes[0, 1].imshow(
    image[:, :, 0],
    cmap="Reds"
)
axes[0, 1].set_title("Red Channel")

axes[0, 2].imshow(
    image[:, :, 1],
    cmap="Greens"
)
axes[0, 2].set_title("Green Channel")

# Feature maps
feature_names = [
    "Vertical Edge",
    "Horizontal Edge",
    "RGB Combined Feature"
]

for i in range(3):

    axes[1, i].imshow(
        manual_output[i],
        cmap="coolwarm"
    )

    axes[1, i].set_title(
        "NumPy: " + feature_names[i]
    )

    axes[2, i].imshow(
        torch_result[i],
        cmap="coolwarm"
    )

    axes[2, i].set_title(
        "PyTorch: " + feature_names[i]
    )

for ax in axes.ravel():
    ax.axis("off")

plt.tight_layout()


# 12. Save experimental results
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "07_multi_channel_convolution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
