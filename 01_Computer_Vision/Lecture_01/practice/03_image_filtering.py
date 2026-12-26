# Practice 03: Image Filtering & Convolution
# Image Filtering -> 이미지의 특정 픽셀과 주변 픽셀을 이용해 새로운 픽셀값 연산(ex. smoothing, sharpening, edge detection)
# Kernel -> Filter로부터 element-wise Multiplication + Summation = Output
# Convolution -> Kernel을 이미지 전체에 슬라이딩하면서 연산 반복(Mean, Gaussian, Sharpen, Sobel)
# Stride -> 이동간격(= Kernel을 한 번 연산 뒤 몇 픽셀씩 이동할지 결정)
# Padding -> 테두리 확장(= Kernel이 이미지 가장자리에서도 연산할 수 있도록 픽셀 추가 방법)
# Image Filtering -> Mean Filter, Gaussian Filter, Sharpening Filter, Sobel X Filter 기억 -> ppt.40

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Create a synthetic image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (30, 30), (110, 110), 200, -1)
cv2.circle(image, (180, 180), 45, 255, -1)

# 2. Add Gaussian noise
rng = np.random.default_rng(42)
noise = rng.normal(0, 20, image.shape)

noisy = np.clip(
    image.astype(np.float32) + noise, 0, 255
).astype(np.uint8)

# 3. Define kernels
mean_kernel = np.ones((3, 3), dtype=np.float32) / 9

gaussian_kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32) / 16

sharpen_kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=np.float32)

# 4. Apply OpenCV filters
mean_result = cv2.filter2D(noisy, -1, mean_kernel)
gaussian_result = cv2.filter2D(noisy, -1, gaussian_kernel)
sharpen_result = cv2.filter2D(noisy, -1, sharpen_kernel)

# 5. Implement filtering manually
def manual_filter(img, kernel):
    h, w = img.shape
    kh, kw = kernel.shape

    output = np.zeros(
        (h - kh + 1, w - kw + 1),
        dtype=np.float32
    )

    for y in range(output.shape[0]):
        for x in range(output.shape[1]):
            region = img[y:y + kh, x:x + kw]

            output[y, x] = np.sum(region * kernel)

    return output

manual_result = manual_filter(noisy, mean_kernel)

# 6. Compare with OpenCV
opencv_float = cv2.filter2D(
    noisy.astype(np.float32),
    -1,
    mean_kernel
)

# Exclude borders to match valid filtering
opencv_valid = opencv_float[1:-1, 1:-1]

print("Input Shape:", noisy.shape)
print("Manual Output Shape:", manual_result.shape)
print("OpenCV Output Shape:", opencv_float.shape)

print("Maximum Difference:",
      np.max(np.abs(manual_result - opencv_valid)))

print("Results Match:",
      np.allclose(manual_result, opencv_valid, atol=1e-4))

# 7. Visualize
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

images = [
    image,
    noisy,
    mean_result,
    gaussian_result,
    sharpen_result,
    manual_result
]

titles = [
    "Original",
    "Noisy Image",
    "Mean Filter",
    "Gaussian Filter",
    "Sharpening Filter",
    "Manual Mean Filter"
]

for ax, img, title in zip(axes.flat, images, titles):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

# 8. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "03_image_filtering.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
