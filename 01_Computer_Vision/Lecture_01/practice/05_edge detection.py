# Practice 05: Edge Detection & Canny Edge Detector
# Edge -> 이미지에서 밝기가 급격하게 변화하는 경계 -> 물체의 형태, 윤곽선, 구조적 특징 파악
# Sobel + THreshold 한계점 -> boundary가 두껍게 표기, 노이즈가 경계로 검출, 약한 경계 사라짐;
# Cany Edge Detector's Step: Gaussian Smoothing -> Gradient Calculation -> Non-Max Suppression
#                                -> Double Threshold -> Edge Tracking by Hysteresis -> Final Edge Map
#   Step 1) Gaussian Smoothing: 미분 연산이 노이즈에 민감하여 Gaussian Filter 적용
#   Step 2) Gradient Calculation: Magnitude & Orientation
#   Step 3) Non-Maximum Suppression(NMS): Gradient 방향을 따라 주변 픽셀과 비교하여 국소 최댓값만 남기는 과정
#   Step 4) Double Threshold: T_low & T_high    ->   Strong / Weak / Non - Edge Decision
#   Step 5) Edge Tracking by Hysteresis: Weak Edge가 Strong Edge와 Connect시, 실제 경계의 일부일 가능성 높다 판정

import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import deque

# 1. Create a synthetic grayscale image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (30, 30), (110, 110), 200, -1)
cv2.circle(image, (180, 180), 45, 255, -1)

# 2. Add Gaussian noise
rng = np.random.default_rng(42)
noise = rng.normal(0, 20, image.shape)

noisy = np.clip(
    image.astype(np.float32) + noise, 0, 255
).astype(np.uint8)

# 3. Gaussian smoothing
blurred = cv2.GaussianBlur(noisy, (5, 5), 1.0)

# 4. Calculate image gradients
gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

magnitude = np.sqrt(gx ** 2 + gy ** 2)

angle = np.degrees(np.arctan2(gy, gx)) % 180

# 5. Non-Maximum Suppression
def non_maximum_suppression(mag, angle):
    h, w = mag.shape
    output = np.zeros_like(mag)

    for y in range(1, h - 1):
        for x in range(1, w - 1):

            direction = angle[y, x]
            current = mag[y, x]

            # 0 degrees
            if direction < 22.5 or direction >= 157.5:
                p1 = mag[y, x - 1]
                p2 = mag[y, x + 1]

            # 45 degrees
            elif direction < 67.5:
                p1 = mag[y - 1, x - 1]
                p2 = mag[y + 1, x + 1]

            # 90 degrees
            elif direction < 112.5:
                p1 = mag[y - 1, x]
                p2 = mag[y + 1, x]

            # 135 degrees
            else:
                p1 = mag[y - 1, x + 1]
                p2 = mag[y + 1, x - 1]

            if current >= p1 and current >= p2:
                output[y, x] = current

    return output


nms = non_maximum_suppression(magnitude, angle)

# 6. Double threshold
LOW = 50
HIGH = 150

STRONG = 255
WEAK = 75

thresholded = np.zeros_like(image)

thresholded[nms >= HIGH] = STRONG

thresholded[
    (nms >= LOW) & (nms < HIGH)
] = WEAK

# 7. Edge tracking by hysteresis
def hysteresis(edges):
    result = edges.copy()
    h, w = result.shape

    strong_points = np.argwhere(result == STRONG)
    queue = deque(map(tuple, strong_points))

    while queue:
        y, x = queue.popleft()

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:

                ny = y + dy
                nx = x + dx

                if 0 <= ny < h and 0 <= nx < w:

                    if result[ny, nx] == WEAK:
                        result[ny, nx] = STRONG
                        queue.append((ny, nx))

    result[result != STRONG] = 0

    return result


manual_canny = hysteresis(thresholded)

# 8. OpenCV Canny
opencv_canny = cv2.Canny(
    blurred,
    LOW,
    HIGH,
    apertureSize=3,
    L2gradient=True
)

# 9. Simple Sobel threshold
sobel_edges = np.where(
    magnitude >= HIGH, 255, 0
).astype(np.uint8)

# 10. Inspect results
print("Image Shape:", image.shape)

print("Strong Pixels:",
      np.count_nonzero(thresholded == STRONG))

print("Weak Pixels:",
      np.count_nonzero(thresholded == WEAK))

print("Sobel Edge Pixels:",
      np.count_nonzero(sobel_edges))

print("Manual Canny Edge Pixels:",
      np.count_nonzero(manual_canny))

print("OpenCV Canny Edge Pixels:",
      np.count_nonzero(opencv_canny))

# 11. Visualize the entire pipeline
fig, axes = plt.subplots(3, 3, figsize=(12, 12))

images = [
    image,
    noisy,
    blurred,
    magnitude,
    nms,
    thresholded,
    sobel_edges,
    manual_canny,
    opencv_canny
]

titles = [
    "Original Image",
    "Noisy Image",
    "Gaussian Smoothing",
    "Gradient Magnitude",
    "Non-Maximum Suppression",
    "Double Threshold",
    "Sobel Threshold",
    "Manual Canny",
    "OpenCV Canny"
]

for i, (ax, img, title) in enumerate(
    zip(axes.flat, images, titles)
):
    vmax = magnitude.max() if i in [3, 4] else 255

    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

# 12. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "05_edge_detection.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
