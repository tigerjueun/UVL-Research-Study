# Practice 06: Harris Corner Detection
# 1. Corner는 여러 방향으로 밝기 변화가 존재하여, 위치 특정에 유용하다. -> Feature Matching, Camera Calibration, SLAM, 3D Reconstruction
# 2. Harris's main IDEA: Window Shifting -> 2 Direction difference -> Corner Decision
# 3. Sum of Squared Difference
# 4. Taylor Expansion -> 이동한 윈도우의 밝기값을 미분을 통한 근사  -> Tayler Serise
# 5. Structure Tensor -> Second Moment Matrix
# 6. Eigenvalue & EigenVector -> lamda1, lamda2 -> Flat, Edge, Corner Decision
# 7. Harris Response Function -> R = det(M) - k(trace(M^2)) = lamda1 x lamda2 - k(lamda1 + lamda2)^2
#                             -> R = 0 : FLat       R < 0 : Edge Region         R > 0 : Corner Region


import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Create a synthetic grayscale image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (30, 30), (110, 110), 200, -1)
cv2.circle(image, (180, 180), 45, 255, -1)

# 2. Calculate image gradients
gray = image.astype(np.float32)

gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

# 3. Calculate gradient products
ixx = gx ** 2
iyy = gy ** 2
ixy = gx * gy

# 4. Gaussian weighted summation
sxx = cv2.GaussianBlur(ixx, (5, 5), 1.0)
syy = cv2.GaussianBlur(iyy, (5, 5), 1.0)
sxy = cv2.GaussianBlur(ixy, (5, 5), 1.0)

# 5. Calculate Harris response
k = 0.04

det = sxx * syy - sxy ** 2
trace = sxx + syy

response = det - k * trace ** 2

# 6. Threshold and local maximum suppression
threshold = 0.01 * response.max()

local_max = cv2.dilate(
    response,
    np.ones((5, 5), dtype=np.uint8)
)

corner_mask = (
    (response > threshold) &
    (response == local_max)
)

# 7. Draw detected corners
manual_result = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

ys, xs = np.where(corner_mask)

for x, y in zip(xs, ys):
    cv2.circle(
        manual_result,
        (int(x), int(y)),
        4,
        (255, 0, 0),
        1
    )

# 8. OpenCV Harris corner detection
response_cv = cv2.cornerHarris(
    gray,
    blockSize=5,
    ksize=3,
    k=0.04
)

local_max_cv = cv2.dilate(
    response_cv,
    np.ones((5, 5), dtype=np.uint8)
)

corner_mask_cv = (
    (response_cv > 0.01 * response_cv.max()) &
    (response_cv == local_max_cv)
)

opencv_result = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

ys_cv, xs_cv = np.where(corner_mask_cv)

for x, y in zip(xs_cv, ys_cv):
    cv2.circle(
        opencv_result,
        (int(x), int(y)),
        4,
        (255, 0, 0),
        1
    )

# 9. Inspect results
print("Image Shape:", image.shape)
print("Maximum Response:", response.max())
print("Minimum Response:", response.min())
print("Manual Corners:", np.count_nonzero(corner_mask))
print("OpenCV Corners:", np.count_nonzero(corner_mask_cv))

# 10. Visualize
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(gx, cmap="seismic")
axes[0, 1].set_title("Gradient X")

axes[0, 2].imshow(gy, cmap="seismic")
axes[0, 2].set_title("Gradient Y")

limit = np.max(np.abs(response))

axes[1, 0].imshow(
    response,
    cmap="seismic",
    vmin=-limit,
    vmax=limit
)
axes[1, 0].set_title("Harris Response")

axes[1, 1].imshow(manual_result)
axes[1, 1].set_title("Manual Harris")

axes[1, 2].imshow(opencv_result)
axes[1, 2].set_title("OpenCV Harris")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

# 11. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "06_harris_corner.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

