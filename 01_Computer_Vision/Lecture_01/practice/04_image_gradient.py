# Practice 04: Image Gradient
# Gradient -> 특정 위치에서 값이 어느 방향으로 얼마나 크게 변화하는지
# Harris corner detection -> Flat / Edge / Corner Region
# Gx -> 수직 방향의 Edge    Gy -> 수평 방향의 Edge
# Gradient Magnitude M1 = |Gx| + |Gy|       M2 = sqrt(Gx^2 + Gy^2)      // L1 & L2 norm
# Gradient Orientation = atan2(Gy, Gx)

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Create a synthetic grayscale image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (30, 30), (110, 110), 200, -1)
cv2.circle(image, (180, 180), 45, 255, -1)

# 2. Define Sobel kernels
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# 3. Calculate gradients using custom kernels
gx = cv2.filter2D(image, cv2.CV_32F, sobel_x)
gy = cv2.filter2D(image, cv2.CV_32F, sobel_y)

# 4. Calculate gradient magnitude
magnitude = np.sqrt(gx ** 2 + gy ** 2)

# 5. Calculate gradient orientation
orientation = np.degrees(np.arctan2(gy, gx))

# Orientation is undefined when magnitude is zero
orientation[magnitude == 0] = np.nan

# 6. Compare with OpenCV Sobel
gx_cv = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
gy_cv = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

print("Image Shape:", image.shape)
print("Gradient X Range:", gx.min(), gx.max())
print("Gradient Y Range:", gy.min(), gy.max())
print("Maximum Magnitude:", magnitude.max())

print("Sobel X Match:", np.allclose(gx, gx_cv))
print("Sobel Y Match:", np.allclose(gy, gy_cv))

# 7. Visualize
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(gx, cmap="seismic", vmin=-1020, vmax=1020)
axes[0, 1].set_title("Gradient X")

axes[0, 2].imshow(gy, cmap="seismic", vmin=-1020, vmax=1020)
axes[0, 2].set_title("Gradient Y")

axes[1, 0].imshow(magnitude, cmap="gray")
axes[1, 0].set_title("Gradient Magnitude")

angle_plot = axes[1, 1].imshow(
    orientation, cmap="hsv", vmin=-180, vmax=180
)
axes[1, 1].set_title("Gradient Orientation")

fig.colorbar(angle_plot, ax=axes[1, 1], label="Degrees")

axes[1, 2].imshow(np.abs(gx) + np.abs(gy), cmap="gray")
axes[1, 2].set_title("L1 Gradient Magnitude")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

# 8. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "04_image_gradient.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
