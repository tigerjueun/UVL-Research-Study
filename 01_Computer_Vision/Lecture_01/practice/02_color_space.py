# Practuce 02: RGB & BGR Color Space
# I(x,y) = [R,G,B] -> H x W x 3
# 1byte -> 8bit -> 256
# RGB -> Matplotlib         BGR -> Opencv
# grayscale 변환 시, green channel의 가중치가 제일 크다.

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Create a BGR image
image_bgr = np.zeros((200, 300, 3), dtype=np.uint8)     # Height x Width x Channel

# 2. Assign BGR colors
image_bgr[:, 0:100] = (0, 0, 255)    # Red
image_bgr[:, 100:200] = (0, 255, 0)  # Green
image_bgr[:, 200:300] = (255, 0, 0)  # Blue

# 3. Convert color space
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

# 4. Inspect image properties
print("BGR Shape:", image_bgr.shape)
print("RGB Shape:", image_rgb.shape)
print("Grayscale Shape:", image_gray.shape)

print("BGR Red Pixel:", image_bgr[100, 50])
print("RGB Red Pixel:", image_rgb[100, 50])

# 5. Visualize results
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image_bgr)
axes[0].set_title("BGR Displayed as RGB")

axes[1].imshow(image_rgb)
axes[1].set_title("Correct RGB")

axes[2].imshow(image_gray, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Grayscale")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# 6. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(result_dir / "02_color_space.png",
            dpi=150, bbox_inches="tight")

plt.show()
