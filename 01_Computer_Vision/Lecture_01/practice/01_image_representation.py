# Practice01: Image Representation
# 1. 컴퓨터는 이미지를 물체나 풍경으로 인식하는 것이 아니라, 숫자로 구성된 배열로 받아들임
# 2. 이미지는 1-pixel 당 8-bit(= 1-byte)의 밝기값을 지님
# 3. Grayscale -> 1 Channel.        Color -> 3 Channel.
# 4. Height, Width, Channel  ->  y, x, c

import cv2              # 영상처리 알고리즘
import numpy as np      # 행렬 및 수치 연산
import matplotlib.pyplot as plt     # 이미지와 실험 결과 시각화
from pathlib import Path

# 1. Create a grayscale image
image = np.zeros((200, 300), dtype=np.uint8)    # 이미지 생성

# 2. Assign pixel intensities
image[:, 100:200] = 127
image[:, 200:300] = 255

# 3. Inspect image properties
# 크기, 데이터 타입, 최솟값, 최댓값 
print("Image Shape:", image.shape)
print("Data Type:", image.dtype)
print("Minimum Intensity:", image.min())
print("Maximum Intensity:", image.max())

# 4. Access individual pixels
print("Pixel 1:", image[100, 50])
print("Pixel 2:", image[100, 150])
print("Pixel 3:", image[100, 250])

# 5. Visualize the image
plt.figure(figsize=(8, 5))
plt.imshow(image, cmap="gray", vmin=0, vmax=255)
plt.title("Grayscale Image Representation")
plt.xlabel("Width (x)")
plt.ylabel("Height (y)")
plt.colorbar(label="Pixel Intensity")

# 6. Save the experimental result
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(result_dir / "01_image_representation.png",
            dpi=150, bbox_inches="tight")

plt.show()
