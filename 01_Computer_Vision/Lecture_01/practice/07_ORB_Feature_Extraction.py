# Practice 07: ORB Feature Extraction
# 카메라가 움직이거나 물체가 회전하면 동일한 물체라도 이미지에서 다르게 나타남 -> ORB
# ORB PIPELINE
#   Step 1) Image Pyramid           -> window Scale 변화의 취약 대응
#   Step 2) FAST Corner Detection   -> Intensity 비교 및 연속성 검사(Corner, Edge, Flat) 
#   Step 3) Harris Response         -> FAST 선출 Feature에서 좋은 Feature 추출
#   Step 4) Intensity Centroid      -> Orientation 계산(추후, Rotaed BRIEF)
#   Step 5) Rotated BRIEF           -> Feature 주변 Pixel의 밝기 비교하여 0 or 1(한계: Rotation)
# Hamming distance: 두 Descriptor에서 다른 bit 수

import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

# 1. Create a synthetic grayscale image
image = np.zeros((480, 640), dtype=np.uint8)

cv2.rectangle(image, (60, 60), (220, 220), 255, 3)
cv2.circle(image, (450, 150), 70, 200, 3)

cv2.line(image, (80, 300), (250, 420), 255, 4)
cv2.line(image, (250, 300), (80, 420), 255, 4)

cv2.putText(
    image, "ORB",
    (340, 370),
    cv2.FONT_HERSHEY_SIMPLEX,
    2.0, 255, 4
)

# Add textured patterns
for y in range(80, 200, 20):
    for x in range(80, 200, 20):
        if (x // 20 + y // 20) % 2 == 0:
            cv2.rectangle(
                image, (x, y),
                (x + 15, y + 15),
                180, -1
            )

# 2. FAST feature detection
fast = cv2.FastFeatureDetector_create(
    threshold=20,
    nonmaxSuppression=True
)

start = perf_counter()
fast_keypoints = fast.detect(image, None)
fast_time = (perf_counter() - start) * 1000

# 3. ORB feature extraction
orb = cv2.ORB_create(
    nfeatures=500,
    scaleFactor=1.2,
    nlevels=8,
    fastThreshold=20,
    scoreType=cv2.ORB_HARRIS_SCORE
)

start = perf_counter()
keypoints, descriptors = orb.detectAndCompute(
    image, None
)
orb_time = (perf_counter() - start) * 1000

# 4. Draw FAST keypoints
fast_result = cv2.drawKeypoints(
    image,
    fast_keypoints,
    None,
    color=(0, 255, 0)
)

# 5. Draw ORB keypoints with orientation and scale
orb_result = cv2.drawKeypoints(
    image,
    keypoints,
    None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# 6. Inspect keypoint information
print("FAST Keypoints:", len(fast_keypoints))
print("ORB Keypoints:", len(keypoints))

print(f"FAST Detection Time: {fast_time:.3f} ms")
print(f"ORB Extraction Time: {orb_time:.3f} ms")

if keypoints:
    kp = keypoints[0]

    print("\nFirst ORB Keypoint")
    print("Position:", kp.pt)
    print("Size:", kp.size)
    print("Angle:", kp.angle)
    print("Response:", kp.response)
    print("Octave:", kp.octave)

# 7. Inspect binary descriptors
if descriptors is not None:

    print("\nDescriptor Information")
    print("Shape:", descriptors.shape)
    print("Data Type:", descriptors.dtype)
    print("Bytes per Descriptor:", descriptors.shape[1])

    binary = np.unpackbits(descriptors[0])

    print("Bits per Descriptor:", len(binary))
    print("First 32 Bits:", binary[:32])

else:
    binary = np.zeros(256, dtype=np.uint8)
    print("No descriptors found.")

# 8. Visualize results
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(
    cv2.cvtColor(fast_result, cv2.COLOR_BGR2RGB)
)
axes[0, 1].set_title(
    f"FAST Keypoints: {len(fast_keypoints)}"
)

axes[1, 0].imshow(
    cv2.cvtColor(orb_result, cv2.COLOR_BGR2RGB)
)
axes[1, 0].set_title(
    f"ORB Keypoints: {len(keypoints)}"
)

axes[1, 1].imshow(
    binary.reshape(16, 16),
    cmap="gray",
    vmin=0,
    vmax=1
)
axes[1, 1].set_title("256-bit ORB Descriptor")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

# 9. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "07_orb_feature.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
