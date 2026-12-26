# Practice 08: Feature Matching & RANSAC
# 1. Feature Matching -> Correspondence Problem
#   STEP 1) Feature Detection        -> ORB  
#   STEP 2) Feature Description      -> 256-bit Binary Descriptor 생성
#   STEP 3) Descriptor Matching      -> Hamming Distance 비교
#   STEP 4) Match Filtering          -> Ratio test 또는 Cross check
#   STEP 5) Geometric Verification   -> RANSAC을 이용한 잘못된 대응점 제거
#
# Brute-Force Matching: 두 이미지의 descriptor 비교하여 유사 특징점 찾는 방법
# Cross Check: 양방향 매칭으로 서로 가장 near한 것만 대응 관계 유지
# KNN Matching: 하나의 Descriptor에 대해 가까운 후보 k개를 탐색
# Lowe's ratio test: 가장 near한 후보와 두번째 near 후보의 비를 통해 threshold한다.
# Descriptor matching limit: 비슷한 Descriptor라고 무조건인 동일 사물 위치라고 보장 불가
#
# 2. RANSAC(Random Sample Consensus)
#   STEP 1) Random Sampling         -> 대응점 중 최소 4쌍을 무작위로 선택
#   STEP 2) Model Estimation        -> 선택한 대응점의 Homography 추정
#   STEP 3) Reprojection            -> 추정 Homography로 나머지 특정점 변환
#   STEP 4) Inlier Classification   -> 변환 오차 Threshold 이하인 대응점 분류
#   STEP 5) Repeat                  -> 무작위 선택과 모델 평가 반복
#   STEP 6) Model Refinement        -> 가장 많은 지지 model 선택 & 정제 from Inlier
#
# Inlier: 추정된 모델과 일관성이 있는 Data
# Outlier: 추정된 모델과 일관성이 낮은 Data
# Model: 추정하려는 직선, 평면, Homography..
# Consensus: 해당 모델을 지지하는 Data 집합
# Reprojection Error: 실제 대응점과 예특 위치 사이의 거리


import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

# 1. Create a synthetic textured image
image1 = np.zeros((480, 640), dtype=np.uint8)

rng = np.random.default_rng(42)

for _ in range(100):
    x = int(rng.integers(50, 590))
    y = int(rng.integers(50, 430))
    radius = int(rng.integers(3, 15))
    intensity = int(rng.integers(80, 256))

    cv2.circle(
        image1, (x, y),
        radius, intensity, -1
    )

cv2.rectangle(
    image1, (80, 80), (250, 230), 255, 3
)

cv2.putText(
    image1, "FEATURE",
    (130, 350),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.8, 255, 3
)

# 2. Define ground truth homography
src_corners = np.float32([
    [0, 0],
    [639, 0],
    [639, 479],
    [0, 479]
])

dst_corners = np.float32([
    [75, 45],
    [580, 15],
    [620, 430],
    [25, 465]
])

H_true = cv2.getPerspectiveTransform(
    src_corners, dst_corners
)

image2 = cv2.warpPerspective(
    image1, H_true, (640, 480)
)

# 3. Extract ORB features
orb = cv2.ORB_create(nfeatures=1000)

kp1, des1 = orb.detectAndCompute(image1, None)
kp2, des2 = orb.detectAndCompute(image2, None)

if des1 is None or des2 is None:
    raise RuntimeError("No descriptors found.")

print("Image 1 Keypoints:", len(kp1))
print("Image 2 Keypoints:", len(kp2))

# 4. Brute-force matching with cross check
bf_cross = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

cross_matches = bf_cross.match(des1, des2)

cross_matches = sorted(
    cross_matches,
    key=lambda m: m.distance
)

# 5. KNN matching
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

start = perf_counter()

knn_matches = bf.knnMatch(des1, des2, k=2)

# 6. Lowe's ratio test
ratio = 0.75
good_matches = []

for pair in knn_matches:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < ratio * n.distance:
        good_matches.append(m)

matching_time = (perf_counter() - start) * 1000

print("Cross Check Matches:", len(cross_matches))
print("Ratio Test Matches:", len(good_matches))
print(f"KNN + Ratio Time: {matching_time:.3f} ms")

# 7. Extract matched coordinates
if len(good_matches) < 4:
    raise RuntimeError("Not enough matches.")

src_pts = np.float32([
    kp1[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

dst_pts = np.float32([
    kp2[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

# 8. Estimate homography using RANSAC
H_est, mask = cv2.findHomography(
    src_pts,
    dst_pts,
    cv2.RANSAC,
    ransacReprojThreshold=5.0
)

if H_est is None or mask is None:
    raise RuntimeError("Homography estimation failed.")

inlier_mask = mask.ravel().astype(bool)

inlier_matches = [
    m for m, keep in zip(
        good_matches, inlier_mask
    )
    if keep
]

inlier_ratio = (
    len(inlier_matches) / len(good_matches)
)

# 9. Calculate reprojection errors
projected = cv2.perspectiveTransform(
    src_pts, H_est
)

errors = np.linalg.norm(
    projected.reshape(-1, 2)
    - dst_pts.reshape(-1, 2),
    axis=1
)

# Compare estimated and ground truth transforms
test_pts = src_corners.reshape(-1, 1, 2)

true_projection = cv2.perspectiveTransform(
    test_pts, H_true
)

estimated_projection = cv2.perspectiveTransform(
    test_pts, H_est
)

corner_errors = np.linalg.norm(
    true_projection.reshape(-1, 2)
    - estimated_projection.reshape(-1, 2),
    axis=1
)

print("\nRANSAC Results")
print("Inliers:", len(inlier_matches))
print("Outliers:", len(good_matches) - len(inlier_matches))
print(f"Inlier Ratio: {inlier_ratio:.2%}")

print(
    "Mean Inlier Reprojection Error:",
    errors[inlier_mask].mean()
)

print(
    "Ground Truth Corner Error:",
    corner_errors.mean()
)

# 10. Draw feature matching results
cross_result = cv2.drawMatches(
    image1, kp1,
    image2, kp2,
    cross_matches[:50],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

ratio_result = cv2.drawMatches(
    image1, kp1,
    image2, kp2,
    good_matches[:50],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

ransac_result = cv2.drawMatches(
    image1, kp1,
    image2, kp2,
    inlier_matches[:50],
    None,
    matchColor=(0, 255, 0),
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# 11. Draw estimated image boundary
boundary_result = cv2.cvtColor(
    image2, cv2.COLOR_GRAY2BGR
)

cv2.polylines(
    boundary_result,
    [np.int32(estimated_projection)],
    True,
    (0, 255, 0),
    3
)

# 12. Visualize results
fig, axes = plt.subplots(3, 2, figsize=(14, 12))

images = [
    image1,
    image2,
    cross_result,
    ratio_result,
    ransac_result,
    boundary_result
]

titles = [
    "Original Image",
    "Perspective Transformed Image",
    "Cross Check Matching",
    "KNN + Ratio Test",
    "RANSAC Inlier Matching",
    "Estimated Homography Boundary"
]

for ax, img, title in zip(
    axes.flat, images, titles
):
    if img.ndim == 2:
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

# 13. Save experimental results
result_dir = Path(__file__).resolve().parent.parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "08_feature_matching.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
