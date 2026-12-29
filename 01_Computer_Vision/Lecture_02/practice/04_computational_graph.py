# <Practice 04: Computational Graph & Chain Rule>
# 1. Computational Graph
# -> 복잡한 수학적 연산을 여러 기본 연산(Node)으로 분리하고 연산 간 의존 관계를 그래프로 표현한 구조
# -> 각 Node의 연산과 미분을 개별적으로 계산할 수 있다.
# -> Forward Propagation: Input -> Intermediate Values -> Output
# -> Backward Propagation: Output -> Local Gradient -> Input Gradient
# 
# 2. Gradient Propagation Rule
#   1) Upstream Gradient        -> 이후 연산에서 전달받은 Gradient
#   2) Local Gradient           -> 현재 Node의 연산에 대한 미분값
#   3) Downstream Gradeint      -> 이전 연산으로 전달할 Gradient    -> Downstream = Upstream x Local
# 
# 3. Gradient Accumulation
# -> 하나의 변수가 여러 연산 경로에서 사용될 경우, 각 경로에서 전다로디는 Gradient를 합산한다.
# 
# 4. Gradient Checking
#   1) Analytical Gradient: 수학적 미분식을 이용하여 계산한 Gradient
#   2) Numerical Gradient: 입력값의 미세한 변화를 이용하여 근사한 Gradient
# -> Analytical Gradient => Numerical Gradient => Comparison
# -> 직접 구현한 미분식 및 Backpropagation 검증에 활용
# -> Numerical Differentiation은 대규모 모델의 실제 학습에 사용하기엔 연산량이 too much함
   

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Define input values
x = -2.0
y = 5.0
z = -4.0


# 2. Define original function
def function(x, y, z):
    return (x + y) * z


# 3. Forward propagation
q = x + y
f = q * z

print("===== Forward Propagation =====")
print(f"x = {x}")
print(f"y = {y}")
print(f"z = {z}")
print(f"q = x + y = {q}")
print(f"f = q * z = {f}")


# 4. Backward propagation

# Initial gradient
df_df = 1.0

# Multiplication gate
df_dq = df_df * z
df_dz = df_df * q

# Addition gate
dq_dx = 1.0
dq_dy = 1.0

# Chain rule
df_dx = df_dq * dq_dx
df_dy = df_dq * dq_dy

print("\n===== Backward Propagation =====")
print(f"df/df = {df_df}")
print(f"df/dq = {df_dq}")
print(f"df/dx = {df_dx}")
print(f"df/dy = {df_dy}")
print(f"df/dz = {df_dz}")


# 5. Numerical gradient verification
h = 1e-5

num_dx = (
    function(x + h, y, z)
    - function(x - h, y, z)
) / (2 * h)

num_dy = (
    function(x, y + h, z)
    - function(x, y - h, z)
) / (2 * h)

num_dz = (
    function(x, y, z + h)
    - function(x, y, z - h)
) / (2 * h)


# 6. Compare gradients
analytical = np.array([
    df_dx, df_dy, df_dz
])

numerical = np.array([
    num_dx, num_dy, num_dz
])

error = np.abs(analytical - numerical)

print("\n===== Gradient Verification =====")
print("Analytical:", analytical)
print("Numerical :", numerical)
print("Error     :", error)

print(
    "Gradient Check:",
    np.allclose(analytical, numerical)
)


# 7. Visualize gradient comparison
labels = ["df/dx", "df/dy", "df/dz"]
positions = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    positions - width / 2,
    analytical,
    width,
    label="Analytical Gradient"
)

ax.bar(
    positions + width / 2,
    numerical,
    width,
    label="Numerical Gradient"
)

ax.set_xticks(positions)
ax.set_xticklabels(labels)

ax.set_title("Gradient Verification")
ax.set_ylabel("Gradient")

ax.axhline(0, color="black")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()


# 8. Save experimental results
result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "04_computational_graph.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
