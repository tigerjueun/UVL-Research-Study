# <Practice 01: Pytorch Tensor & Device>
# 1. Tensor & Data Type 
# -> Tensor: 다차원 수치 배열. Pytorch에서 모델 입력, Weight, Feature Map, Gradient 등을 표현   -> X = (N,C,H,W)
# -> Float 32 => 일반적인 학습 데이터 및 Weight
# -> int64 => Class Index 및 Label
# -> Memory = Nurel x ElementSize
# 
# 2. Tensor Operation
# -> Elemen-wise Multiplication: A * B
# -> Matrix Multiplication: A @ B
# -> (m,n) x (n,p) => (m,p)
# -> Fully Connected Layer: Y = XW_T + b
# 
# 3. Broadcasting
# -> 호환 가능한 서로 다른 Tensor Shape 간 연산
# -> (N,C) + (C, ) => (N,C)
# -> Bias를 여러 Batch 또는 공간 위치에 적용할 때 활용
# 
# 4. Device & Numpy
# -> Numpy => Tensor => Device => Operation => CPU => Numpy
# -> torch.from_numpy(): NumPy 배열과 메모리 공유
# -> 연산에 참여하는 Tensor와 모델의 Device가 일치해야 한다.


import torch
import numpy as np

# =====================================
# 1. Device
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Device:", device)


# =====================================
# 2. Tensor Dimension & Attributes
# =====================================

scalar = torch.tensor(5)

vector = torch.tensor([1, 2, 3])

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], dtype=torch.float32)

image = torch.zeros(8, 3, 128, 128)

tensors = {
    "Scalar": scalar,
    "Vector": vector,
    "Matrix": matrix,
    "Image Batch": image
}

for name, x in tensors.items():

    print(f"\n===== {name} =====")

    print("Shape:", tuple(x.shape))
    print("Dimension:", x.ndim)
    print("Elements:", x.numel())
    print("Data Type:", x.dtype)
    print("Device:", x.device)


# =====================================
# 3. Tensor Operations
# =====================================

A = torch.tensor([
    [1, 2],
    [3, 4]
], dtype=torch.float32)

B = torch.tensor([
    [5, 6],
    [7, 8]
], dtype=torch.float32)

print("\n===== Tensor Operations =====")

print("Element-wise Multiplication:")
print(A * B)

print("Matrix Multiplication:")
print(A @ B)


# =====================================
# 4. Broadcasting
# =====================================

X = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], dtype=torch.float32)

bias = torch.tensor([
    10, 20, 30
], dtype=torch.float32)

Y = X + bias

print("\n===== Broadcasting =====")

print("Input Shape:", X.shape)
print("Bias Shape:", bias.shape)
print("Output Shape:", Y.shape)
print(Y)


# =====================================
# 5. NumPy Conversion
# =====================================

array = np.array(
    [1, 2, 3],
    dtype=np.float32
)

tensor = torch.from_numpy(array)

print("\n===== NumPy Conversion =====")

print("NumPy:", array)
print("Tensor:", tensor)

tensor[0] = 100

print("Modified Tensor:", tensor)
print("Modified NumPy:", array)


# =====================================
# 6. Data Type & Memory
# =====================================

x = torch.zeros(
    16, 3, 640, 640,
    dtype=torch.float32
)

memory_bytes = (
    x.numel() * x.element_size()
)

memory_mib = memory_bytes / (1024 ** 2)

print("\n===== Tensor Memory =====")

print("Shape:", x.shape)
print("Elements:", x.numel())
print("Bytes per Element:", x.element_size())
print(f"Memory: {memory_mib:.2f} MiB")


# =====================================
# 7. Device Transfer
# =====================================

A = A.to(device)
B = B.to(device)

C = A @ B

print("\n===== Device Transfer =====")

print("A Device:", A.device)
print("B Device:", B.device)
print("C Device:", C.device)

print("Result:")
print(C)

# Convert back to NumPy
result = C.cpu().numpy()

print("NumPy Result:")
print(result)
