# <Practice 04: Dataset & DataLoader>
# 1. Dataset & DataLoader
# -> Dataset: 개별 Sample과 Label을 관리하는 객체
# -> DataLoader: 여러 Sample을 Batch 단위로 구성하여 모델레 공급
# -> DataLoader의 기본 Batch 구성에서 Batch Dimension 추가
# 
# 2. DataLoader Argument
#   1) batch_size   => Batch당 Sample 개수
#   2) shuffle      => 데이터 순위 섞기
#   3) num_workers  => 데이터 로딩 Worker 수
#   4) drop_last    => 마지막 불완전 Batch 제외 여부
# -> Iteration per Epoch (drop_lost = False)
# 
# 3. Transform
# -> Raw Image => Resize => ToTensor => Normalize
# -> ToTensor
# -> Normalize
# -> Compose: 여러 Transform을 순차적으로 연결
# 
# 4. Custom Dataset
#   1) __init__()       => 데이터 초기화
#   2) __len__()        => Dataset 크기 반환
#   3) __getitem__()    => 개별 Sample 반환
# 
# 5. Overall Training Pipeline
# -> Dataset(Transform 포함) => DataLoader => Batch => Model => Loss => Backpropagation => Optimizer
# -> Training은 일반적으로 shuffle = True, Test는 shuffle = False


import torch
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from pathlib import Path


torch.manual_seed(42)


# =====================================
# 1. Custom Dataset
# =====================================

class MyDataset(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =====================================
# 2. Sample Dataset
# =====================================

X = torch.arange(
    20, dtype=torch.float32
).reshape(10, 2)

y = torch.arange(10) % 2

dataset = MyDataset(X, y)

print("===== Custom Dataset =====")

print("Dataset Size:", len(dataset))
print("First Sample:", dataset[0])
print("Second Sample:", dataset[1])


# =====================================
# 3. DataLoader
# =====================================

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    drop_last=False
)

print("\n===== DataLoader =====")

print("Iterations per Epoch:", len(loader))

for batch_idx, (inputs, labels) in enumerate(loader):

    print(f"\nBatch {batch_idx + 1}")

    print("Input Shape:", inputs.shape)
    print("Label Shape:", labels.shape)

    print("Inputs:")
    print(inputs)

    print("Labels:", labels)


# =====================================
# 4. Shuffle & Drop Last
# =====================================

shuffle_loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

print("\n===== Shuffle =====")

for inputs, labels in shuffle_loader:
    print(inputs)


drop_loader = DataLoader(
    dataset,
    batch_size=4,
    drop_last=True
)

print("\n===== Drop Last =====")

print("drop_last=False:", len(loader))
print("drop_last=True:", len(drop_loader))


# =====================================
# 5. MNIST Transform
# =====================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5,),
        (0.5,)
    )
])

data_dir = Path.home() / ".cache" / "uvl_datasets"


# =====================================
# 6. MNIST Dataset
# =====================================

mnist_dataset = datasets.MNIST(
    root=str(data_dir),
    train=True,
    download=True,
    transform=transform
)

image, label = mnist_dataset[0]

print("\n===== MNIST Dataset =====")

print("Dataset Size:", len(mnist_dataset))
print("Image Shape:", image.shape)
print("Image dtype:", image.dtype)
print("Label:", label)

print("Min Pixel:", image.min().item())
print("Max Pixel:", image.max().item())


# =====================================
# 7. MNIST DataLoader
# =====================================

mnist_loader = DataLoader(
    mnist_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

images, labels = next(iter(mnist_loader))

print("\n===== MNIST Batch =====")

print("Iterations per Epoch:", len(mnist_loader))

print("Images Shape:", images.shape)
print("Images ndim:", images.ndim)

print("Labels Shape:", labels.shape)
print("Labels dtype:", labels.dtype)


# =====================================
# 8. Visualization
# =====================================

fig, axes = plt.subplots(
    2, 4, figsize=(10, 5)
)

for i, ax in enumerate(axes.ravel()):

    # Reverse normalization for display
    img = images[i] * 0.5 + 0.5

    ax.imshow(
        img.squeeze(),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        f"Label: {labels[i].item()}"
    )

    ax.axis("off")

plt.suptitle("MNIST DataLoader Batch")
plt.tight_layout()


# =====================================
# 9. Save Results
# =====================================

result_dir = (
    Path(__file__).resolve().parent.parent
    / "results"
)

result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / "04_dataset_dataloader.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
