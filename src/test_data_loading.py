from data import build_dataloaders
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
from pathlib import Path

prepared_dir = Path("data/prepared")
train_dir = prepared_dir / "train"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
train_dataset = ImageFolder(root=str(train_dir), transform=transform)
print("Classes:", train_dataset.classes)
print("Number of training samples:", len(train_dataset))

loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
images, labels = next(iter(loader))
print("Batch shape:", images.shape)
print("Labels:", labels)

train_loader, val_loader, test_loader, classes = build_dataloaders(data_dir="data/prepared", batch_size=32)
print(classes)