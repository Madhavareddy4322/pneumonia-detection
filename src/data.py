# data.py
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms
from pathlib import Path
import os
import torch

def get_transforms(img_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

def build_dataloaders(data_dir, img_size=224, batch_size=32, num_workers=4, pin_memory=True):
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    test_dir = Path(data_dir) / "test"

    if not all(d.exists() for d in [train_dir, val_dir, test_dir]):
        raise FileNotFoundError("One or more data folders not found. Please run prepare_data.py first.")

    train_ds = ImageFolder(root=str(train_dir), transform=get_transforms(img_size, train=True))
    val_ds = ImageFolder(root=str(val_dir), transform=get_transforms(img_size, train=False))
    test_ds = ImageFolder(root=str(test_dir), transform=get_transforms(img_size, train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
                             
    classes = train_ds.classes
    return train_loader, val_loader, test_loader, classes

def save_checkpoint(model, optimizer, epoch):
    import os
    os.makedirs("models/checkpoints", exist_ok=True)
    checkpoint_path = f"models/checkpoints/checkpoint_epoch{epoch+1}.pth"
    torch.save(model.state_dict(), checkpoint_path)

if __name__ == "__main__":
    from prepare_data import prepare_dataset
    raw_dir, prepared_dir = prepare_dataset()
    pin_memory = torch.cuda.is_available()
    train_loader, val_loader, test_loader, classes = build_dataloaders(data_dir=prepared_dir, pin_memory=False)
    print("Classes:", classes)
    print("Number of training samples:", len(train_loader.dataset))
    print("Number of validation samples:", len(val_loader.dataset))
    print("Number of test samples:", len(test_loader.dataset))

    # Check one batch
    images, labels = next(iter(train_loader))
    print("Batch images shape:", images.shape)
    print("Batch labels:", labels)