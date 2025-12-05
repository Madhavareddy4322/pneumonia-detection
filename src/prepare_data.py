import zipfile
import os
import shutil
from pathlib import Path
from torchvision import models
from torchvision.models import ResNet18_Weights


VALID_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

def unzip_archive(zip_path, extract_to):
    """Unzip the given archive.zip to the target directory."""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    Path(extract_to).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print(f"✅ Extracted {zip_path} to {extract_to}")


def flatten_and_fix_extensions(base_dir):
    """
    Flatten nested folders and fix image extensions to lowercase valid ones.
    """
    for split in ["train", "val", "test"]:
        split_dir = Path(base_dir) / split
        if not split_dir.exists():
            continue
        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue
            # Flatten nested folders
            for nested in cls_dir.iterdir():
                if nested.is_dir():
                    for f in nested.iterdir():
                        shutil.move(str(f), str(cls_dir))
                    nested.rmdir()
            # Fix extensions
            for img_file in cls_dir.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in VALID_EXTENSIONS:
                    if img_file.suffix != img_file.suffix.lower():
                        img_file.rename(img_file.with_suffix(img_file.suffix.lower()))
    print("✅ Flattened nested folders and fixed image extensions")



def copy_images_to_prepared(raw_dir, prepared_dir):
    """
    Copy images from raw_dir to prepared_dir, preserving split/class structure.
    Only copies files with valid image extensions.
    """
    for split in ["train", "val", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            src = Path(raw_dir) / split / cls
            dst = Path(prepared_dir) / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            if src.exists():
                for img_file in src.iterdir():
                    if img_file.is_file() and img_file.suffix.lower() in VALID_EXTENSIONS:
                        shutil.copy2(str(img_file), str(dst))
    print(f"📂 Images copied to prepared folder at {prepared_dir}")



def copy_images_to_prepared(raw_dir, prepared_dir):
    """
    Copy images from raw_dir to prepared_dir, preserving split/class structure.
    Only copies files with valid image extensions.
    """
    for split in ["train", "val", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            src = Path(raw_dir) / split / cls
            dst = Path(prepared_dir) / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            if src.exists():
                for img_file in src.iterdir():
                    if img_file.is_file() and img_file.suffix.lower() in VALID_EXTENSIONS:
                        shutil.copy2(str(img_file), str(dst))


def print_image_counts(prepared_dir):
    for split in ["train", "val", "test"]:
        split_dir = Path(prepared_dir) / split
        print(f"\n{split.capitalize()} set:")
        for cls in ["NORMAL", "PNEUMONIA"]:
            cls_dir = split_dir / cls
            if cls_dir.exists():
                count = sum(1 for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS)
                print(f"  {cls}: {count} images")
            else:
                print(f"  {cls}: Folder missing!")

def prepare_dataset():
    """
    Unzip archive.zip, flatten folders, fix extensions, and copy to data/prepared.
    Returns path to extracted raw chest_xray dataset.
    """
    project_root = Path(__file__).resolve().parents[1]

    zip_path = project_root / "data" / "raw" / "archive.zip"
    extract_to = project_root / "data" / "raw" / "chest_xray"
    prepared_dir = project_root / "data" / "prepared"

    # Step 1: Always unzip, overwrite if exists
    if extract_to.exists():
        shutil.rmtree(extract_to)
    unzip_archive(str(zip_path), str(extract_to))

    # Step 2: Flatten folders and fix extensions
    flatten_and_fix_extensions(extract_to)

    # Step 3: Copy images to prepared folder
    copy_images_to_prepared(extract_to, prepared_dir)

    print_image_counts(prepared_dir)

    return str(extract_to), str(prepared_dir)


if __name__ == "__main__":
    raw_dir, prepared_dir = prepare_dataset()
    print(f"Raw dataset: {raw_dir}")
    print(f"Prepared dataset: {prepared_dir}")

model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

# train_loader, val_loader, test_loader, classes = build_dataloaders(
#     data_dir=prepared_dir, batch_size=32, pin_memory=torch.cuda.is_available()
# )

def some_function():
    from data import build_dataloaders
    # use build_dataloaders here
