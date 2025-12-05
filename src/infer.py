from prepare_data import prepare_dataset
from data import build_dataloaders

import torch
from torchvision import models, transforms
from PIL import Image
from prepare_data import prepare_dataset
from pathlib import Path
import random
# from data import build_dataloaders  # Corrected import statement

def load_model(classes, device):
    """Loads the pre-trained ResNet18 model."""
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    model.load_state_dict(torch.load("models/final/pneumonia_model.pth", map_location=device))
    model.eval()
    return model

def predict(image_path, model, classes, device):
    """Performs inference on a single image."""
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img)
        _, pred = output.max(1)
    return classes[pred.item()]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    raw_dir, prepared_dir = prepare_dataset()
    _, _, _, classes = build_dataloaders(data_dir=prepared_dir)

    model = load_model(classes, device)

    test_normal_path = Path(prepared_dir) / "test" / "NORMAL"
    test_pneumonia_path = Path(prepared_dir) / "test" / "PNEUMONIA"

    if test_normal_path.exists() and any(test_normal_path.iterdir()):
        test_image_path = random.choice(list(test_normal_path.iterdir()))
    else:
        print(f"Error: The test 'NORMAL' directory is empty or does not exist at {test_normal_path}.")
        return
    
    if not test_image_path.is_file():
        print(f"Error: Could not find a valid image file in {test_image_path}.")
        return
    
    prediction = predict(str(test_image_path), model, classes, device)
    print(f"Prediction for {test_image_path.name}: {prediction}")

if __name__ == "__main__":
    main()





# # infer.py
# from data import build_dataloaders
# import torch
# from torchvision import models, transforms
# from PIL import Image
# from prepare_data import prepare_dataset
# from pathlib import Path

# def load_model(classes, device):
#     model = models.resnet18(weights=None)
#     model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
#     model = model.to(device)
#     model.load_state_dict(torch.load("models/final/pneumonia_model.pth", map_location=device))
#     model.eval()
#     return model

# def predict(image_path, model, classes, device):
#     img = Image.open(image_path).convert("RGB")
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet normalization
#     ])
#     img = transform(img).unsqueeze(0).to(device)
#     with torch.no_grad():
#         output = model(img)
#         _, pred = output.max(1)
#     return classes[pred.item()]

# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # Get prepared data path to retrieve class names
#     raw_dir, prepared_dir = prepare_dataset()
#     _, _, _, classes = build_dataloaders(data_dir=prepared_dir)

#     model = load_model(classes, device)
#     test_image = "path/to/your_test_image.jpeg"  # ⚠️ Replace this with a real path
    
#     # Ensure the image path exists
#     if not Path(test_image).exists():
#         print(f"Error: The image file '{test_image}' was not found.")
#         return

#     prediction = predict(test_image, model, classes, device)
#     print(f"Prediction for {test_image}: {prediction}")

# if __name__ == "__main__":
#     main()