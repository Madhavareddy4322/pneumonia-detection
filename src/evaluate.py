import torch
from data import build_dataloaders
from torchvision import models
from pathlib import Path
from prepare_data import prepare_dataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    acc = correct/total
    print(f"Accuracy: {acc:.4f}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Get prepared data path without re-preparing
    raw_dir, prepared_dir = prepare_dataset()
    
    # Pass the prepared_dir path to build_dataloaders
    # Set pin_memory to False if using CPU to avoid the warning
    pin_memory = torch.cuda.is_available()
    _, _, test_loader, classes = build_dataloaders(data_dir=prepared_dir, pin_memory=pin_memory)

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    model.load_state_dict(torch.load("models/final/pneumonia_model.pth", map_location=device))

    print("✅ Model loaded. Evaluating on test set...")
    evaluate(model, test_loader, device)

    # Confusion matrix
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues")
    plt.title("Test Set Confusion Matrix")
    plt.savefig("outputs/figures/confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    main()
    
