# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torchvision.models import ResNet18_Weights
from data import build_dataloaders
from prepare_data import prepare_dataset
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter


# ... (train_one_epoch and validate functions remain the same) ...
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss/len(loader), correct/total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return running_loss/len(loader), correct/total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare dataset first. This is a one-time operation.
    raw_dir, prepared_dir = prepare_dataset()

    # Load dataloaders from prepared folder
    pin_memory = torch.cuda.is_available()
    train_loader, val_loader, _, classes = build_dataloaders(data_dir=prepared_dir, batch_size=32, pin_memory=pin_memory)

    # Model: ResNet18 with weights argument
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # TensorBoard writer
    writer = SummaryWriter("outputs/logs/tensorboard")

    epochs = 5
    train_losses = []  # Track train losses for plotting
    with open("outputs/logs/training_log.txt", "w") as f:
        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            train_losses.append(train_loss)  # Save the train loss
            f.write(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}\n")
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

            # Log metrics to TensorBoard
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)

            # Save checkpoint
            os.makedirs("models/checkpoints", exist_ok=True)
            checkpoint_path = f"models/checkpoints/checkpoint_epoch{epoch+1}.pth"
            torch.save({
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                # add other info if needed
            }, checkpoint_path)

    # Save final model
    Path("models/final").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), "models/final/pneumonia_model.pth")
    print("✅ Model saved at models/final/pneumonia_model.pth")

    # Close the TensorBoard writer
    writer.close()

    # Plot training loss curve
    plt.plot(train_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.savefig("outputs/figures/train_loss_curve.png")
    plt.show()

if __name__ == "__main__":
    main()