import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm

# =======================================
# 1) Load ResNet-18 Pretrained
# =======================================
def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Replace the classifier (FC layer) with 2 output classes
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)

    return model

# =======================================
# 2) Train & Validate
# =======================================
def train_model(model, train_loader, val_loader, num_epochs=10, lr=0.0001):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # -----------------------
        # Training
        # -----------------------
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100 * correct / total

        # -----------------------
        # Validation
        # -----------------------
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_acc = 100 * correct / total

        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f" Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        print(f" Val Loss:   {val_loss/len(val_loader):.4f}   | Val Acc:   {val_acc:.2f}%\n")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_partA_resnet18.pth")
            print(">> Saved new best model!")

    print("\nTraining finished. Best Validation Accuracy =", best_val_acc)
    return model

# =======================================
# 3) RUN Training
# =======================================
if __name__ == "__main__":
    from dataloader_partA import train_loader, val_loader  # Import your DataLoaders

    model = build_model()
    trained_model = train_model(model, train_loader, val_loader, num_epochs=2)
