import os
import json
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm


# ================================
# Dataset Class
# ================================
class FruitDataset(Dataset):
    def __init__(self, root_dir, class_to_idx=None, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        class_names = sorted(os.listdir(root_dir))

        if class_to_idx is None:
            class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}

        self.class_to_idx = class_to_idx
        self.samples = []

        for cls_name in class_names:
            image_dir = os.path.join(root_dir, cls_name, "Images")

            for img_file in os.listdir(image_dir):
                img_path = os.path.join(image_dir, img_file)
                label = self.class_to_idx[cls_name]
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ================================
# Model Builder
# ================================
def build_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ================================
# Training Function
# ================================
def train_fruit_classifier(train_dir, val_dir, epochs=10, lr=1e-4):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Build datasets
    temp_dataset = FruitDataset(train_dir, transform=transform)
    class_to_idx = temp_dataset.class_to_idx

    train_dataset = FruitDataset(train_dir, class_to_idx, transform)
    val_dataset = FruitDataset(val_dir, class_to_idx, transform)

    # Save class mapping
    with open("fruit_class_mapping.json", "w") as f:
        json.dump(class_to_idx, f, indent=4)

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    num_classes = len(class_to_idx)
    model = build_model(num_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Training
        model.train()
        train_correct, train_total, train_loss = 0, 0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, pred = outputs.max(1)
            train_total += labels.size(0)
            train_correct += pred.eq(labels).sum().item()

        train_acc = 100 * train_correct / train_total

        # Validation
        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)

                outputs = model(imgs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, pred = outputs.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()

        val_acc = 100 * val_correct / val_total

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f" Train Acc: {train_acc:.2f}%  Loss: {train_loss / len(train_loader):.4f}")
        print(f" Val   Acc: {val_acc:.2f}%  Loss: {val_loss / len(val_loader):.4f}")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_fruit_resnet18.pth")
            print(">> Saved new BEST model!")

    print("\nTraining completed — Best Val Accuracy:", best_val_acc)


# ================================
# Main
# ================================
if __name__ == "__main__":
    train_fruit_classifier("Dataset/Train/Fruit", "Dataset/Validation/Fruit", epochs=10)

