import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class FoodFruitDataset(Dataset):
    def __init__(self, root_dir, transform=None):

        self.samples = []
        self.transform = transform

        # ----------------------------
        # 1) FOOD (label = 0)
        # ----------------------------
        food_root = os.path.join(root_dir, "Food")
        for class_name in os.listdir(food_root):
            class_folder = os.path.join(food_root, class_name)

            if not os.path.isdir(class_folder):
                continue

            for file in os.listdir(class_folder):
                img_path = os.path.join(class_folder, file)

                # Skip folders
                if os.path.isdir(img_path):
                    continue

                # Skip non-image files
                if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                self.samples.append((img_path, 0))  # food = 0

        # ----------------------------
        # 2) FRUIT (label = 1)
        # ----------------------------
        fruit_root = os.path.join(root_dir, "Fruit")
        for class_name in os.listdir(fruit_root):
            class_folder = os.path.join(fruit_root, class_name)

            if not os.path.isdir(class_folder):
                continue

            images_folder = os.path.join(class_folder, "Images")

            if not os.path.exists(images_folder):
                continue

            for file in os.listdir(images_folder):
                img_path = os.path.join(images_folder, file)

                if os.path.isdir(img_path):
                    continue

                if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                self.samples.append((img_path, 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ========================================
# TRANSFORMS
# ========================================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# =========================
# CREATE DATA LOADERS
# =========================

train_dataset = FoodFruitDataset("Dataset/Train", transform=transform)
val_dataset = FoodFruitDataset("Dataset/Validation", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
