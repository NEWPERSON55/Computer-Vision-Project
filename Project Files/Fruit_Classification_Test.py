import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import tkinter as tk
from tkinter import filedialog, messagebox




# Load Mapping
with open("fruit_class_mapping.json", "r") as f:
    class_to_idx = json.load(f)

idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}


# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(torch.load("best_fruit_resnet18.pth", map_location="cpu"))
    model.eval()
    return model


def predict(image_path, model):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        _, pred = torch.max(output, 1)
        class_id = pred.item()

    return idx_to_class[class_id]


def open_file_dialog():
    filepath = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if filepath:
        result = predict(filepath, model)
        messagebox.showinfo("Prediction Result", f"Prediction: {result}")


if __name__ == "__main__":
    model = load_model()
    root = tk.Tk()
    root.title("Fruit Classifier")
    root.geometry("300x150")

    btn = tk.Button(root, text="Select Image", font=("Arial", 14), command=open_file_dialog)
    btn.pack(expand=True)

    root.mainloop()
