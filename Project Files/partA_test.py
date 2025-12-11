import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import tkinter as tk
from tkinter import filedialog, messagebox


# Load model
def load_model(model_path="best_partA_resnet18.pth"):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Predict function
def predict_image(image_path, model):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = outputs.max(1)

    label_map = {0: "Food", 1: "Fruit"}
    return label_map[predicted.item()]

# =============================
# GUI Function
# =============================
def open_file_dialog():
    filepath = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if filepath:
        result = predict_image(filepath, model)
        messagebox.showinfo("Prediction Result", f"Prediction: {result}")


# Run test
if __name__ == "__main__":
    model = load_model()
    root = tk.Tk()
    root.title("Food vs Fruit Classifier")
    root.geometry("300x150")

    btn = tk.Button(root, text="Select Image", font=("Arial", 14), command=open_file_dialog)
    btn.pack(expand=True)

    root.mainloop()