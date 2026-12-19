"""Fine-tune a plant-disease CNN and export it for the API.

Dataset layout (ImageFolder): data/plant_images/<class_name>/*.jpg
Good sources: PlantVillage, PlantDoc (real-field photos; use it for validation to
measure the lab-vs-field gap), Kaggle "New Plant Diseases Dataset".

    pip install torch torchvision
    python train/train_classifier.py --data data/plant_images --epochs 8

Outputs models/plant_disease.pt (TorchScript) and models/classes.json, which
app/vision.py picks up automatically.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--val-split", type=float, default=0.2)
args = p.parse_args()

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.05), transforms.ToTensor(), norm])
val_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])

full = datasets.ImageFolder(args.data)
classes = full.classes
n_val = int(len(full) * args.val_split)
train_ds, val_ds = random_split(full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(42))
train_ds.dataset = datasets.ImageFolder(args.data, transform=train_tf)
val_ds.dataset = datasets.ImageFolder(args.data, transform=val_tf)
train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, args.batch, num_workers=2)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model.to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

best = 0.0
for epoch in range(args.epochs):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
    model.eval(); correct = 0
    with torch.no_grad():
        for x, y in val_dl:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    acc = correct / max(1, len(val_ds))
    print(f"epoch {epoch + 1}/{args.epochs} val_acc={acc:.4f}")
    if acc > best:
        best = acc
        model.eval()
        traced = torch.jit.trace(model.cpu(), torch.randn(1, 3, 224, 224))
        out = Path("models"); out.mkdir(exist_ok=True)
        traced.save(str(out / "plant_disease.pt"))
        (out / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
        model.to(device)
print(f"best val_acc={best:.4f}; model saved to models/")
