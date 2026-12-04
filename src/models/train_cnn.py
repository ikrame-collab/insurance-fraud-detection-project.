"""Train a damage-severity CNN (MobileNetV2, transfer learning).

Run from the project root:
    python src/models/train_cnn.py --smoke     # 1 quick epoch on a few images
    python src/models/train_cnn.py             # full training (6 epochs)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "images" / "data3a"
MODEL_PATH = ROOT / "models" / "cnn_severity.pt"
REPORT_PATH = ROOT / "reports" / "cnn_metrics.json"
SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics


def make_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model


def few_per_class(dataset: datasets.ImageFolder, n: int) -> Subset:
    """Smoke test helper: keep only n images of each class."""
    targets = np.array(dataset.targets)
    idx = np.concatenate([np.where(targets == c)[0][:n] for c in range(len(dataset.classes))])
    return Subset(dataset, idx.tolist())


def run_epoch(model, loader, device, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="tiny quick run to test the setup")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_tf, eval_tf = make_transforms()
    train_ds = datasets.ImageFolder(DATA / "training", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA / "validation", transform=eval_tf)
    classes = train_ds.classes
    assert classes == val_ds.classes, "training and validation classes differ"
    print("classes:", classes, "| train:", len(train_ds), "| val:", len(val_ds))

    epochs = args.epochs
    if args.smoke:
        train_ds, val_ds, epochs = few_per_class(train_ds, 8), few_per_class(val_ds, 8), 1

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_model(len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Fixed number of epochs, no "best epoch" picking: the validation set is the
    # only held-out set, so choosing on it would make the final score optimistic.
    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, device, loss_fn, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, device, loss_fn)
        scheduler.step()
        print(f"epoch {epoch}/{epochs}  train acc={tr_acc:.3f}  val acc={va_acc:.3f}  "
              f"val loss={va_loss:.3f}  ({time.time() - start:.0f}s)")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            y_pred += model(images.to(device)).argmax(1).cpu().tolist()
            y_true += labels.tolist()
    report = classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                   target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
    print(classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                target_names=classes, zero_division=0))
    print("confusion matrix (rows=true, cols=predicted):", cm)

    if args.smoke:
        print("smoke test finished: the setup works. Run without --smoke for real training.")
        return

    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(
        {"accuracy": report["accuracy"], "per_class": {c: report[c] for c in classes},
         "confusion_matrix": cm, "epochs": epochs, "n_train": len(train_ds), "n_val": len(val_ds)},
        indent=2))
    print(f"saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()