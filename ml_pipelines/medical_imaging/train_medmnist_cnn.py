import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import medmnist
from medmnist import INFO
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Make backend/app importable so training and API share the exact CNN class
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.services.imaging_model import MedicalCNN, get_eval_transform


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, num_classes: int):
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.view(-1).long().to(device)

            logits = model(images)
            loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            total_loss += loss.item() * images.size(0)
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    avg_loss = total_loss / max(len(y_true), 1)

    if num_classes == 2:
        auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    return {
        "loss": round(float(avg_loss), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def export_sample_images(raw_test_dataset, class_names: list[str], out_dir: Path, per_class: int = 2):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {idx: 0 for idx in range(len(class_names))}

    for idx in range(len(raw_test_dataset)):
        img, label = raw_test_dataset[idx]
        class_idx = int(np.asarray(label).squeeze())
        if counts[class_idx] < per_class:
            safe_name = class_names[class_idx].lower().replace(" ", "_").replace("/", "_")[:24]
            filename = out_dir / f"sample_{safe_name}_{counts[class_idx] + 1}.png"
            img.save(filename)
            counts[class_idx] += 1
        if all(c >= per_class for c in counts.values()):
            break


def main():
    parser = argparse.ArgumentParser(description="Train PyTorch CNN on MedMNIST v2")
    parser.add_argument(
        "--dataset",
        type=str,
        default="pneumoniamnist",
        choices=["pneumoniamnist", "dermamnist", "bloodmnist", "breastmnist"],
        help="MedMNIST v2 2D dataset subset",
    )
    parser.add_argument("--size", type=int, default=64, choices=[28, 64, 128])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    info = INFO[args.dataset]
    DataClass = getattr(medmnist, info["python_class"])
    label_dict = info["label"]
    class_names = [label_dict[str(i)] for i in range(len(label_dict))]
    num_classes = len(class_names)

    print(f"Loading {args.dataset} ({args.size}x{args.size}) | Classes ({num_classes}): {class_names}")

    train_transform = transforms.Compose(
        [
            transforms.Resize((args.size, args.size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    eval_transform = get_eval_transform(args.size)

    data_root = Path(__file__).resolve().parent / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    train_ds = DataClass(split="train", transform=train_transform, download=True, root=str(data_root), size=args.size, as_rgb=True)
    val_ds = DataClass(split="val", transform=eval_transform, download=True, root=str(data_root), size=args.size, as_rgb=True)
    test_ds = DataClass(split="test", transform=eval_transform, download=True, root=str(data_root), size=args.size, as_rgb=True)
    raw_test_ds = DataClass(split="test", transform=None, download=True, root=str(data_root), size=args.size, as_rgb=True)

    # num_workers=0 avoids Windows multiprocessing spawn overhead
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Compute inverse-frequency class weights for imbalanced clinical datasets
    train_labels = np.asarray(train_ds.labels).reshape(-1).astype(int)
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(float)
    class_weights = len(train_labels) / (num_classes * np.maximum(class_counts, 1.0))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = MedicalCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    artifacts_dir = BACKEND_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "medmnist_cnn.pth"
    metrics_path = artifacts_dir / "medmnist_cnn_metrics.json"
    samples_dir = artifacts_dir / "sample_medmnist_images"

    history = []
    best_val_f1 = -1.0
    best_state = None

    print("\nStarting CNN training...\n")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.view(-1).long().to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == targets).sum().item())
            total += images.size(0)

        scheduler.step()
        train_loss = round(running_loss / max(total, 1), 4)
        train_acc = round(correct / max(total, 1), 4)
        val_metrics = evaluate(model, val_loader, criterion, device, num_classes)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_roc_auc": val_metrics["roc_auc"],
            }
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} "
            f"F1: {val_metrics['f1_macro']:.4f} AUC: {val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best checkpoint and run final held-out test evaluation
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion, device, num_classes)

    checkpoint = {
        "model_name": f"MedicalCNN ({args.dataset})",
        "dataset_flag": args.dataset,
        "image_size": args.size,
        "num_classes": num_classes,
        "class_names": class_names,
        "state_dict": best_state,
    }
    torch.save(checkpoint, model_path)

    report = {
        "model_name": checkpoint["model_name"],
        "architecture": "4-Block Custom PyTorch CNN (BatchNorm + AdaptiveAvgPool + Dropout)",
        "dataset": {
            "name": f"MedMNIST v2 - {args.dataset}",
            "description": info.get("description", ""),
            "image_size": args.size,
            "class_names": class_names,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
        },
        "test_metrics": test_metrics,
        "training_history": history,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    export_sample_images(raw_test_ds, class_names, samples_dir, per_class=2)

    print("\n=== Final Held-Out Test Set Results ===")
    print(
        f"Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Macro F1: {test_metrics['f1_macro']:.4f} | "
        f"ROC-AUC: {test_metrics['roc_auc']:.4f}"
    )
    print(f"Confusion Matrix: {test_metrics['confusion_matrix']}")
    print(f"Saved CNN checkpoint   -> {model_path}")
    print(f"Saved evaluation JSON  -> {metrics_path}")
    print(f"Saved sample test PNGs -> {samples_dir}")


if __name__ == "__main__":
    main()
