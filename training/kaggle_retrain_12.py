"""
MedVision focused retraining pipeline.

Keeps only classes with defensible public data:
  Chest: Normal, Pneumonia, Tuberculosis
  Brain: Normal, Glioma, Meningioma, Pituitary Tumor
  Eye:   Normal, Diabetic Retinopathy, Glaucoma,
         Age Related Macular Degeneration, Hypertensive Retinopathy

Run on Kaggle with the datasets listed in kaggle_kernel/kernel-metadata.json.
Checkpoints are saved only from validation performance, never training loss.
"""

import gc
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

# Kaggle's newest PyTorch build dropped sm_60, but GPU jobs can still receive P100s.
# Install the last compatible official wheel before importing torch.
gpu_name = os.popen(
    "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null"
).read()
if "P100" in gpu_name:
    print("P100 detected: installing an sm_60-compatible PyTorch build...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--force-reinstall",
        "torch==2.5.1", "torchvision==0.20.1",
        "--index-url", "https://download.pytorch.org/whl/cu121",
    ])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm


SEED = 42
EPOCHS = int(os.getenv("MEDVISION_EPOCHS", "25"))
PATIENCE = 6
TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.90
TARGET_MIN_RECALL = 0.85
INPUT_ROOT = Path("/kaggle/input")
OUTPUT_DIR = Path("/kaggle/working/medvision_checkpoints")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHEST_CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]
BRAIN_CLASSES = ["Normal", "Glioma", "Meningioma", "Pituitary Tumor"]
EYE_CLASSES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Age Related Macular Degeneration",
    "Hypertensive Retinopathy",
]


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything()
print(f"Device: {DEVICE}")


def image_files(folder):
    if folder is None or not folder.exists():
        return []
    return [
        p for p in folder.rglob("*")
        if (
            p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            and not p.name.startswith("._")
            and "__MACOSX" not in p.parts
        )
    ]


def find_dataset(*tokens):
    matches = []
    normalized_tokens = [token.lower().replace("_", "-") for token in tokens]
    for root, directories, _ in os.walk(INPUT_ROOT):
        for directory in directories:
            child = Path(root) / directory
            relative = str(child.relative_to(INPUT_ROOT)).lower().replace("_", "-")
            if all(token in relative for token in normalized_tokens):
                matches.append(child)
    if not matches:
        raise FileNotFoundError(f"Required Kaggle dataset not attached: {tokens}")
    # Pick the shallowest matching dataset root, not one of its class subfolders.
    return min(matches, key=lambda path: len(path.parts))


class LabeledImages(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, int(self.labels[index])


TRAIN_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.12, contrast=0.15),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EYE_TRAIN_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(12),
    T.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.08),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def balanced_split(paths, labels, test_size=0.20):
    paths = np.asarray(paths, dtype=object)
    labels = np.asarray(labels, dtype=np.int64)
    train_p, val_p, train_y, val_y = train_test_split(
        paths, labels, test_size=test_size, random_state=SEED, stratify=labels
    )
    return train_p.tolist(), val_p.tolist(), train_y.tolist(), val_y.tolist()


def make_loaders(paths, labels, train_transform, batch_size):
    train_p, val_p, train_y, val_y = balanced_split(paths, labels)
    counts = Counter(train_y)
    sample_weights = [1.0 / counts[label] for label in train_y]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_ds = LabeledImages(train_p, train_y, train_transform)
    val_ds = LabeledImages(val_p, val_y, VAL_TRANSFORM)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, num_workers=2,
        pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2,
        pin_memory=True, persistent_workers=True
    )
    return train_loader, val_loader


def collect_chest():
    pneumonia_root = find_dataset("chest", "xray", "pneumonia")
    tb_root = find_dataset("tuberculosis")
    buckets = {name: [] for name in CHEST_CLASSES}

    for folder in pneumonia_root.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name.lower()
        if name == "normal":
            buckets["Normal"].extend(image_files(folder))
        elif name == "pneumonia":
            buckets["Pneumonia"].extend(image_files(folder))

    for folder in tb_root.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name.lower()
        if name == "tuberculosis":
            buckets["Tuberculosis"].extend(image_files(folder))
        elif name == "normal":
            buckets["Normal"].extend(image_files(folder))

    return flatten_buckets(buckets, CHEST_CLASSES, max_per_class=3500)


def collect_brain():
    root = find_dataset("brain", "tumor")
    aliases = {
        "notumor": "Normal",
        "no_tumor": "Normal",
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "pituitary": "Pituitary Tumor",
    }
    buckets = {name: [] for name in BRAIN_CLASSES}
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        normalized = folder.name.lower().replace(" ", "_")
        for token, target in aliases.items():
            if token in normalized:
                buckets[target].extend(image_files(folder))
                break
    return flatten_buckets(buckets, BRAIN_CLASSES, max_per_class=3000)


def eye_keyword_label(text):
    text = str(text).strip().lower()
    matches = []
    rules = [
        ("Diabetic Retinopathy", ("diabetic retinopathy",)),
        ("Glaucoma", ("glaucoma",)),
        ("Age Related Macular Degeneration", ("age-related macular degeneration", "macular degeneration")),
        ("Hypertensive Retinopathy", ("hypertensive retinopathy", "hypertension")),
    ]
    for label, terms in rules:
        if any(term in text for term in terms):
            matches.append(label)
    if text in {"normal fundus", "normal"}:
        matches.append("Normal")
    return matches[0] if len(set(matches)) == 1 else None


def collect_eye():
    root = find_dataset("ocular")
    csv_candidates = list(root.rglob("full_df.csv"))
    image_dirs = [p for p in root.rglob("preprocessed_images") if p.is_dir()]
    if not csv_candidates or not image_dirs:
        raise FileNotFoundError("ODIR full_df.csv or preprocessed_images not found")

    df = pd.read_csv(csv_candidates[0])
    image_dir = image_dirs[0]
    buckets = {name: [] for name in EYE_CLASSES}
    sides = [
        ("Left-Fundus", "Left-Diagnostic Keywords"),
        ("Right-Fundus", "Right-Diagnostic Keywords"),
    ]
    for _, row in df.iterrows():
        for file_col, keyword_col in sides:
            label = eye_keyword_label(row.get(keyword_col, ""))
            if label is None:
                continue
            path = image_dir / str(row[file_col])
            if path.exists():
                buckets[label].append(path)
    return flatten_buckets(buckets, EYE_CLASSES, max_per_class=1800)


def flatten_buckets(buckets, class_names, max_per_class):
    paths, labels = [], []
    rng = random.Random(SEED)
    for index, name in enumerate(class_names):
        # Some Kaggle archives contain duplicate directory trees. Keep one file
        # per filename so copies cannot leak across train and validation splits.
        by_filename = {}
        for path in buckets[name]:
            if not path.name.startswith("._") and "__MACOSX" not in path.parts:
                by_filename.setdefault(path.name.lower(), path)
        unique = list(by_filename.values())
        rng.shuffle(unique)
        selected = unique[:max_per_class]
        if len(selected) < 100:
            raise RuntimeError(f"{name}: only {len(selected)} images; refusing unreliable training")
        paths.extend(selected)
        labels.extend([index] * len(selected))
        print(f"{name}: {len(selected)} images")
    return paths, labels


def build_model(modality, num_classes):
    if modality == "chest":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(nn.Linear(model.classifier.in_features, num_classes))
        return model
    if modality == "brain":
        model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Sequential(
            nn.Linear(model.classifier[2].in_features, num_classes)
        )
        return model
    model = models.efficientnet_b5(weights=models.EfficientNet_B5_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35), nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model


@torch.no_grad()
def evaluate(model, loader, class_names):
    model.eval()
    expected, predicted = [], []
    for images, labels in loader:
        logits = model(images.to(DEVICE, non_blocking=True))
        predicted.extend(logits.argmax(1).cpu().tolist())
        expected.extend(labels.tolist())
    accuracy = accuracy_score(expected, predicted)
    macro_f1 = f1_score(expected, predicted, average="macro", zero_division=0)
    recalls = recall_score(
        expected, predicted, labels=list(range(len(class_names))),
        average=None, zero_division=0
    )
    return accuracy, macro_f1, recalls, expected, predicted


def train_one(modality, class_names, paths, labels, filename, batch_size, transform):
    train_loader, val_loader = make_loaders(paths, labels, transform, batch_size)
    model = build_model(modality, len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer, max_lr=2e-4, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    best_f1, stale = -1.0, 0
    best_metrics = None
    output_path = OUTPUT_DIR / filename

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"{modality} {epoch}/{EPOCHS}"):
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item()

        accuracy, macro_f1, recalls, y_true, y_pred = evaluate(model, val_loader, class_names)
        print(
            f"{modality} epoch={epoch} loss={running_loss/len(train_loader):.4f} "
            f"val_accuracy={accuracy:.4f} macro_f1={macro_f1:.4f} "
            f"min_recall={recalls.min():.4f}"
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            stale = 0
            best_metrics = (accuracy, macro_f1, recalls, y_true, y_pred)
            torch.save(model.state_dict(), output_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Early stopping {modality}")
                break

    accuracy, macro_f1, recalls, y_true, y_pred = best_metrics
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    passed = (
        accuracy >= TARGET_ACCURACY
        and macro_f1 >= TARGET_MACRO_F1
        and recalls.min() >= TARGET_MIN_RECALL
    )
    report = {
        "modality": modality,
        "classes": class_names,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_recall": {name: float(value) for name, value in zip(class_names, recalls)},
        "gate_passed": bool(passed),
        "gate": {
            "accuracy": TARGET_ACCURACY,
            "macro_f1": TARGET_MACRO_F1,
            "minimum_class_recall": TARGET_MIN_RECALL,
        },
    }
    (OUTPUT_DIR / f"{modality}_validation.json").write_text(json.dumps(report, indent=2))
    if not passed:
        print(f"WARNING: {modality} did not pass the production validation gate.")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main():
    jobs = [
        ("chest", CHEST_CLASSES, collect_chest, "best_chest_focused_model.pth", 24, TRAIN_TRANSFORM),
        ("brain", BRAIN_CLASSES, collect_brain, "best_brain_focused_model.pth", 12, TRAIN_TRANSFORM),
        ("eye", EYE_CLASSES, collect_eye, "best_eye_focused_model.pth", 8, EYE_TRAIN_TRANSFORM),
    ]
    reports = {}
    for modality, classes, collector, filename, batch_size, transform in jobs:
        print(f"\n{'=' * 70}\nTraining {modality}: {classes}\n{'=' * 70}")
        paths, labels = collector()
        reports[modality] = train_one(
            modality, classes, paths, labels, filename, batch_size, transform
        )
    (OUTPUT_DIR / "validation_summary.json").write_text(json.dumps(reports, indent=2))
    all_passed = all(report["gate_passed"] for report in reports.values())
    print(f"\nProduction gate: {'PASSED' if all_passed else 'NOT PASSED'}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
