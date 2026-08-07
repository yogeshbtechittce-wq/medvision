"""
MedVision AI - Kaggle Training Script
======================================
Runs on Kaggle GPU (T4/P100 with 15GB VRAM).
Trains all 3 classifiers: Chest (DenseNet-121), Brain (ConvNeXt-Base), Eye (EfficientNet-B5).

SETUP:
1. Upload 'kaggle_custom_data' folder as a Kaggle dataset
2. Add this script as a Kaggle dataset or paste into a notebook
3. In notebook settings: Enable GPU (T4/P100)
4. In Add Input: Add your custom_data dataset + these public datasets:
   - masoudnickparvar/brain-tumor-mri-dataset
   - paultimothymooney/chest-xray-pneumonia
   - tawsifurrahman/tuberculosis-tb-chest-xray-dataset
   - andrewmvd/ocular-disease-recognition-odir5k

5. Run all cells
"""

import os
import sys
import gc
import time
import ast
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
from collections import Counter

# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# Kaggle paths
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_OUTPUT = "/kaggle/working"

def find_kaggle_input():
    """Auto-discover datasets in /kaggle/input/"""
    roots = {}
    for d in os.listdir(KAGGLE_INPUT):
        full = os.path.join(KAGGLE_INPUT, d)
        if not os.path.isdir(full):
            continue
        dl = d.lower()
        if "brain-tumor" in dl or "brain_tumor" in dl:
            roots["brain"] = full
        elif "chest-xray-pneumonia" in dl or "chest_xray" in dl:
            roots["chest_pneumonia"] = full
        elif "tuberculosis" in dl or "tb-chest" in dl:
            roots["chest_tb"] = full
        elif "ocular" in dl or "odir" in dl:
            roots["eye"] = full
        elif "custom_data" in dl or "medvision" in dl:
            roots["custom"] = full
    return roots

CHEST_CLASSES = ["Normal", "Pneumonia", "Tuberculosis", "Pleural Effusion",
                 "Pneumothorax", "Cardiomegaly", "Atelectasis", "Lung Nodule"]

BRAIN_CLASSES = ["Normal", "Glioma", "Meningioma", "Pituitary Tumor",
                 "Ischemic Stroke", "Hemorrhagic Stroke", "Multiple Sclerosis", "Brain Edema"]

EYE_CLASSES = ["Normal", "Diabetic Retinopathy", "Glaucoma",
               "Age Related Macular Degeneration", "Hypertensive Retinopathy",
               "Macular Edema", "Retinal Vein Occlusion", "Retinal Detachment"]


# ============================================================
# DATASETS
# ============================================================
class ChestXrayDataset(Dataset):
    CLASSES = CHEST_CLASSES
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        target = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, target


class BrainMRIDataset(Dataset):
    CLASSES = BRAIN_CLASSES
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


class EyeFundusDataset(Dataset):
    CLASSES = EYE_CLASSES
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


# ============================================================
# DATA LOADING
# ============================================================
def load_chest_data(roots):
    image_paths, labels = [], []
    
    chest_root = roots.get("chest_pneumonia")
    if chest_root:
        for subdir in ["chest_xray/chest_xray", "chest_xray", ""]:
            train_dir = os.path.join(chest_root, subdir, "train") if subdir else os.path.join(chest_root, "train")
            if os.path.exists(train_dir):
                break
        for cls_name, cls_idx in [("NORMAL", 0), ("PNEUMONIA", 1)]:
            d = os.path.join(train_dir, cls_name)
            if os.path.exists(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(d, f))
                        t = [0.0] * 8; t[cls_idx] = 1.0
                        labels.append(t)
    
    tb_root = roots.get("chest_tb")
    if tb_root:
        for candidate in ["TB_Chest_Radiography_Database", "Tuberculosis"]:
            tb_dir = os.path.join(tb_root, candidate)
            if os.path.exists(tb_dir):
                break
        for cls_name, cls_idx in [("Normal", 0), ("Tuberculosis", 2)]:
            d = os.path.join(tb_dir, cls_name)
            if os.path.exists(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(d, f))
                        t = [0.0] * 8; t[cls_idx] = 1.0
                        labels.append(t)
    
    print(f"Chest: {len(image_paths)} images")
    counts = [sum(1 for l in labels if l[i] > 0.5) for i in range(8)]
    for i, c in enumerate(CHEST_CLASSES):
        print(f"  {c}: {counts[i]}")
    return image_paths, labels


def load_brain_data(roots):
    image_paths, labels = [], []
    
    brain_root = roots.get("brain")
    if brain_root:
        folder_mapping = {
            "notumor": 0, "no_tumor": 0, "normal": 0, "healthy": 0,
            "pituitary": 3, "pituitary_tumor": 3,
            "meningioma": 2, "meningioma_tumor": 2,
            "glioma": 1, "glioma_tumor": 1,
        }
        for split in ["Training", "Testing", "train", "test"]:
            d = os.path.join(brain_root, split)
            if not os.path.exists(d):
                continue
            for folder_name in os.listdir(d):
                fp = os.path.join(d, folder_name)
                if not os.path.isdir(fp):
                    continue
                fn_lower = folder_name.lower()
                label = None
                for key, idx in folder_mapping.items():
                    if key in fn_lower:
                        label = idx
                        break
                if label is None:
                    continue
                for f in sorted(os.listdir(fp)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(fp, f))
                        labels.append(label)
    
    custom = roots.get("custom")
    if custom:
        # Stroke CT -> Ischemic Stroke (4)
        stroke_dir = os.path.join(custom, "brain_stroke")
        for cls, lbl in [("Stroke", 4), ("Normal", 0)]:
            d = os.path.join(stroke_dir, cls)
            if os.path.exists(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(d, f))
                        labels.append(lbl)
        
        # BraTS edema -> Brain Edema (7)
        edema_img = os.path.join(custom, "brain_edema", "images")
        if os.path.exists(edema_img):
            for f in sorted(os.listdir(edema_img)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(edema_img, f))
                    labels.append(7)
    
    print(f"Brain: {len(image_paths)} images")
    counts = Counter(labels)
    for i, c in enumerate(BRAIN_CLASSES):
        print(f"  {c}: {counts.get(i, 0)}")
    return image_paths, labels


def load_eye_data(roots):
    image_paths, labels = [], []
    
    eye_root = roots.get("eye")
    if not eye_root:
        return image_paths, labels
    
    csv_path = None
    img_dir = None
    for candidate_csv in [os.path.join(eye_root, "full_df.csv"),
                          os.path.join(eye_root, "ODIR-5K/full_df.csv"),
                          os.path.join(eye_root, "ODIR-5K/ODIR-5K/full_df.csv")]:
        if os.path.exists(candidate_csv):
            csv_path = candidate_csv
            break
    for candidate_img in [os.path.join(eye_root, "preprocessed_images"),
                          os.path.join(eye_root, "ODIR-5K/ODIR-5K/Training Images"),
                          os.path.join(eye_root, "ODIR-5K/ODIR-5K/Testing Images")]:
        if os.path.exists(candidate_img):
            img_dir = candidate_img
            break
    
    if csv_path and img_dir:
        df = pd.read_csv(csv_path)
        odir_to_ours_map = [0, 1, 2, 7, 3, 4, 5, 6]
        for _, row in df.iterrows():
            for side in ['Left-Fundus', 'Right-Fundus']:
                img_name = row.get(side, None)
                if pd.isna(img_name):
                    continue
                img_path = os.path.join(img_dir, str(img_name))
                if not os.path.exists(img_path):
                    base = os.path.splitext(str(img_name))[0]
                    for ext in ['.jpg', '.jpeg', '.png']:
                        if os.path.exists(os.path.join(img_dir, base + ext)):
                            img_path = os.path.join(img_dir, base + ext)
                            break
                    else:
                        continue
                target_raw = row.get('target', None)
                if target_raw is None:
                    continue
                if isinstance(target_raw, str):
                    target_list = ast.literal_eval(target_raw)
                else:
                    target_list = target_raw
                our_target = [0.0] * 8
                for odir_idx, our_idx in enumerate(odir_to_ours_map):
                    if target_list[odir_idx] == 1:
                        our_target[our_idx] = 1.0
                label = our_target.index(1.0) if 1.0 in our_target else None
                if label is not None:
                    image_paths.append(img_path)
                    labels.append(label)
    
    print(f"Eye: {len(image_paths)} images")
    counts = Counter(labels)
    for i, c in enumerate(EYE_CLASSES):
        print(f"  {c}: {counts.get(i, 0)}")
    return image_paths, labels


# ============================================================
# TRANSFORMS
# ============================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_chest_transforms():
    train = T.Compose([T.Resize((256, 256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                       T.RandomRotation(10), T.ColorJitter(0.2, 0.2),
                       T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    val = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return train, val

def get_brain_transforms():
    train = T.Compose([T.Resize((256, 256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                       T.RandomVerticalFlip(0.3), T.RandomRotation(15),
                       T.ColorJitter(0.15, 0.15),
                       T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    val = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return train, val

def get_eye_transforms():
    train = T.Compose([T.Resize((256, 256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                       T.RandomVerticalFlip(0.3), T.RandomRotation(20),
                       T.ColorJitter(0.2, 0.2, 0.1),
                       T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    val = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return train, val


# ============================================================
# TRAINING UTILS
# ============================================================
def split_data(image_paths, labels, val_ratio=0.15, seed=42):
    np.random.seed(seed)
    n = len(image_paths)
    indices = np.random.permutation(n)
    n_val = int(n * val_ratio)
    val_idx, train_idx = indices[:n_val], indices[n_val:]
    return ([image_paths[i] for i in train_idx], [labels[i] for i in train_idx]), \
           ([image_paths[i] for i in val_idx], [labels[i] for i in val_idx])


# ============================================================
# TRAIN CHEST MODEL
# ============================================================
def train_chest_model(image_paths, labels, epochs=15, batch_size=16, lr=1e-4):
    print("\n" + "=" * 60)
    print("  CHEST X-RAY TRAINING (DenseNet-121)")
    print("=" * 60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_tf, val_tf = get_chest_transforms()
    
    train_ds = ChestXrayDataset(train_paths, train_labels, train_tf)
    val_ds = ChestXrayDataset(val_paths, val_labels, val_tf)
    
    label_counts = np.sum(train_labels, axis=0)
    label_weights = 1.0 / (label_counts + 1)
    sample_weights = [sum(label_weights[i] for i in range(8) if l[i] > 0.5) for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    model = models.densenet121(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, 8), nn.Sigmoid())
    model = model.to(DEVICE)
    
    for param in list(model.parameters())[:-10]:
        param.requires_grad = False
    
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    best_f1 = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds, all_targets = [], []
        
        for images, targets in tqdm(train_loader, desc=f"Chest {epoch+1}/{epochs}"):
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            all_preds.append((outputs > 0.5).float().cpu().numpy())
            all_targets.append(targets.cpu().numpy())
        
        train_f1 = f1_score(np.vstack(all_targets), np.vstack(all_preds), average='macro', zero_division=0)
        
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(DEVICE), targets.to(DEVICE)
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                val_loss += loss.item() * images.size(0)
                val_preds.append((outputs > 0.5).float().cpu().numpy())
                val_targets.append(targets.cpu().numpy())
        
        val_loss /= len(val_loader.dataset)
        val_preds, val_targets = np.vstack(val_preds), np.vstack(val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Loss: {val_loss:.4f} F1: {val_f1:.3f} (train: {train_f1:.3f})")
        for i, c in enumerate(CHEST_CLASSES):
            print(f"  {c}: F1={f1_score(val_targets[:, i], val_preds[:, i], zero_division=0):.3f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_chest_model.pth"))
            print(f"  Saved (F1: {best_f1:.4f})")
    
    torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_chest_model.pth"))
    print(f"\nChest done! Best F1: {best_f1:.4f}")
    del model, train_loader, val_loader
    gc.collect(); torch.cuda.empty_cache()
    return best_f1


# ============================================================
# TRAIN BRAIN MODEL
# ============================================================
def train_brain_model(image_paths, labels, epochs=15, batch_size=16, lr=1e-4):
    print("\n" + "=" * 60)
    print("  BRAIN MRI TRAINING (ConvNeXt-Base)")
    print("=" * 60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_tf, val_tf = get_brain_transforms()
    
    train_ds = BrainMRIDataset(train_paths, train_labels, train_tf)
    val_ds = BrainMRIDataset(val_paths, val_labels, val_tf)
    
    n_classes = len(BRAIN_CLASSES)
    label_counts = Counter(train_labels)
    class_weights = {i: 1.0 / (label_counts.get(i, 1)) for i in range(n_classes)}
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    model = models.convnext_base(weights="IMAGENET1K_V1")
    model.classifier[2] = nn.Sequential(nn.Linear(model.classifier[2].in_features, n_classes), nn.Sigmoid())
    model = model.to(DEVICE)
    
    for param in list(model.parameters())[:-15]:
        param.requires_grad = False
    
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    best_f1 = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds, all_targets = [], []
        
        for images, targets in tqdm(train_loader, desc=f"Brain {epoch+1}/{epochs}"):
            images = images.to(DEVICE)
            targets_oh = torch.zeros(images.size(0), n_classes, device=DEVICE)
            targets_oh.scatter_(1, targets.unsqueeze(1).long(), 1.0)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets_oh)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
        
        train_f1 = f1_score(np.concatenate(all_targets), np.concatenate(all_preds), average='macro', zero_division=0)
        
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(DEVICE)
                targets_oh = torch.zeros(images.size(0), n_classes, device=DEVICE)
                targets_oh.scatter_(1, targets.unsqueeze(1).long(), 1.0)
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets_oh)
                val_loss += loss.item() * images.size(0)
                val_preds.append(outputs.argmax(dim=1).cpu().numpy())
                val_targets.append(targets.numpy())
        
        val_loss /= len(val_loader.dataset)
        val_preds, val_targets = np.concatenate(val_preds), np.concatenate(val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Loss: {val_loss:.4f} F1: {val_f1:.3f} (train: {train_f1:.3f})")
        present = sorted(set(val_targets))
        print(classification_report(val_targets, val_preds, labels=present,
                                    target_names=[BRAIN_CLASSES[i] for i in present], zero_division=0))
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_brain_class_model.pth"))
            print(f"  Saved (F1: {best_f1:.4f})")
    
    torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_brain_class_model.pth"))
    print(f"\nBrain done! Best F1: {best_f1:.4f}")
    del model, train_loader, val_loader
    gc.collect(); torch.cuda.empty_cache()
    return best_f1


# ============================================================
# TRAIN EYE MODEL
# ============================================================
def train_eye_model(image_paths, labels, epochs=15, batch_size=8, lr=1e-4):
    print("\n" + "=" * 60)
    print("  EYE FUNDUS TRAINING (EfficientNet-B5)")
    print("=" * 60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_tf, val_tf = get_eye_transforms()
    
    train_ds = EyeFundusDataset(train_paths, train_labels, train_tf)
    val_ds = EyeFundusDataset(val_paths, val_labels, val_tf)
    
    n_classes = len(EYE_CLASSES)
    label_counts = Counter(train_labels)
    class_weights = {i: 1.0 / (label_counts.get(i, 1)) for i in range(n_classes)}
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    model = models.efficientnet_b5(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(nn.Dropout(0.4, inplace=True),
                                     nn.Linear(model.classifier[1].in_features, n_classes), nn.Sigmoid())
    model = model.to(DEVICE)
    
    for param in list(model.parameters())[:-15]:
        param.requires_grad = False
    
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    best_f1 = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds, all_targets = [], []
        
        for images, targets in tqdm(train_loader, desc=f"Eye {epoch+1}/{epochs}"):
            images = images.to(DEVICE)
            targets_oh = torch.zeros(images.size(0), n_classes, device=DEVICE)
            targets_oh.scatter_(1, targets.unsqueeze(1).long(), 1.0)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets_oh)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
        
        train_f1 = f1_score(np.concatenate(all_targets), np.concatenate(all_preds), average='macro', zero_division=0)
        
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(DEVICE)
                targets_oh = torch.zeros(images.size(0), n_classes, device=DEVICE)
                targets_oh.scatter_(1, targets.unsqueeze(1).long(), 1.0)
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets_oh)
                val_loss += loss.item() * images.size(0)
                val_preds.append(outputs.argmax(dim=1).cpu().numpy())
                val_targets.append(targets.numpy())
        
        val_loss /= len(val_loader.dataset)
        val_preds, val_targets = np.concatenate(val_preds), np.concatenate(val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Loss: {val_loss:.4f} F1: {val_f1:.3f} (train: {train_f1:.3f})")
        present = sorted(set(val_targets))
        print(classification_report(val_targets, val_preds, labels=present,
                                    target_names=[EYE_CLASSES[i] for i in present], zero_division=0))
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_eye_class_model.pth"))
            print(f"  Saved (F1: {best_f1:.4f})")
    
    torch.save(model.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_eye_class_model.pth"))
    print(f"\nEye done! Best F1: {best_f1:.4f}")
    del model, train_loader, val_loader
    gc.collect(); torch.cuda.empty_cache()
    return best_f1


# ============================================================
# SEGMENTATION (random init - same as existing)
# ============================================================
def save_segmentation_models():
    from monai.networks.nets import UNet, BasicUNet
    brain_seg = UNet(spatial_dims=2, in_channels=1, out_channels=1,
                     channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(DEVICE)
    torch.save(brain_seg.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_brain_seg_model.pth"))
    del brain_seg
    
    eye_seg = BasicUNet(spatial_dims=2, in_channels=3, out_channels=1,
                        features=(32, 64, 128, 256, 512, 32), act="relu", norm="instance").to(DEVICE)
    torch.save(eye_seg.state_dict(), os.path.join(KAGGLE_OUTPUT, "best_eye_seg_model.pth"))
    del eye_seg
    gc.collect(); torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    start = time.time()
    print("\n" + "=" * 60)
    print("  MedVision AI — Kaggle Training v4.0")
    print("=" * 60)
    
    roots = find_kaggle_input()
    print("\nFound datasets:")
    for k, v in roots.items():
        print(f"  {k}: {v}")
    
    results = {}
    
    # 1. Chest
    if "chest_pneumonia" in roots or "chest_tb" in roots:
        paths, lbls = load_chest_data(roots)
        if paths:
            results["chest"] = train_chest_model(paths, lbls, epochs=15, batch_size=16)
    
    gc.collect(); torch.cuda.empty_cache()
    
    # 2. Brain
    if "brain" in roots or "custom" in roots:
        paths, lbls = load_brain_data(roots)
        if paths:
            results["brain"] = train_brain_model(paths, lbls, epochs=15, batch_size=16)
    
    gc.collect(); torch.cuda.empty_cache()
    
    # 3. Eye
    if "eye" in roots:
        paths, lbls = load_eye_data(roots)
        if paths:
            results["eye"] = train_eye_model(paths, lbls, epochs=15, batch_size=8)
    
    gc.collect(); torch.cuda.empty_cache()
    
    # 4. Segmentation models
    try:
        save_segmentation_models()
    except Exception as e:
        print(f"Seg models skipped: {e}")
    
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  DONE in {elapsed/60:.1f} min")
    print(f"  Output: {KAGGLE_OUTPUT}")
    print("=" * 60)
    
    for f in sorted(os.listdir(KAGGLE_OUTPUT)):
        if f.endswith('.pth'):
            print(f"  {f} — {os.path.getsize(os.path.join(KAGGLE_OUTPUT, f))/1e6:.1f} MB")
    
    print("\nBest F1:")
    for m, f1 in results.items():
        print(f"  {m}: {f1:.4f}")
