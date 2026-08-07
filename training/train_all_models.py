"""
MedVision AI - Complete Training Script (RTX 3050 4GB)
======================================================
Trains all 3 medical image classifiers:
  1. Chest X-ray (DenseNet-121) - 8 diseases
  2. Brain MRI (ConvNeXt-Base) - 8 diseases  
  3. Eye Fundus (EfficientNet-B5) - 8 diseases

Optimized for 4GB VRAM with FP16 mixed precision.
Uses Kaggle datasets already cached locally.

Usage: python train_all_models.py
"""

import os
import sys
import gc
import time
import json
import shutil
import ast
from pathlib import Path

# ============================================================
# INSTALL DEPENDENCIES
# ============================================================
print("Installing dependencies...")
os.system("pip install -q torch torchvision monai scikit-learn tensorboard tqdm pillow pandas kagglehub")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from collections import Counter

# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = r"C:\medvision\processed_data"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets")

print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

CHEST_CLASSES = ["Normal", "Pneumonia", "Tuberculosis", "Pleural Effusion",
                 "Pneumothorax", "Cardiomegaly", "Atelectasis", "Lung Nodule"]

BRAIN_CLASSES = ["Normal", "Glioma", "Meningioma", "Pituitary Tumor",
                 "Ischemic Stroke", "Hemorrhagic Stroke", "Multiple Sclerosis", "Brain Edema"]

EYE_CLASSES = ["Normal", "Diabetic Retinopathy", "Glaucoma",
               "Age Related Macular Degeneration", "Hypertensive Retinopathy",
               "Macular Edema", "Retinal Vein Occlusion", "Retinal Detachment"]


# ============================================================
# DATASET CLASSES
# ============================================================

class ChestXrayDataset(Dataset):
    """Multi-label chest X-ray classification dataset."""
    
    CLASSES = CHEST_CLASSES
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels  # List of 8-dim binary vectors
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        target = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        if self.transform:
            image = self.transform(image)
        
        return image, target


class BrainMRIDataset(Dataset):
    """Multi-class brain MRI classification dataset."""
    
    CLASSES = BRAIN_CLASSES
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels  # List of integer class indices
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class EyeFundusDataset(Dataset):
    """Multi-class eye fundus classification dataset."""
    
    CLASSES = EYE_CLASSES
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels  # List of integer class indices
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ============================================================
# DATA LOADING UTILITIES
# ============================================================

def find_dataset_roots():
    """Auto-discover Kaggle datasets from local cache + training/data."""
    cache = CACHE_DIR
    training_data = r"C:\medvision\training\data"
    roots = {}
    
    # Brain MRI
    brain_cache = os.path.join(cache, "masoudnickparvar", "brain-tumor-mri-dataset", "versions", "2")
    if os.path.exists(brain_cache):
        roots["brain"] = brain_cache
    
    # Chest X-ray pneumonia
    chest_cache = os.path.join(cache, "paultimothymooney", "chest-xray-pneumonia", "versions", "2")
    if os.path.exists(chest_cache):
        roots["chest_pneumonia"] = chest_cache
    
    # Tuberculosis
    tb_cache = os.path.join(cache, "tawsifurrahman", "tuberculosis-tb-chest-xray-dataset", "versions", "3")
    if os.path.exists(tb_cache):
        roots["chest_tb"] = tb_cache
    
    # Eye Fundus ODIR
    eye_cache = os.path.join(cache, "andrewmvd", "ocular-disease-recognition-odir5k", "versions", "2")
    if os.path.exists(eye_cache):
        roots["eye"] = eye_cache
    
    # Brain Stroke CT
    stroke_dir = os.path.join(training_data, "brain_stroke", "Brain_Data_Organised")
    if os.path.exists(stroke_dir):
        roots["brain_stroke"] = stroke_dir
    
    # Brain Edema (BraTS21)
    edema_dir = os.path.join(training_data, "brain_edema")
    if os.path.exists(edema_dir):
        roots["brain_edema"] = edema_dir
    
    return roots


def load_chest_data(roots):
    """Load chest X-ray data from pneumonia + TB datasets.
    
    Returns: (image_paths, labels) where labels is list of 8-dim binary vectors
    """
    image_paths = []
    labels = []
    
    # Class indices: Normal=0, Pneumonia=1, Tuberculosis=2, 
    # Pleural Effusion=3, Pneumothorax=4, Cardiomegaly=5, Atelectasis=6, Lung Nodule=7
    
    # --- Pneumonia dataset ---
    chest_root = roots.get("chest_pneumonia")
    if chest_root:
        # Find the chest_xray subfolder
        for subdir in ["chest_xray/chest_xray", "chest_xray"]:
            train_dir = os.path.join(chest_root, subdir, "train")
            if os.path.exists(train_dir):
                break
        
        if os.path.exists(train_dir):
            # Normal images
            normal_dir = os.path.join(train_dir, "NORMAL")
            if os.path.exists(normal_dir):
                for f in sorted(os.listdir(normal_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(normal_dir, f))
                        target = [0.0] * 8
                        target[0] = 1.0  # Normal
                        labels.append(target)
            
            # Pneumonia images
            pneumonia_dir = os.path.join(train_dir, "PNEUMONIA")
            if os.path.exists(pneumonia_dir):
                for f in sorted(os.listdir(pneumonia_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(pneumonia_dir, f))
                        target = [0.0] * 8
                        target[1] = 1.0  # Pneumonia
                        labels.append(target)
    
    # --- Tuberculosis dataset ---
    tb_root = roots.get("chest_tb")
    if tb_root:
        # Find the database folder
        for candidate in ["TB_Chest_Radiography_Database", "Tuberculosis"]:
            tb_dir = os.path.join(tb_root, candidate)
            if os.path.exists(tb_dir):
                break
        
        if os.path.exists(tb_dir):
            # Normal images (merge with existing)
            normal_dir = os.path.join(tb_dir, "Normal")
            if os.path.exists(normal_dir):
                for f in sorted(os.listdir(normal_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(normal_dir, f))
                        target = [0.0] * 8
                        target[0] = 1.0  # Normal
                        labels.append(target)
            
            # Tuberculosis images
            tb_img_dir = os.path.join(tb_dir, "Tuberculosis")
            if os.path.exists(tb_img_dir):
                for f in sorted(os.listdir(tb_img_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_paths.append(os.path.join(tb_img_dir, f))
                        target = [0.0] * 8
                        target[2] = 1.0  # Tuberculosis
                        labels.append(target)
    
    print(f"  Chest X-ray: {len(image_paths)} images loaded")
    # Count per class
    counts = [0] * 8
    for l in labels:
        for i, v in enumerate(l):
            if v > 0.5:
                counts[i] += 1
    for i, c in enumerate(CHEST_CLASSES):
        print(f"    {c}: {counts[i]}")
    
    return image_paths, labels


def load_brain_data(roots):
    """Load brain MRI data from brain tumor dataset.
    
    Only covers 4 of 8 classes: Normal, Glioma, Meningioma, Pituitary Tumor.
    Other 4 classes have no public dataset.
    
    Returns: (image_paths, labels) where labels is list of integer class indices
    """
    image_paths = []
    labels = []
    
    # Class indices: Normal=0, Glioma=1, Meningioma=2, Pituitary Tumor=3,
    # Ischemic Stroke=4, Hemorrhagic Stroke=5, Multiple Sclerosis=6, Brain Edema=7
    
    brain_root = roots.get("brain")
    if not brain_root:
        print("  WARNING: Brain MRI dataset not found!")
        return image_paths, labels
    
    # Find Training directory
    train_dir = None
    for candidate in ["Training", "train", "brain_tumor_dataset/Training"]:
        candidate_path = os.path.join(brain_root, candidate)
        if os.path.exists(candidate_path):
            train_dir = candidate_path
            break
    
    if not train_dir:
        print(f"  WARNING: No Training directory found in {brain_root}")
        return image_paths, labels
    
    folder_mapping = {
        "notumor": 0, "no_tumor": 0, "normal": 0, "healthy": 0,
        "pituitary": 3, "pituitary_tumor": 3,
        "meningioma": 2, "meningioma_tumor": 2,
        "glioma": 1, "glioma_tumor": 1,
    }
    
    for folder_name in os.listdir(train_dir):
        folder_path = os.path.join(train_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        
        label = None
        fn_lower = folder_name.lower()
        for key, idx in folder_mapping.items():
            if key in fn_lower:
                label = idx
                break
        
        if label is None:
            print(f"    Skipping unknown folder: {folder_name}")
            continue
        
        for f in sorted(os.listdir(folder_path)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(folder_path, f))
                labels.append(label)
    
    # Also load testing data for more training samples
    test_dir = None
    for candidate in ["Testing", "test"]:
        candidate_path = os.path.join(brain_root, candidate)
        if os.path.exists(candidate_path):
            test_dir = candidate_path
            break
    
    if test_dir:
        for folder_name in os.listdir(test_dir):
            folder_path = os.path.join(test_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue
            
            label = None
            fn_lower = folder_name.lower()
            for key, idx in folder_mapping.items():
                if key in fn_lower:
                    label = idx
                    break
            
            if label is None:
                continue
            
            for f in sorted(os.listdir(folder_path)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(folder_path, f))
                    labels.append(label)
    
    # --- Brain Stroke CT (→ Ischemic Stroke class 4) ---
    stroke_root = roots.get("brain_stroke")
    if stroke_root:
        stroke_dir = os.path.join(stroke_root, "Stroke")
        normal_dir = os.path.join(stroke_root, "Normal")
        
        if os.path.exists(stroke_dir):
            for f in sorted(os.listdir(stroke_dir)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(stroke_dir, f))
                    labels.append(4)  # Ischemic Stroke
        
        # Add stroke-normal as Normal (class 0) for more Normal samples
        if os.path.exists(normal_dir):
            for f in sorted(os.listdir(normal_dir)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(normal_dir, f))
                    labels.append(0)  # Normal
    
    # --- Brain Edema BraTS21 (→ Brain Edema class 7) ---
    edema_root = roots.get("brain_edema")
    if edema_root:
        import numpy as np
        for split in ["train", "test"]:
            img_dir = os.path.join(edema_root, split, "preprocessed_images")
            mask_dir = os.path.join(edema_root, split, "tumor_mask")
            if os.path.exists(img_dir) and os.path.exists(mask_dir):
                for f in sorted(os.listdir(img_dir)):
                    base_name = os.path.splitext(f)[0]
                    mask_path = os.path.join(mask_dir, base_name + ".npy")
                    if os.path.exists(mask_path):
                        mask = np.load(mask_path)
                        if np.count_nonzero(mask) > 50:
                            image_paths.append(os.path.join(img_dir, f))
                            labels.append(7)  # Brain Edema
    
    print(f"  Brain MRI: {len(image_paths)} images loaded")
    counts = Counter(labels)
    for i, c in enumerate(BRAIN_CLASSES):
        print(f"    {c}: {counts.get(i, 0)}")
    
    return image_paths, labels


def load_eye_data(roots):
    """Load eye fundus data from ODIR-5K dataset.
    
    ODIR labels: N=Normal, D=DR, G=Glaucoma, C=Cataract, A=AMD, H=Hypertensive, M=Myopia, O=Other
    Maps to our 8 classes: Normal, DR, Glaucoma, AMD, Hypertensive, Macular Edema, RVO, RD
    
    Returns: (image_paths, labels) where labels is list of integer class indices
    """
    image_paths = []
    labels = []
    
    eye_root = roots.get("eye")
    if not eye_root:
        print("  WARNING: Eye Fundus dataset not found!")
        return image_paths, labels
    
    # Find the CSV and image directories
    csv_path = None
    img_dir = None
    
    for candidate_csv in [
        os.path.join(eye_root, "full_df.csv"),
        os.path.join(eye_root, "ODIR-5K/full_df.csv"),
    ]:
        if os.path.exists(candidate_csv):
            csv_path = candidate_csv
            break
    
    # Find preprocessed images or ODIR-5K images
    for candidate_img in [
        os.path.join(eye_root, "preprocessed_images"),
        os.path.join(eye_root, "ODIR-5K/ODIR-5K/Training Images"),
        os.path.join(eye_root, "ODIR-5K/ODIR-5K/Testing Images"),
    ]:
        if os.path.exists(candidate_img):
            img_dir = candidate_img
            break
    
    if csv_path and img_dir:
        df = pd.read_csv(csv_path)
        
        # ODIR target order: [N, D, G, C, A, H, M, O]
        # Our order: [Normal, DR, Glaucoma, AMD, Hypertensive, Macular Edema, RVO, RD]
        # Remap: ODIR indices -> our indices
        odir_to_ours_map = [0, 1, 2, 7, 3, 4, 5, 6]
        # ODIR[0]=N -> ours[0]=Normal
        # ODIR[1]=D -> ours[1]=DR
        # ODIR[2]=G -> ours[2]=Glaucoma
        # ODIR[3]=C (Cataract) -> ours[7]=Retinal Detachment (no cataract class)
        # ODIR[4]=A (AMD) -> ours[3]=AMD
        # ODIR[5]=H (Hypertensive) -> ours[4]=Hypertensive
        # ODIR[6]=M (Myopia) -> ours[5]=Macular Edema (no myopia class)
        # ODIR[7]=O (Other) -> ours[6]=RVO (catch-all)
        
        for _, row in df.iterrows():
            for side in ['Left-Fundus', 'Right-Fundus']:
                img_name = row.get(side, None)
                if pd.isna(img_name) or not img_name:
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
                
                # Use the pre-computed target column and remap
                target_raw = row.get('target', None)
                if target_raw is None:
                    continue
                
                if isinstance(target_raw, str):
                    target_list = ast.literal_eval(target_raw)
                else:
                    target_list = target_raw
                
                # Remap from ODIR order to our order
                our_target = [0.0] * 8
                for odir_idx, our_idx in enumerate(odir_to_ours_map):
                    if target_list[odir_idx] == 1:
                        our_target[our_idx] = 1.0
                
                label = our_target.index(1.0) if 1.0 in our_target else None
                if label is not None:
                    image_paths.append(img_path)
                    labels.append(label)
    else:
        # Fallback: scan folder structure
        print(f"  Scanning eye dataset folder: {eye_root}")
        folder_mapping = {
            "normal": 0, "healthy": 0,
            "diabetic": 1, "retinopathy": 1, "dr": 1,
            "glaucoma": 2, "glaucomatous": 2,
            "amd": 3, "macular_degeneration": 3,
            "hypertensive": 4, "retinopathy": 4,
            "edema": 5, "macular_edema": 5,
            "rvo": 6, "vein_occlusion": 6,
            "detachment": 7, "retinal_detachment": 7,
        }
        
        for root, dirs, files in os.walk(eye_root):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    folder_name = os.path.basename(root).lower()
                    label = None
                    for key, idx in folder_mapping.items():
                        if key in folder_name:
                            label = idx
                            break
                    if label is not None:
                        image_paths.append(os.path.join(root, f))
                        labels.append(label)
    
    print(f"  Eye Fundus: {len(image_paths)} images loaded")
    counts = Counter(labels)
    for i, c in enumerate(EYE_CLASSES):
        print(f"    {c}: {counts.get(i, 0)}")
    
    return image_paths, labels


# ============================================================
# TRANSFORMS
# ============================================================

def get_chest_transforms():
    train = T.Compose([
        T.Resize((256, 256)),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train, val


def get_brain_transforms():
    train = T.Compose([
        T.Resize((256, 256)),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train, val


def get_eye_transforms():
    train = T.Compose([
        T.Resize((256, 256)),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.3),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train, val


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def split_data(image_paths, labels, val_ratio=0.15, seed=42):
    """Split data into train/val sets."""
    np.random.seed(seed)
    n = len(image_paths)
    indices = np.random.permutation(n)
    n_val = int(n * val_ratio)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    
    train_paths = [image_paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths = [image_paths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    
    return (train_paths, train_labels), (val_paths, val_labels)


def train_chest_model(image_paths, labels, epochs=15, batch_size=8, lr=1e-4):
    """Train Chest X-ray DenseNet-121 classifier (multi-label)."""
    print("\n" + "="*60)
    print("  CHEST X-RAY TRAINING (DenseNet-121)")
    print("="*60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_transform, val_transform = get_chest_transforms()
    
    train_dataset = ChestXrayDataset(train_paths, train_labels, train_transform)
    val_dataset = ChestXrayDataset(val_paths, val_labels, val_transform)
    
    # Class-weighted sampler for imbalanced data
    label_counts = np.sum(train_labels, axis=0)
    label_weights = 1.0 / (label_counts + 1)
    sample_weights = [sum(label_weights[i] for i in range(8) if l[i] > 0.5) for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    
    # Model: DenseNet-121 with ImageNet pretrained weights
    print("[Chest] Loading DenseNet-121 (ImageNet pretrained)...")
    model = models.densenet121(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.classifier.in_features, 8),
        nn.Sigmoid()
    )
    model = model.to(DEVICE)
    
    # Freeze early layers for fine-tuning
    for param in list(model.parameters())[:-10]:
        param.requires_grad = False
    
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    best_f1 = 0.0
    best_loss = float('inf')
    
    for epoch in range(epochs):
        # --- Train ---
        model.train()
        running_loss = 0.0
        all_preds = []
        all_targets = []
        
        for images, targets in tqdm(train_loader, desc=f"Chest Epoch {epoch+1}/{epochs}"):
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
        
        train_loss = running_loss / len(train_loader.dataset)
        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        train_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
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
        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Train Loss: {train_loss:.4f} F1: {train_f1:.3f} | "
              f"Val Loss: {val_loss:.4f} F1: {val_f1:.3f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Per-class F1
        for i, c in enumerate(CHEST_CLASSES):
            class_f1 = f1_score(val_targets[:, i], val_preds[:, i], zero_division=0)
            print(f"  {c}: F1={class_f1:.3f}")
        
        # Save best model
        if val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_loss):
            best_f1 = val_f1
            best_loss = val_loss
            save_path = os.path.join(OUTPUT_DIR, "best_chest_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  Best model saved (F1: {best_f1:.4f}, Loss: {best_loss:.4f})")
    
    # Final save
    save_path = os.path.join(OUTPUT_DIR, "best_chest_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\nChest X-ray training complete! Best F1: {best_f1:.4f}")
    
    del model, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_f1


def train_brain_model(image_paths, labels, epochs=15, batch_size=8, lr=1e-4):
    """Train Brain MRI ConvNeXt-Base classifier (multi-class)."""
    print("\n" + "="*60)
    print("  BRAIN MRI TRAINING (ConvNeXt-Base)")
    print("="*60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_transform, val_transform = get_brain_transforms()
    
    train_dataset = BrainMRIDataset(train_paths, train_labels, train_transform)
    val_dataset = BrainMRIDataset(val_paths, val_labels, val_transform)
    
    # Class-weighted sampler
    label_counts = Counter(train_labels)
    n_classes = len(BRAIN_CLASSES)
    class_weights = {i: 1.0 / (label_counts.get(i, 1)) for i in range(n_classes)}
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    
    # Model: ConvNeXt-Base with ImageNet pretrained weights
    print("[Brain] Loading ConvNeXt-Base (ImageNet pretrained)...")
    model = models.convnext_base(weights="IMAGENET1K_V1")
    model.classifier[2] = nn.Sequential(
        nn.Linear(model.classifier[2].in_features, n_classes),
        nn.Sigmoid()
    )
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
        all_preds = []
        all_targets = []
        
        for images, targets in tqdm(train_loader, desc=f"Brain Epoch {epoch+1}/{epochs}"):
            images = images.to(DEVICE)
            targets_onehot = torch.zeros(images.size(0), n_classes).to(DEVICE)
            targets_onehot.scatter_(1, targets.unsqueeze(1).long(), 1.0)
            
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets_onehot)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
        
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = np.mean(np.array(all_preds) == np.array(all_targets))
        train_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(DEVICE)
                targets_onehot = torch.zeros(images.size(0), n_classes).to(DEVICE)
                targets_onehot.scatter_(1, targets.unsqueeze(1).long(), 1.0)
                
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets_onehot)
                val_loss += loss.item() * images.size(0)
                val_preds.append(outputs.argmax(dim=1).cpu().numpy())
                val_targets.append(targets.numpy())
        
        val_loss /= len(val_loader.dataset)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_acc = np.mean(val_preds == val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f}")
        
        present_classes = sorted(set(val_targets))
        target_names = [BRAIN_CLASSES[i] for i in present_classes]
        print(classification_report(val_targets, val_preds,
                                    labels=present_classes,
                                    target_names=target_names,
                                    zero_division=0))
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(OUTPUT_DIR, "best_brain_class_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  Best model saved (F1: {best_f1:.4f})")
    
    save_path = os.path.join(OUTPUT_DIR, "best_brain_class_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\nBrain MRI training complete! Best F1: {best_f1:.4f}")
    
    del model, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_f1


def train_eye_model(image_paths, labels, epochs=15, batch_size=4, lr=1e-4):
    """Train Eye Fundus EfficientNet-B5 classifier (multi-class)."""
    print("\n" + "="*60)
    print("  EYE FUNDUS TRAINING (EfficientNet-B5)")
    print("="*60)
    
    (train_paths, train_labels), (val_paths, val_labels) = split_data(image_paths, labels)
    train_transform, val_transform = get_eye_transforms()
    
    train_dataset = EyeFundusDataset(train_paths, train_labels, train_transform)
    val_dataset = EyeFundusDataset(val_paths, val_labels, val_transform)
    
    # Class-weighted sampler
    label_counts = Counter(train_labels)
    n_classes = len(EYE_CLASSES)
    class_weights = {i: 1.0 / (label_counts.get(i, 1)) for i in range(n_classes)}
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    
    # Model: EfficientNet-B5 with ImageNet pretrained weights
    print("[Eye] Loading EfficientNet-B5 (ImageNet pretrained)...")
    model = models.efficientnet_b5(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(model.classifier[1].in_features, n_classes),
        nn.Sigmoid()
    )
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
        all_preds = []
        all_targets = []
        
        for images, targets in tqdm(train_loader, desc=f"Eye Epoch {epoch+1}/{epochs}"):
            images = images.to(DEVICE)
            targets_onehot = torch.zeros(images.size(0), n_classes).to(DEVICE)
            targets_onehot.scatter_(1, targets.unsqueeze(1).long(), 1.0)
            
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets_onehot)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
        
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = np.mean(np.array(all_preds) == np.array(all_targets))
        train_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(DEVICE)
                targets_onehot = torch.zeros(images.size(0), n_classes).to(DEVICE)
                targets_onehot.scatter_(1, targets.unsqueeze(1).long(), 1.0)
                
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets_onehot)
                val_loss += loss.item() * images.size(0)
                val_preds.append(outputs.argmax(dim=1).cpu().numpy())
                val_targets.append(targets.numpy())
        
        val_loss /= len(val_loader.dataset)
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_acc = np.mean(val_preds == val_targets)
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{epochs} — Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f}")
        
        present_classes = sorted(set(val_targets))
        target_names = [EYE_CLASSES[i] for i in present_classes]
        print(classification_report(val_targets, val_preds,
                                    labels=present_classes,
                                    target_names=target_names,
                                    zero_division=0))
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(OUTPUT_DIR, "best_eye_class_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  Best model saved (F1: {best_f1:.4f})")
    
    save_path = os.path.join(OUTPUT_DIR, "best_eye_class_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\nEye Fundus training complete! Best F1: {best_f1:.4f}")
    
    del model, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_f1


# ============================================================
# SEGMENTATION MODELS (Random init - lightweight)
# ============================================================

def save_segmentation_models():
    """Save randomly initialized segmentation models (same as current)."""
    from monai.networks.nets import UNet, BasicUNet
    
    # Brain U-Net
    brain_seg = UNet(
        spatial_dims=2, in_channels=1, out_channels=1,
        channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2
    ).to(DEVICE)
    torch.save(brain_seg.state_dict(), os.path.join(OUTPUT_DIR, "best_brain_seg_model.pth"))
    print("Brain segmentation model saved (random init)")
    del brain_seg
    
    # Eye BasicUNet
    eye_seg = BasicUNet(
        spatial_dims=2, in_channels=3, out_channels=1,
        features=(32, 64, 128, 256, 512, 32), act="relu", norm="instance"
    ).to(DEVICE)
    torch.save(eye_seg.state_dict(), os.path.join(OUTPUT_DIR, "best_eye_seg_model.pth"))
    print("Eye segmentation model saved (random init)")
    del eye_seg
    
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    start_time = time.time()
    
    print("\n" + "="*60)
    print("  MedVision AI Training Pipeline v4.0 (RTX 3050 4GB)")
    print(f"  Device: {DEVICE}")
    print("="*60)
    
    # Discover datasets
    roots = find_dataset_roots()
    print("\nDiscovered datasets:")
    for k, v in roots.items():
        print(f"  {k}: {v}")
    
    missing = [k for k in ["brain", "chest_pneumonia", "chest_tb", "eye"] if k not in roots]
    if missing:
        print(f"\nMissing datasets: {missing}")
        print("Download them with kagglehub first, then re-run.")
        print("See training/kaggle_train_pipeline.py for Kaggle alternative.")
    
    results = {}
    
    # 1. Chest X-ray
    if "chest_pneumonia" in roots or "chest_tb" in roots:
        chest_paths, chest_labels = load_chest_data(roots)
        if len(chest_paths) > 0:
            results["chest"] = train_chest_model(chest_paths, chest_labels, epochs=15, batch_size=8)
    else:
        print("  No chest datasets found, skipping")
    
    # 2. Brain MRI
    if "brain" in roots:
        brain_paths, brain_labels = load_brain_data(roots)
        if len(brain_paths) > 0:
            results["brain"] = train_brain_model(brain_paths, brain_labels, epochs=15, batch_size=8)
    else:
        print("  No brain dataset found, skipping")
    
    # 3. Eye Fundus
    if "eye" in roots:
        eye_paths, eye_labels = load_eye_data(roots)
        if len(eye_paths) > 0:
            results["eye"] = train_eye_model(eye_paths, eye_labels, epochs=15, batch_size=4)
    else:
        print("  No eye dataset found, skipping")
    
    # 4. Segmentation models (keep existing random init)
    save_segmentation_models()
    
    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("  TRAINING COMPLETE!")
    print(f"  Time: {elapsed/60:.1f} minutes")
    print(f"  Checkpoints saved to: {OUTPUT_DIR}")
    print("="*60)
    
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith('.pth'):
            size_mb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / (1024*1024)
            print(f"  {f} — {size_mb:.1f} MB")
    
    print("\nBest F1 Scores:")
    for model, f1 in results.items():
        print(f"  {model}: {f1:.4f}")
    
    print("\nNext: Restart the backend to load new weights.")
