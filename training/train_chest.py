import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
import torchxrayvision as xrv

class ChestXrayDataset(Dataset):
    def __init__(self, csv_file: str, classes: list, transform=None):
        self.df = pd.read_csv(csv_file)
        self.classes = classes
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["processed_filepath"]
        
        # Multilabel binary target array
        target = np.array([row[c] for c in self.classes], dtype=np.float32)
        
        # Read grayscale image for torchxrayvision
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Standard normalization for torchxrayvision
        image = xrv.datasets.normalize(image, 255)
        image = image[None, ...] # Channel dimension
        
        # Center crop & Resize
        crop = xrv.datasets.XRayCenterCrop()
        resize = xrv.datasets.XRayResizer(224)
        image = resize(crop(image))
        
        if self.transform:
            # Albumentations expects HWC, so transpose and run transform if needed
            # For simplicity, since XRV expects 224x224 grayscale, we apply transforms directly to the numpy array
            pass
            
        return torch.from_numpy(image).float(), torch.from_numpy(target).float()

def compute_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray, classes: list) -> dict:
    """Computes sensitivity, specificity, precision, recall, F1, and AUC for each class."""
    metrics = {}
    
    for i, class_name in enumerate(classes):
        true_labels = y_true[:, i]
        pred_probs = y_pred_probs[:, i]
        pred_labels = (pred_probs > 0.5).astype(int)
        
        # Handle zero division cases
        try:
            auc = roc_auc_score(true_labels, pred_probs)
        except Exception:
            auc = 0.5
            
        f1 = f1_score(true_labels, pred_labels, zero_division=0)
        precision = precision_score(true_labels, pred_labels, zero_division=0)
        recall = recall_score(true_labels, pred_labels, zero_division=0)
        
        # Spec and Sens from Confusion Matrix
        try:
            tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        except Exception:
            sensitivity = recall
            specificity = 0.5
            
        metrics[class_name] = {
            "auc": auc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "sensitivity": sensitivity,
            "specificity": specificity
        }
    return metrics

def train_chest_model(
    train_csv: str,
    val_csv: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1e-4,
    patience: int = 10
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["Normal", "Pneumonia", "Tuberculosis", "Pleural Effusion", "Pneumothorax", "Cardiomegaly", "Atelectasis", "Lung Nodule"]
    
    # 1. Dataset & DataLoader
    train_dataset = ChestXrayDataset(train_csv, classes)
    val_dataset = ChestXrayDataset(val_csv, classes)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # 2. Model initialization (DenseNet121 with CheXpert weights)
    print("[Chest X-ray] Loading pre-trained DenseNet121 from torchxrayvision...")
    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device)
    
    # Adjust classification head to output our specific classes
    # densenet121-res224-all has 18 classes, we add a linear mapping if targets differ
    # We will wrap it or directly update the classifier layer
    model.op = nn.Sequential(
        nn.Linear(model.op.in_features, len(classes)),
        nn.Sigmoid()
    ).to(device)
    
    criterion = nn.BCELoss() # Binary Cross Entropy for multi-label classification
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 3. Loggers
    writer = SummaryWriter(log_dir=os.path.join(output_dir, "runs/chest"))
    best_loss = float("inf")
    patience_counter = 0
    
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, targets in loop:
            images, targets = images.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(train_loader.dataset)
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_targets = []
        val_outputs = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                    
                val_loss += loss.item() * images.size(0)
                val_targets.append(targets.cpu().numpy())
                val_outputs.append(outputs.cpu().numpy())
                
        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_targets = np.vstack(val_targets)
        val_outputs = np.vstack(val_outputs)
        
        # Metrics calculation
        epoch_metrics = compute_metrics(val_targets, val_outputs, classes)
        
        print(f"\nEpoch {epoch+1} Summary: Train Loss: {epoch_loss:.4f} | Val Loss: {val_epoch_loss:.4f}")
        for c in classes:
            c_m = epoch_metrics[c]
            print(f"  {c:<18}: AUC={c_m['auc']:.3f} | F1={c_m['f1']:.3f} | Sensitivity={c_m['sensitivity']:.3f} | Specificity={c_m['specificity']:.3f}")
            
            # Log to TensorBoard
            writer.add_scalar(f"AUC/{c}", c_m['auc'], epoch)
            writer.add_scalar(f"F1/{c}", c_m['f1'], epoch)
            
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Loss/Val", val_epoch_loss, epoch)
        
        # Early Stopping & Checkpoint Save
        if val_epoch_loss < best_loss:
            best_loss = val_epoch_loss
            patience_counter = 0
            best_model_path = os.path.join(output_dir, "best_chest_model.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"New best validation loss: {best_loss:.4f}. Model checkpoint saved.")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
    writer.close()
    print("Chest X-ray classifier training completed!")

if __name__ == "__main__":
    print("Chest X-ray training script loaded.")
