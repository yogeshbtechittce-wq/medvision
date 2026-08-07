import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
from PIL import Image
from transformers import AutoModelForImageClassification, AutoImageProcessor
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

class ModalityDataset(Dataset):
    def __init__(self, csv_file: str, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        # Map labels to indices
        self.label_map = {"chest x-ray": 0, "brain mri": 1, "eye fundus": 2}
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["processed_filepath"]
        label_name = row["modality"].lower()
        label = self.label_map[label_name]
        
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def train_modality_classifier(
    train_csv: str,
    val_csv: str,
    output_dir: str,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 5e-5
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # 1. Define image transforms
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Datasets & Dataloaders
    train_dataset = ModalityDataset(train_csv, train_transform)
    val_dataset = ModalityDataset(val_csv, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # 3. Model initialization (ConvNeXt Base)
    print("Loading ConvNeXt Base pre-trained model...")
    model = AutoModelForImageClassification.from_pretrained(
        "facebook/convnext-base-224",
        num_labels=3,
        ignore_mismatched_sizes=True
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 4. Logger & Setup
    writer = SummaryWriter(log_dir=os.path.join(output_dir, "runs/modality"))
    best_acc = 0.0
    
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs.logits, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs.logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            loop.set_postfix(loss=loss.item(), acc=correct/total)
            
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    outputs = model(images)
                    loss = criterion(outputs.logits, labels)
                    
                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs.logits, dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_epoch_loss = val_loss / val_total
        val_epoch_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1} summary: Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")
        
        # Log to TensorBoard
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Loss/Val", val_epoch_loss, epoch)
        writer.add_scalar("Accuracy/Train", epoch_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_epoch_acc, epoch)
        
        # Save best checkpoint
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            best_model_path = os.path.join(output_dir, "best_modality_model.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"New best validation accuracy: {best_acc:.4f}. Model saved to {best_model_path}")
            
    writer.close()
    print("Modality classifier training completed!")

if __name__ == "__main__":
    print("Modality Classifier training script loaded.")
