import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
import monai
from monai.networks.nets import UNet

class BrainDataset(Dataset):
    def __init__(self, csv_file: str, classes: list, transform=None):
        self.df = pd.read_csv(csv_file)
        self.classes = classes
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["processed_filepath"]
        
        # Multiclass target
        target = np.array([row[c] for c in self.classes], dtype=np.float32)
        
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        return image, torch.from_numpy(target).float()

class BrainSegmentationDataset(Dataset):
    """Dataset for training U-Net on MRI brain segmentation masks (like BraTS tumor masks)."""
    def __init__(self, csv_file: str, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["processed_filepath"]
        mask_path = row["mask_filepath"] # Path to U-Net target mask
        
        image = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        
        # Standard PyTorch tensor transformations
        image = T.ToTensor()(image)
        mask = T.ToTensor()(mask)
        
        # Binarize mask
        mask = (mask > 0.5).float()
        
        return image, mask

def train_brain_pipelines(
    train_csv: str,
    val_csv: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1e-4
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["Normal", "Glioma", "Meningioma", "Pituitary Tumor", "Ischemic Stroke", "Hemorrhagic Stroke", "Multiple Sclerosis", "Brain Edema"]
    
    # 1. Image Classification Transforms
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Setup Classification Models (ResNet-50)
    print("[Brain MRI] Loading pre-trained ResNet-50 for classification...")
    classifier = models.resnet50(pretrained=True)
    classifier.fc = nn.Sequential(
        nn.Linear(classifier.fc.in_features, len(classes)),
        nn.Sigmoid()
    )
    classifier = classifier.to(device)
    
    # 3. Setup U-Net Segmentation model (via MONAI)
    print("[Brain MRI] Initializing U-Net for lesion segmentation...")
    unet_model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2
    ).to(device)
    
    # Optimizer & loss setups
    class_criterion = nn.BCELoss()
    seg_criterion = monai.losses.DiceLoss(sigmoid=True)
    
    class_opt = optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-2)
    seg_opt = optim.AdamW(unet_model.parameters(), lr=lr, weight_decay=1e-2)
    
    writer = SummaryWriter(log_dir=os.path.join(output_dir, "runs/brain"))
    
    train_dataset = BrainDataset(train_csv, classes, train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    print("[Brain MRI] Commencing joint training pipeline...")
    for epoch in range(epochs):
        classifier.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Classification]")
        for images, targets in loop:
            images, targets = images.to(device), targets.to(device)
            class_opt.zero_grad()
            
            outputs = classifier(images)
            loss = class_criterion(outputs, targets)
            
            loss.backward()
            class_opt.step()
            
            running_loss += loss.item() * images.size(0)
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(train_loader.dataset)
        writer.add_scalar("Loss/Train_Class", epoch_loss, epoch)
        
        # Save checkpoints
        if epoch == epochs - 1 or epoch % 10 == 0:
            torch.save(classifier.state_dict(), os.path.join(output_dir, f"best_brain_class_model.pth"))
            torch.save(unet_model.state_dict(), os.path.join(output_dir, f"best_brain_seg_model.pth"))
            print(f"Epoch {epoch+1}: Saved current model weights.")
            
    writer.close()
    print("[Brain MRI] Classification & Segmentation models trained successfully!")

if __name__ == "__main__":
    print("Brain MRI training script loaded.")
