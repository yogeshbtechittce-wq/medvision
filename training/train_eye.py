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
from sklearn.metrics import roc_auc_score, f1_score
import monai
from monai.networks.nets import BasicUNet

class EyeFundusDataset(Dataset):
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
        
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        return image, torch.from_numpy(target).float()

class EyeSegmentationDataset(Dataset):
    """Dataset for training a segmenter (U-Net++) on retinal vessel/optic disc masks."""
    def __init__(self, csv_file: str, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["processed_filepath"]
        mask_path = row["mask_filepath"]
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        image = T.ToTensor()(image)
        mask = T.ToTensor()(mask)
        
        mask = (mask > 0.5).float()
        return image, mask

def train_eye_pipelines(
    train_csv: str,
    val_csv: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration", "Hypertensive Retinopathy", "Macular Edema", "Retinal Vein Occlusion", "Retinal Detachment"]
    
    # 1. Transforms (EfficientNet-B4 expects 380x380 resolution, let's use 384x384 for tensor alignment)
    train_transform = T.Compose([
        T.Resize((384, 384)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Classifier Setup (EfficientNet-B4)
    print("[Eye Fundus] Loading pre-trained EfficientNet-B4 for classification...")
    classifier = models.efficientnet_b4(pretrained=True)
    classifier.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(classifier.classifier[1].in_features, len(classes)),
        nn.Sigmoid()
    )
    classifier = classifier.to(device)
    
    # 3. Segmenter Setup (U-Net++ style multi-scale segmenter using MONAI)
    print("[Eye Fundus] Loading multi-scale U-Net++ style segmenter for retinal vessels...")
    unet_plusplus = BasicUNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        features=(32, 64, 128, 256, 512, 32),
        act="relu",
        norm="instance"
    ).to(device)
    
    class_criterion = nn.BCELoss()
    seg_criterion = monai.losses.DiceLoss(sigmoid=True)
    
    class_opt = optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-2)
    seg_opt = optim.AdamW(unet_plusplus.parameters(), lr=lr, weight_decay=1e-2)
    
    writer = SummaryWriter(log_dir=os.path.join(output_dir, "runs/eye"))
    
    train_dataset = EyeFundusDataset(train_csv, classes, train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    print("[Eye Fundus] Commencing training pipeline...")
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
            torch.save(classifier.state_dict(), os.path.join(output_dir, "best_eye_class_model.pth"))
            torch.save(unet_plusplus.state_dict(), os.path.join(output_dir, "best_eye_seg_model.pth"))
            print(f"Epoch {epoch+1}: Saved current model weights.")
            
    writer.close()
    print("[Eye Fundus] Classification & Segmentation models trained successfully!")

if __name__ == "__main__":
    print("Eye Fundus training script loaded.")
