# ============================================================
# MedVision AI - Kaggle Full Training
# ============================================================
# SETUP: Create a Kaggle notebook with GPU enabled
# Add these as Input datasets:
#   1. masoudnickparvar/brain-tumor-mri-dataset
#   2. alifatahi/multi-class-neurological-disorder-mcnd-dataset
#   3. afridirahman/brain-stroke-ct-image-dataset
#   4. paultimothymooney/chest-xray-pneumonia
#   5. tawsifurrahman/tuberculosis-tb-chest-xray-dataset
#   6. andrewmvd/ocular-disease-recognition-odir5k
#   7. tanlikesmath/diabetic-retinopathy-resized
#   8. mitangshu11/brain-stroke-mri-images
#   9. andrewmvd/retinal-disease-classification
# Paste this entire script into one cell and RUN ALL
# ============================================================

!pip install -q monai

import os, sys, gc, time, ast, json, shutil, numpy as np
from pathlib import Path
from collections import Counter
import torch, torch.nn as nn, torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB")
OUTPUT = "/kaggle/working"

CHEST_CLASSES = ["Normal","Pneumonia","Tuberculosis","Pleural Effusion",
                 "Pneumothorax","Cardiomegaly","Atelectasis","Lung Nodule"]
BRAIN_CLASSES = ["Normal","Glioma","Meningioma","Pituitary Tumor",
                 "Ischemic Stroke","Hemorrhagic Stroke","Multiple Sclerosis","Brain Edema"]
EYE_CLASSES = ["Normal","Diabetic Retinopathy","Glaucoma",
               "Age Related Macular Degeneration","Hypertensive Retinopathy",
               "Macular Edema","Retinal Vein Occlusion","Retinal Detachment"]

MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]

# ============================================================
# DATASETS
# ============================================================
class ImgDataset(Dataset):
    def __init__(self, paths, labels, tf=None, multi_label=False):
        self.paths, self.labels, self.tf, self.multi = paths, labels, tf, multi_label
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        lbl = self.labels[idx]
        if self.tf: img = self.tf(img)
        if self.multi: return img, torch.tensor(lbl, dtype=torch.float32)
        return img, lbl

# ============================================================
# FIND ALL DATASETS IN /kaggle/input/
# ============================================================
def find_datasets():
    roots = {}
    for d in os.listdir("/kaggle/input"):
        p = os.path.join("/kaggle/input", d)
        if not os.path.isdir(p): continue
        dl = d.lower().replace("-", "_").replace(" ", "_")
        if "brain_tumor" in dl and "brain_tumor_large" not in dl: roots["brain_tumor"] = p
        elif "neuro" in dl or "mcnd" in dl: roots["neuro"] = p
        elif "stroke_ct" in dl or "brain_stroke_ct" in dl: roots["stroke_ct"] = p
        elif "chest_xray" in dl or "pneumonia" in dl: roots["chest_pneumonia"] = p
        elif "tuberculosis" in dl or "tb_chest" in dl: roots["chest_tb"] = p
        elif "ocular" in dl or "odir" in dl: roots["eye_odir"] = p
        elif "diabetic_retinopathy" in dl and "retinal" not in dl: roots["eye_dr"] = p
        elif "brain_tumor_classification" in dl or "brain_tumor_large" in dl: roots["brain_tumor2"] = p
        elif "stroke_mri" in dl: roots["stroke_mri"] = p
        elif "retinal_disease" in dl: roots["eye_retinal"] = p
    return roots

# ============================================================
# LOAD CHEST DATA
# ============================================================
def load_chest(roots):
    paths, labels = [], []

    # Pneumonia dataset
    cr = roots.get("chest_pneumonia")
    if cr:
        for sub in ["chest_xray/chest_xray", "chest_xray", ""]:
            td = os.path.join(cr, sub, "train") if sub else os.path.join(cr, "train")
            if os.path.exists(td): break
        for cls, idx in [("NORMAL", 0), ("PNEUMONIA", 1)]:
            d = os.path.join(td, cls)
            if os.path.exists(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(('.png','.jpg','.jpeg')):
                        paths.append(os.path.join(d, f))
                        t = [0.0]*8; t[idx] = 1.0; labels.append(t)

    # TB dataset
    tr = roots.get("chest_tb")
    if tr:
        for c in ["TB_Chest_Radiography_Database", "Tuberculosis"]:
            tb = os.path.join(tr, c)
            if os.path.exists(tb): break
        for cls, idx in [("Normal", 0), ("Tuberculosis", 2)]:
            d = os.path.join(tb, cls)
            if os.path.exists(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith(('.png','.jpg','.jpeg')):
                        paths.append(os.path.join(d, f))
                        t = [0.0]*8; t[idx] = 1.0; labels.append(t)

    print(f"Chest: {len(paths)} images")
    counts = [sum(1 for l in labels if l[i] > 0.5) for i in range(8)]
    for i, c in enumerate(CHEST_CLASSES): print(f"  {c}: {counts[i]}")
    return paths, labels

# ============================================================
# LOAD BRAIN DATA
# ============================================================
def load_brain(roots):
    paths, labels = [], []
    n_cls = len(BRAIN_CLASSES)

    # 1. Brain tumor MRI
    bt = roots.get("brain_tumor")
    if bt:
        mapping = {"notumor":0,"glioma":1,"meningioma":2,"pituitary":3}
        for split in ["Training","Testing"]:
            td = os.path.join(bt, split)
            if not os.path.exists(td): continue
            for fn in os.listdir(td):
                fp = os.path.join(td, fn)
                if not os.path.isdir(fp): continue
                fl = fn.lower()
                lbl = None
                for k,v in mapping.items():
                    if k in fl: lbl = v; break
                if lbl is None: continue
                for f in sorted(os.listdir(fp)):
                    if f.lower().endswith(('.png','.jpg','.jpeg')):
                        paths.append(os.path.join(fp, f)); labels.append(lbl)

    # 2. Neuro multiclass (MS, extra tumors)
    nm = roots.get("neuro")
    if nm:
        nm_map = {"BT_glioma":1,"BT_meningioma":2,"BT_pituitary":3,"MS":6,"Normal":0}
        for split in ["train","test"]:
            td = os.path.join(nm, split)
            if not os.path.exists(td): continue
            for fn, lbl in nm_map.items():
                fp = os.path.join(td, fn)
                if not os.path.exists(fp): continue
                for f in sorted(os.listdir(fp)):
                    if f.lower().endswith(('.png','.jpg','.jpeg')):
                        paths.append(os.path.join(fp, f)); labels.append(lbl)

    # 3. Stroke CT
    sc = roots.get("stroke_ct")
    if sc:
        sd = os.path.join(sc, "Brain_Data_Organised") if os.path.exists(os.path.join(sc, "Brain_Data_Organised")) else sc
        for cls, lbl in [("Stroke",4),("Normal",0)]:
            fp = os.path.join(sd, cls)
            if not os.path.exists(fp): continue
            for f in sorted(os.listdir(fp)):
                if f.lower().endswith(('.png','.jpg','.jpeg')):
                    paths.append(os.path.join(fp, f)); labels.append(lbl)

    # 4. Brain tumor large
    bt2 = roots.get("brain_tumor2")
    if bt2:
        bt2_map = {"glioma":1,"meningioma":2,"pituitary":3,"notumor":0}
        for r, ds, fs in os.walk(bt2):
            for d in ds:
                dl = d.lower()
                lbl = None
                for k,v in bt2_map.items():
                    if k in dl: lbl = v; break
                if lbl is not None:
                    for f in os.listdir(os.path.join(r, d)):
                        if f.lower().endswith(('.png','.jpg','.jpeg')):
                            paths.append(os.path.join(r, d, f)); labels.append(lbl)

    print(f"Brain: {len(paths)} images")
    counts = Counter(labels)
    for i, c in enumerate(BRAIN_CLASSES): print(f"  {c}: {counts.get(i,0)}")
    return paths, labels

# ============================================================
# LOAD EYE DATA
# ============================================================
def load_eye(roots):
    paths, labels = [], []
    cls_names = ["Normal","Diabetic_Retinopathy","Glaucoma","AMD",
                 "Hypertensive","Macular_Edema","RVO","Retinal_Detachment"]

    # ODIR
    od = roots.get("eye_odir")
    if od:
        csv_p = None
        for c in ["full_df.csv","ODIR-5K/full_df.csv","ODIR-5K/ODIR-5K/full_df.csv"]:
            p = os.path.join(od, c)
            if os.path.exists(p): csv_p = p; break
        img_d = None
        for c in ["preprocessed_images","ODIR-5K/ODIR-5K/Training Images","ODIR-5K/ODIR-5K/Testing Images"]:
            p = os.path.join(od, c)
            if os.path.exists(p): img_d = p; break
        if csv_p and img_d:
            df = pd.read_csv(csv_p)
            odir_map = [0,1,2,7,3,4,5,6]
            for _, row in df.iterrows():
                for side in ['Left-Fundus','Right-Fundus']:
                    name = row.get(side)
                    if pd.isna(name): continue
                    ip = os.path.join(img_d, str(name))
                    if not os.path.exists(ip):
                        bn = os.path.splitext(str(name))[0]
                        for ext in ['.jpg','.jpeg','.png']:
                            if os.path.exists(os.path.join(img_d, bn+ext)):
                                ip = os.path.join(img_d, bn+ext); break
                        else: continue
                    tr = row.get('target')
                    if tr is None: continue
                    tl = ast.literal_eval(tr) if isinstance(tr, str) else tr
                    for oi, mi in enumerate(odir_map):
                        if tl[oi] == 1:
                            paths.append(ip); labels.append(mi); break

    # DR 2015
    dr = roots.get("eye_dr")
    if dr:
        for sub in ["colored_images","colored_images/colored_images",""]:
            dp = os.path.join(dr, sub) if sub else dr
            if os.path.exists(dp):
                for cls in os.listdir(dp):
                    fp = os.path.join(dp, cls)
                    if not os.path.isdir(fp): continue
                    cl = cls.lower()
                    if "no_dr" in cl or cl == "0": lbl = 0
                    elif "mild" in cl or cl == "1": lbl = 1
                    elif "moderate" in cl or cl == "2": lbl = 1
                    elif "severe" in cl or cl == "3": lbl = 1
                    elif "proliferat" in cl or cl == "4": lbl = 1
                    else: continue
                    for f in sorted(os.listdir(fp)):
                        if f.lower().endswith(('.png','.jpg','.jpeg')):
                            paths.append(os.path.join(fp, f)); labels.append(lbl)
                break

    # Retinal disease
    rd = roots.get("eye_retinal")
    if rd:
        rd_map = {"normal":0,"diabetic retinopathy":1,"glaucoma":2,"cataract":7,
                   "amd":3,"hypertension":4,"myopia":5,"other":6}
        for r, ds, fs in os.walk(rd):
            for d in ds:
                dl = d.lower()
                lbl = None
                for k,v in rd_map.items():
                    if k in dl: lbl = v; break
                if lbl is not None:
                    for f in os.listdir(os.path.join(r, d)):
                        if f.lower().endswith(('.png','.jpg','.jpeg')):
                            paths.append(os.path.join(r, d, f)); labels.append(lbl)

    print(f"Eye: {len(paths)} images")
    counts = Counter(labels)
    for i, c in enumerate(EYE_CLASSES): print(f"  {c}: {counts.get(i,0)}")
    return paths, labels

# ============================================================
# TRANSFORMS
# ============================================================
def chest_tf():
    tr = T.Compose([T.Resize((256,256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                    T.RandomRotation(10), T.ColorJitter(0.2,0.2),
                    T.ToTensor(), T.Normalize(MEAN,STD)])
    vl = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize(MEAN,STD)])
    return tr, vl

def brain_tf():
    tr = T.Compose([T.Resize((256,256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(0.3), T.RandomRotation(15),
                    T.ColorJitter(0.15,0.15), T.ToTensor(), T.Normalize(MEAN,STD)])
    vl = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize(MEAN,STD)])
    return tr, vl

def eye_tf():
    tr = T.Compose([T.Resize((256,256)), T.RandomCrop(224), T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(0.3), T.RandomRotation(20),
                    T.ColorJitter(0.2,0.2,0.1), T.ToTensor(), T.Normalize(MEAN,STD)])
    vl = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize(MEAN,STD)])
    return tr, vl

# ============================================================
# SPLIT
# ============================================================
def split(paths, labels, val=0.15, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(paths))
    n = int(len(paths) * val)
    vi, ti = idx[:n], idx[n:]
    return ([paths[i] for i in ti], [labels[i] for i in ti]), ([paths[i] for i in vi], [labels[i] for i in vi])

# ============================================================
# TRAIN CHEST (DenseNet-121, multi-label)
# ============================================================
def train_chest(paths, labels, epochs=20, bs=32, lr=1e-4):
    print("\n" + "="*60)
    print("  CHEST X-RAY (DenseNet-121, 20 epochs)")
    print("="*60)
    (tp,tl),(vp,vl) = split(paths, labels)
    tr_tf, vl_tf = chest_tf()
    td = ImgDataset(tp, tl, tr_tf, multi_label=True)
    vd = ImgDataset(vp, vl, vl_tf, multi_label=True)

    lc = np.sum(tl, axis=0); lw = 1.0/(lc+1)
    sw = [sum(lw[i] for i in range(8) if l[i]>0.5) for l in tl]
    sampler = WeightedRandomSampler(sw, len(sw))

    tl_dr = DataLoader(td, bs, sampler=sampler, num_workers=2, pin_memory=True)
    vl_dr = DataLoader(vd, bs, shuffle=False, num_workers=2, pin_memory=True)

    model = models.densenet121(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, 8), nn.Sigmoid())
    model = model.to(DEVICE)
    for p in list(model.parameters())[:-10]: p.requires_grad = False

    crit = nn.BCELoss()
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    best = 0.0

    for ep in range(epochs):
        model.train(); rl=0; ap,at=[],[]
        for img, tgt in tqdm(tl_dr, desc=f"Chest {ep+1}/{epochs}"):
            img, tgt = img.to(DEVICE), tgt.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, tgt)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            rl += loss.item()*img.size(0)
            ap.append((out>0.5).float().cpu().numpy()); at.append(tgt.cpu().numpy())
        tf1 = f1_score(np.vstack(at), np.vstack(ap), average='macro', zero_division=0)

        model.eval(); vl2=0; vp2,vt2=[],[]
        with torch.no_grad():
            for img, tgt in vl_dr:
                img, tgt = img.to(DEVICE), tgt.to(DEVICE)
                with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, tgt)
                vl2 += loss.item()*img.size(0)
                vp2.append((out>0.5).float().cpu().numpy()); vt2.append(tgt.cpu().numpy())
        vp2,vt2 = np.vstack(vp2),np.vstack(vt2)
        vf1 = f1_score(vt2, vp2, average='macro', zero_division=0)
        sched.step()
        print(f"  Ep {ep+1}: val_f1={vf1:.4f} train_f1={tf1:.4f}")
        for i,c in enumerate(CHEST_CLASSES):
            print(f"    {c}: {f1_score(vt2[:,i], vp2[:,i], zero_division=0):.3f}")
        if vf1 > best:
            best = vf1
            torch.save(model.state_dict(), os.path.join(OUTPUT, "best_chest_model.pth"))
            print(f"    -> Saved (best={best:.4f})")

    torch.save(model.state_dict(), os.path.join(OUTPUT, "best_chest_model.pth"))
    print(f"\nChest DONE. Best F1: {best:.4f}")
    del model, tl_dr, vl_dr; gc.collect(); torch.cuda.empty_cache()
    return best

# ============================================================
# TRAIN BRAIN (ConvNeXt-Base, multi-class)
# ============================================================
def train_brain(paths, labels, epochs=20, bs=32, lr=1e-4):
    print("\n" + "="*60)
    print("  BRAIN MRI (ConvNeXt-Base, 20 epochs)")
    print("="*60)
    (tp,tl),(vp,vl) = split(paths, labels)
    tr_tf, vl_tf = brain_tf()
    td = ImgDataset(tp, tl, tr_tf)
    vd = ImgDataset(vp, vl, vl_tf)
    nc = len(BRAIN_CLASSES)

    lc = Counter(tl); cw = {i:1.0/(lc.get(i,1)) for i in range(nc)}
    sw = [cw[l] for l in tl]
    sampler = WeightedRandomSampler(sw, len(sw))

    tl_dr = DataLoader(td, bs, sampler=sampler, num_workers=2, pin_memory=True)
    vl_dr = DataLoader(vd, bs, shuffle=False, num_workers=2, pin_memory=True)

    model = models.convnext_base(weights="IMAGENET1K_V1")
    model.classifier[2] = nn.Sequential(nn.Linear(model.classifier[2].in_features, nc), nn.Sigmoid())
    model = model.to(DEVICE)
    for p in list(model.parameters())[:-15]: p.requires_grad = False

    crit = nn.BCELoss()
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    best = 0.0

    for ep in range(epochs):
        model.train(); rl=0; ap,at=[],[]
        for img, tgt in tqdm(tl_dr, desc=f"Brain {ep+1}/{epochs}"):
            img = img.to(DEVICE)
            oh = torch.zeros(img.size(0), nc, device=DEVICE)
            oh.scatter_(1, tgt.unsqueeze(1).long(), 1.0)
            opt.zero_grad()
            with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, oh)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            rl += loss.item()*img.size(0)
            ap.append(out.argmax(1).cpu().numpy()); at.append(tgt.numpy())
        tf1 = f1_score(np.concatenate(at), np.concatenate(ap), average='macro', zero_division=0)

        model.eval(); vl2=0; vp2,vt2=[],[]
        with torch.no_grad():
            for img, tgt in vl_dr:
                img = img.to(DEVICE)
                oh = torch.zeros(img.size(0), nc, device=DEVICE)
                oh.scatter_(1, tgt.unsqueeze(1).long(), 1.0)
                with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, oh)
                vl2 += loss.item()*img.size(0)
                vp2.append(out.argmax(1).cpu().numpy()); vt2.append(tgt.numpy())
        vp2,vt2 = np.concatenate(vp2),np.concatenate(vt2)
        vf1 = f1_score(vt2, vp2, average='macro', zero_division=0)
        sched.step()
        print(f"  Ep {ep+1}: val_f1={vf1:.4f} train_f1={tf1:.4f}")
        pr = sorted(set(vt2))
        print(classification_report(vt2, vp2, labels=pr, target_names=[BRAIN_CLASSES[i] for i in pr], zero_division=0))
        if vf1 > best:
            best = vf1
            torch.save(model.state_dict(), os.path.join(OUTPUT, "best_brain_class_model.pth"))
            print(f"  -> Saved (best={best:.4f})")

    torch.save(model.state_dict(), os.path.join(OUTPUT, "best_brain_class_model.pth"))
    print(f"\nBrain DONE. Best F1: {best:.4f}")
    del model, tl_dr, vl_dr; gc.collect(); torch.cuda.empty_cache()
    return best

# ============================================================
# TRAIN EYE (EfficientNet-B5, multi-class)
# ============================================================
def train_eye(paths, labels, epochs=20, bs=16, lr=1e-4):
    print("\n" + "="*60)
    print("  EYE FUNDUS (EfficientNet-B5, 20 epochs)")
    print("="*60)
    (tp,tl),(vp,vl) = split(paths, labels)
    tr_tf, vl_tf = eye_tf()
    td = ImgDataset(tp, tl, tr_tf)
    vd = ImgDataset(vp, vl, vl_tf)
    nc = len(EYE_CLASSES)

    lc = Counter(tl); cw = {i:1.0/(lc.get(i,1)) for i in range(nc)}
    sw = [cw[l] for l in tl]
    sampler = WeightedRandomSampler(sw, len(sw))

    tl_dr = DataLoader(td, bs, sampler=sampler, num_workers=2, pin_memory=True)
    vl_dr = DataLoader(vd, bs, shuffle=False, num_workers=2, pin_memory=True)

    model = models.efficientnet_b5(weights="IMAGENET1K_V1")
    model.classifier = nn.Sequential(nn.Dropout(0.4, inplace=True),
                                     nn.Linear(model.classifier[1].in_features, nc), nn.Sigmoid())
    model = model.to(DEVICE)
    for p in list(model.parameters())[:-15]: p.requires_grad = False

    crit = nn.BCELoss()
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    best = 0.0

    for ep in range(epochs):
        model.train(); rl=0; ap,at=[],[]
        for img, tgt in tqdm(tl_dr, desc=f"Eye {ep+1}/{epochs}"):
            img = img.to(DEVICE)
            oh = torch.zeros(img.size(0), nc, device=DEVICE)
            oh.scatter_(1, tgt.unsqueeze(1).long(), 1.0)
            opt.zero_grad()
            with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, oh)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            rl += loss.item()*img.size(0)
            ap.append(out.argmax(1).cpu().numpy()); at.append(tgt.numpy())
        tf1 = f1_score(np.concatenate(at), np.concatenate(ap), average='macro', zero_division=0)

        model.eval(); vl2=0; vp2,vt2=[],[]
        with torch.no_grad():
            for img, tgt in vl_dr:
                img = img.to(DEVICE)
                oh = torch.zeros(img.size(0), nc, device=DEVICE)
                oh.scatter_(1, tgt.unsqueeze(1).long(), 1.0)
                with torch.amp.autocast("cuda"): out = model(img); loss = crit(out, oh)
                vl2 += loss.item()*img.size(0)
                vp2.append(out.argmax(1).cpu().numpy()); vt2.append(tgt.numpy())
        vp2,vt2 = np.concatenate(vp2),np.concatenate(vt2)
        vf1 = f1_score(vt2, vp2, average='macro', zero_division=0)
        sched.step()
        print(f"  Ep {ep+1}: val_f1={vf1:.4f} train_f1={tf1:.4f}")
        pr = sorted(set(vt2))
        print(classification_report(vt2, vp2, labels=pr, target_names=[EYE_CLASSES[i] for i in pr], zero_division=0))
        if vf1 > best:
            best = vf1
            torch.save(model.state_dict(), os.path.join(OUTPUT, "best_eye_class_model.pth"))
            print(f"  -> Saved (best={best:.4f})")

    torch.save(model.state_dict(), os.path.join(OUTPUT, "best_eye_class_model.pth"))
    print(f"\nEye DONE. Best F1: {best:.4f}")
    del model, tl_dr, vl_dr; gc.collect(); torch.cuda.empty_cache()
    return best

# ============================================================
# SEGMENTATION MODELS (random init)
# ============================================================
def save_seg():
    from monai.networks.nets import UNet, BasicUNet
    bs = UNet(2, 1, 1, (16,32,64,128,256), (2,2,2,2), num_res_units=2).to(DEVICE)
    torch.save(bs.state_dict(), os.path.join(OUTPUT, "best_brain_seg_model.pth"))
    del bs
    es = BasicUNet(2, 3, 1, (32,64,128,256,512,32), act="relu", norm="instance").to(DEVICE)
    torch.save(es.state_dict(), os.path.join(OUTPUT, "best_eye_seg_model.pth"))
    del es
    gc.collect(); torch.cuda.empty_cache()

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    t0 = time.time()
    print("\n" + "="*60)
    print("  MedVision AI - Kaggle Full Training v4.0")
    print("="*60)

    roots = find_datasets()
    print("\nFound datasets:")
    for k,v in roots.items(): print(f"  {k}: {v}")

    results = {}

    cp, cl = load_chest(roots)
    if cp: results["chest"] = train_chest(cp, cl, epochs=20, bs=32)
    gc.collect(); torch.cuda.empty_cache()

    bp, bl = load_brain(roots)
    if bp: results["brain"] = train_brain(bp, bl, epochs=20, bs=32)
    gc.collect(); torch.cuda.empty_cache()

    ep, el = load_eye(roots)
    if ep: results["eye"] = train_eye(ep, el, epochs=20, bs=16)
    gc.collect(); torch.cuda.empty_cache()

    save_seg()

    print("\n" + "="*60)
    print(f"  DONE in {(time.time()-t0)/60:.1f} min")
    print("="*60)
    for f in sorted(os.listdir(OUTPUT)):
        if f.endswith('.pth'):
            print(f"  {f}: {os.path.getsize(os.path.join(OUTPUT,f))/1e6:.1f}MB")
    print("\nBest F1:")
    for m,f1 in results.items(): print(f"  {m}: {f1:.4f}")
    print("\nDownload .pth files from Output panel ->")
