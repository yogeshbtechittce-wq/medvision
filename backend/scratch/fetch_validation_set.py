"""
Download / sample 10 images for each of the 12 focused conditions.
Images are copied into validation_data/{Modality}/{Disease}/ for reproducible testing.
"""
import os
import random
import shutil
import glob

try:
    import kagglehub
except ImportError:
    raise SystemExit("Install kagglehub: pip install kagglehub")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "validation_data"))
SAMPLES_PER_CLASS = 10
SEED = 42

CLASSES = {
    "Chest X-ray": ["Normal", "Pneumonia", "Tuberculosis"],
    "Brain MRI": ["Normal", "Glioma", "Meningioma", "Pituitary Tumor"],
    "Eye Fundus": [
        "Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration",
        "Hypertensive Retinopathy",
    ],
}

# Kaggle dataset slug -> { disease: [folder keyword hints] }
DATASET_SOURCES = {
    "paultimothymooney/chest-xray-pneumonia": {
        "modality": "Chest X-ray",
        "mapping": {
            "Normal": ["train/NORMAL", "test/NORMAL", "val/NORMAL"],
            "Pneumonia": ["train/PNEUMONIA", "test/PNEUMONIA", "val/PNEUMONIA"],
        },
    },
    "tawsifurrahman/tuberculosis-tb-chest-xray-dataset": {
        "modality": "Chest X-ray",
        "mapping": {
            "Tuberculosis": ["Tuberculosis", "tuberculosis", "TB"],
            "Normal": ["Normal", "normal"],
        },
    },
    "masoudnickparvar/brain-tumor-mri-dataset": {
        "modality": "Brain MRI",
        "mapping": {
            "Normal": ["notumor", "no_tumor"],
            "Glioma": ["glioma"],
            "Meningioma": ["meningioma"],
            "Pituitary Tumor": ["pituitary"],
        },
    },
    "andrewmvd/ocular-disease-recognition-odir5k": {
        "modality": "Eye Fundus",
        "mapping": {
            "Normal": ["normal"],
            "Diabetic Retinopathy": ["diabetes", "diabetic"],
            "Glaucoma": ["glaucoma"],
            "Age Related Macular Degeneration": ["amd", "degeneration", "macular_degeneration"],
            "Hypertensive Retinopathy": ["hypertension", "hypertensive"],
        },
    },
}


def _list_images(folder: str) -> list:
    if not os.path.isdir(folder):
        return []
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        files.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return files


def _find_folders(root: str, keywords: list) -> list:
    matches = []
    for dirpath, dirnames, _ in os.walk(root):
        folder = os.path.basename(dirpath).lower()
        if any(kw.lower() in folder for kw in keywords):
            matches.append(dirpath)
    return matches


def _copy_samples(src_files: list, dest_dir: str, n: int = SAMPLES_PER_CLASS) -> int:
    os.makedirs(dest_dir, exist_ok=True)
    for old in glob.glob(os.path.join(dest_dir, "*")):
        if os.path.isfile(old):
            os.remove(old)

    if not src_files:
        return 0

    random.shuffle(src_files)
    picked = src_files[:n]
    for i, src in enumerate(picked):
        ext = os.path.splitext(src)[1] or ".jpg"
        shutil.copy2(src, os.path.join(dest_dir, f"sample_{i + 1:02d}{ext}"))
    return len(picked)


def _populate_from_kaggle(slug: str, cfg: dict, pool: dict) -> None:
    print(f"\n[Fetch] Downloading {slug} ...")
    try:
        root = kagglehub.dataset_download(slug)
    except Exception as exc:
        print(f"  SKIP: {exc}")
        return

    modality = cfg["modality"]
    for disease, keywords in cfg["mapping"].items():
        files = []
        for kw in keywords:
            if "/" in kw:
                candidate = os.path.join(root, *kw.split("/"))
                files.extend(_list_images(candidate))
            else:
                for folder in _find_folders(root, [kw]):
                    files.extend(_list_images(folder))

        # APTOS: filter by CSV diagnosis when applicable
        if slug.endswith("aptos2019-blindness-detection"):
            import pandas as pd
            csv_path = None
            for name in ("train.csv", "valid.csv"):
                p = os.path.join(root, name)
                if os.path.exists(p):
                    csv_path = p
                    break
            if csv_path:
                df = pd.read_csv(csv_path)
                img_dir = os.path.join(root, "train_images")
                if disease == "Normal":
                    ids = df[df["diagnosis"] == 0]["id_code"].tolist()
                else:
                    ids = df[df["diagnosis"] > 0]["id_code"].tolist()
                for code in ids:
                    for ext in (".png", ".jpg", ".jpeg"):
                        p = os.path.join(img_dir, f"{code}{ext}")
                        if os.path.exists(p):
                            files.append(p)

        files = list(set(files))
        key = (modality, disease)
        pool.setdefault(key, []).extend(files)
        print(f"  + {disease}: found {len(files)} candidates")


def build_validation_set() -> dict:
    random.seed(SEED)
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    os.makedirs(ROOT, exist_ok=True)

    pool: dict = {}
    for slug, cfg in DATASET_SOURCES.items():
        _populate_from_kaggle(slug, cfg, pool)

    report = {}
    for modality, diseases in CLASSES.items():
        for disease in diseases:
            dest = os.path.join(ROOT, modality, disease)
            src_files = pool.get((modality, disease), [])
            count = _copy_samples(src_files, dest, SAMPLES_PER_CLASS)
            report[(modality, disease)] = count
            status = "OK" if count >= SAMPLES_PER_CLASS else ("PARTIAL" if count > 0 else "MISSING")
            print(f"[{status}] {modality} / {disease}: {count}/{SAMPLES_PER_CLASS} images")

    return report


if __name__ == "__main__":
    print("=" * 60)
    print("  MEDVISION FOCUSED VALIDATION SET BUILDER")
    print("=" * 60)
    report = build_validation_set()
    total = sum(report.values())
    full = sum(1 for v in report.values() if v >= SAMPLES_PER_CLASS)
    print(f"\nDone. {full}/12 classes have {SAMPLES_PER_CLASS} images. Total copied: {total}")
    print(f"Output: {ROOT}")
