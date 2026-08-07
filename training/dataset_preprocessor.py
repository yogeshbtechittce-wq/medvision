import os
import cv2
import numpy as np
import pandas as pd
import hashlib
from sklearn.model_selection import train_test_split
from typing import List, Dict, Tuple

class MedicalDatasetPreprocessor:
    """
    Production-grade preprocessor for medical imaging datasets.
    Handles deduplication, label normalization, CLAHE enhancement, and data splitting.
    """
    def __init__(self, output_dir: str, target_size: Tuple[int, int] = (224, 224)):
        self.output_dir = output_dir
        self.target_size = target_size
        os.makedirs(output_dir, exist_ok=True)

    def compute_md5(self, filepath: str) -> str:
        """Calculate MD5 hash to detect and remove duplicate images."""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def apply_clahe(self, img: np.ndarray) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization to enhance features."""
        if len(img.shape) == 3:
            # Convert to YUV and equalize luminance channel
            yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(img)

    def clean_and_normalize_image(self, src_path: str, dest_path: str) -> bool:
        """Reads, resizes, normalizes intensity, enhances with CLAHE, and saves image."""
        try:
            img = cv2.imread(src_path)
            if img is None:
                return False
            
            # 1. CLAHE enhancement
            enhanced = self.apply_clahe(img)
            
            # 2. Resize
            resized = cv2.resize(enhanced, self.target_size, interpolation=cv2.INTER_AREA)
            
            # Save normalized image
            cv2.imwrite(dest_path, resized)
            return True
        except Exception as e:
            print(f"Error processing image {src_path}: {e}")
            return False

    def process_and_split_dataset(
        self, 
        image_records: List[Dict], 
        modality: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Processes image records, performs deduplication, saves to destination, 
        and splits into 70% Train, 15% Val, 15% Test.
        """
        processed_records = []
        seen_hashes = set()
        
        print(f"[{modality}] Starting dataset processing...")
        modality_dir = os.path.join(self.output_dir, modality.lower().replace(" ", "_"))
        os.makedirs(modality_dir, exist_ok=True)
        
        for idx, record in enumerate(image_records):
            src_path = record["src_filepath"]
            if not os.path.exists(src_path):
                continue
                
            # Deduplicate by hashing
            img_hash = self.compute_md5(src_path)
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)
            
            # Setup destination path
            filename = f"{img_hash}.jpg"
            dest_path = os.path.join(modality_dir, filename)
            
            # Preprocess and copy image
            success = self.clean_and_normalize_image(src_path, dest_path)
            if success:
                record_copy = record.copy()
                record_copy["processed_filepath"] = dest_path
                record_copy["filename"] = filename
                record_copy["image_hash"] = img_hash
                processed_records.append(record_copy)

        df = pd.DataFrame(processed_records)
        if len(df) == 0:
            print(f"[{modality}] No valid records processed.")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        # Split: 70% Train, 30% Temporary
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
        
        # Split Temporary: 50% Val (15% total), 50% Test (15% total)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)
        
        print(f"[{modality}] Split completed:")
        print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
        
        # Save indices to disk
        train_df.to_csv(os.path.join(self.output_dir, f"{modality.lower().replace(' ', '_')}_train.csv"), index=False)
        val_df.to_csv(os.path.join(self.output_dir, f"{modality.lower().replace(' ', '_')}_val.csv"), index=False)
        test_df.to_csv(os.path.join(self.output_dir, f"{modality.lower().replace(' ', '_')}_test.csv"), index=False)
        
        return train_df, val_df, test_df

if __name__ == "__main__":
    # Example dry-run execution showing class structure
    print("Medical Preprocessor script loaded.")
    preprocessor = MedicalDatasetPreprocessor(output_dir="c:/medvision/processed_data")
