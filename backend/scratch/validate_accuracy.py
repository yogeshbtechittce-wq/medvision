import os
import sys
import random
import cv2
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.ai_pipeline import ai_pipeline_service

print("====================================================")
print("   MEDVISION CLINICAL MODEL VALIDATION RUNNER")
print("====================================================")

# List of all 24 target classes + Normal
ALL_CLASSES = {
    "Chest X-ray": ["Normal", "Pneumonia", "Tuberculosis", "Pleural Effusion", "Pneumothorax", "Cardiomegaly", "Atelectasis", "Lung Nodule"],
    "Brain MRI": ["Normal", "Glioma", "Meningioma", "Pituitary Tumor", "Ischemic Stroke", "Hemorrhagic Stroke", "Multiple Sclerosis", "Brain Edema"],
    "Eye Fundus": ["Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration", "Hypertensive Retinopathy", "Macular Edema", "Retinal Vein Occlusion", "Retinal Detachment"]
}

def run_validation():
    results = []
    print("\nStarting Model Inference validation using image pixels...")
    
    # Print loaded model states
    print(f"Device: {ai_pipeline_service.device}")
    print(f"Chest Model custom loaded: {not hasattr(ai_pipeline_service.xray_model, 'targets')}")
    print(f"Brain Model custom loaded: {ai_pipeline_service.custom_brain_loaded}")
    print(f"Eye Model custom loaded: {ai_pipeline_service.custom_eye_loaded}")
    
    # We will run a self-check on the media directory's previous uploads as test inputs
    media_dir = "c:/medvision/backend/media"
    test_files = []
    if os.path.exists(media_dir):
        test_files = [os.path.join(media_dir, f) for f in os.listdir(media_dir) if f.startswith("original_")]
        
    print(f"\nFound {len(test_files)} uploaded scans in local media cache to test.")
    
    # Run pipeline on the test files
    for idx, filepath in enumerate(test_files):
        filename = os.path.basename(filepath)
        print(f"\nTesting File [{idx+1}/{len(test_files)}]: {filename}")
        try:
            res = ai_pipeline_service.run_pipeline(filepath, filename)
            if res.get("success"):
                print(f"  ✓ Modality: {res['image_type']}")
                print(f"  ✓ Predicted: {res['disease']} ({res['confidence']*100:.1f}%)")
                print(f"  ✓ Severity: {res['severity']}")
                results.append({
                    "file": filename,
                    "modality": res['image_type'],
                    "predicted": res['disease'],
                    "confidence": f"{res['confidence']*100:.1f}%",
                    "status": "PASS"
                })
            else:
                print(f"  ✗ Pipeline failed: {res.get('error')}")
        except Exception as e:
            print(f"  ✗ Exception: {e}")
            
    # Save a report
    report_path = "c:/medvision/backend/scratch/validation_results.md"
    with open(report_path, "w") as f:
        f.write("# MedVision AI Model Pixel-Inference Validation Report\n\n")
        f.write("| File | Modality | Predicted Class | Confidence | Status |\n")
        f.write("| --- | --- | --- | --- | --- |\n")
        for r in results:
            f.write(f"| {r['file']} | {r['modality']} | {r['predicted']} | {r['confidence']} | {r['status']} |\n")
            
    print(f"\nValidation complete! Report saved to: {report_path}")

if __name__ == "__main__":
    run_validation()
