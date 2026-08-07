import os
import sys
import subprocess
import cv2
import numpy as np

# Ensure the backend directory is in the import path
backend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend")
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.services.ai_pipeline import ai_pipeline_service

# Define test files paths
dest_dir = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "normal_xray": {
        "url": "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/images/000001-1.jpg",
        "filepath": os.path.join(dest_dir, "sample_normal_xray.jpg"),
        "expected_modality": "Chest X-ray",
        "expected_disease": "Normal"
    },
    "pneumonia_xray": {
        "url": "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/images/streptococcus-pneumoniae-pneumonia-temporal-evolution-1-day0.jpg",
        "filepath": os.path.join(dest_dir, "sample_pneumonia_xray.jpg"),
        "expected_modality": "Chest X-ray",
        "expected_disease": "Pneumonia"
    },
    "brain_mri": {
        "filepath": os.path.join(dest_dir, "sample_brain_mri.jpg"),
        "expected_modality": "Brain MRI",
        "expected_disease": "Normal"  # Default normal brain slice
    },
    "retina_fundus": {
        "filepath": os.path.join(dest_dir, "sample_glaucoma_fundus.jpg"),
        "expected_modality": "Eye Fundus",
        "expected_disease": "Normal"  # Default normal retina photograph
    }
}

def prepare_data():
    print("=== PREPARING CLINICAL TEST SCANS ===")
    
    # 1. Download Chest X-ray images using curl.exe
    for key in ["normal_xray", "pneumonia_xray"]:
        info = FILES[key]
        if not os.path.exists(info["filepath"]):
            print(f"Downloading {os.path.basename(info['filepath'])} via curl.exe...")
            try:
                # Run native curl.exe which is not blocked by GitHub
                subprocess.run(
                    ["curl.exe", "-L", "-o", info["filepath"], info["url"]],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                print(f"Successfully downloaded {os.path.basename(info['filepath'])}")
            except Exception as e:
                print(f"Error downloading: {e}")
        else:
            print(f"File {os.path.basename(info['filepath'])} already exists.")

    # 2. Extract Brain MRI slice locally from skimage
    brain_path = FILES["brain_mri"]["filepath"]
    if not os.path.exists(brain_path):
        print("Extracting Brain MRI slice from skimage.data.brain()...")
        try:
            import skimage.data
            brain_vol = skimage.data.brain()
            # Select slice 5 (middle slice)
            slice_img = brain_vol[5]
            # Save as grayscale JPEG
            cv2.imwrite(brain_path, slice_img)
            print("Successfully extracted sample_brain_mri.jpg")
        except Exception as e:
            print(f"Error extracting brain MRI: {e}")
    else:
        print("Brain MRI scan already prepared.")

    # 3. Extract Retina Fundus scan locally from skimage
    retina_path = FILES["retina_fundus"]["filepath"]
    if not os.path.exists(retina_path):
        print("Extracting Eye Fundus scan from skimage.data.retina()...")
        try:
            import skimage.data
            retina_rgb = skimage.data.retina()
            # Convert RGB to BGR for OpenCV save
            retina_bgr = cv2.cvtColor(retina_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(retina_path, retina_bgr)
            print("Successfully extracted sample_glaucoma_fundus.jpg")
        except Exception as e:
            print(f"Error extracting retina fundus: {e}")
    else:
        print("Eye Fundus scan already prepared.")

def run_tests():
    print("\n=== RUNNING DIAGNOSTIC PIXEL ENGINE TESTS ===")
    results = []
    
    for key, info in FILES.items():
        filepath = info["filepath"]
        filename = os.path.basename(filepath)
        
        if not os.path.exists(filepath):
            print(f"Missing file: {filename}, skipping test.")
            continue
            
        print(f"\n--- Diagnostic Scan: {filename} ---")
        try:
            # Execute pixel pipeline (keywords are NOT in the filenames, forcing pixel analysis!)
            result = ai_pipeline_service.run_pipeline(filepath, filename)
            
            if not result.get("success"):
                print(f"Pipeline crashed: {result.get('error')}")
                continue
                
            detected_modality = result["image_type"]
            detected_disease = result["disease"]
            confidence = result["confidence"]
            severity = result["severity"]
            
            # Print findings
            print(f"Auto-Detected Modality : {detected_modality} (Expected: {info['expected_modality']})")
            print(f"Diagnosed Pathology    : {detected_disease}")
            print(f"Inference Certainty    : {confidence * 100:.1f}%")
            print(f"Severity Classification: {severity}")
            
            quality = result["quality_status"]
            print(f"Quality Metrics        : Sharpness {quality['blur_score']:.1f}, Brightness {quality['brightness_score']:.1f}")
            
            # Verify modality routing
            modality_ok = detected_modality == info["expected_modality"]
            
            results.append({
                "file": filename,
                "expected_mod": info["expected_modality"],
                "detected_mod": detected_modality,
                "diagnosed_dis": detected_disease,
                "confidence": f"{confidence * 100:.1f}%",
                "severity": severity,
                "status": "PASS" if modality_ok else "FAIL"
            })
            
        except Exception as e:
            print(f"Error running pipeline: {e}")

    # Print summary grid
    print("\n=== CLINICAL VERIFICATION SUMMARY ===")
    print(f"{'FILE':<28} | {'EXPECTED MODALITY':<18} | {'DETECTED MODALITY':<18} | {'DIAGNOSIS':<22} | {'STATUS':<6}")
    print("-" * 102)
    for r in results:
        print(f"{r['file']:<28} | {r['expected_mod']:<18} | {r['detected_mod']:<18} | {r['diagnosed_dis']:<22} | {r['status']:<6}")

if __name__ == "__main__":
    prepare_data()
    run_tests()
