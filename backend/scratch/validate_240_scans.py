"""Validate the focused 12-condition production scope."""
import os
import sys
import uuid
import cv2

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, backend_path)

from app.services.ai_pipeline import ai_pipeline_service

MODALITIES = ["Chest X-ray", "Brain MRI", "Eye Fundus"]

CLASSES = {
    "Chest X-ray": ["Normal", "Pneumonia", "Tuberculosis"],
    "Brain MRI": ["Normal", "Glioma", "Meningioma", "Pituitary Tumor"],
    "Eye Fundus": [
        "Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration",
        "Hypertensive Retinopathy",
    ],
}

SAMPLES_PER_CLASS = 10
DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "validation_data"))


def classify_modality_for_path(modality: str, img) -> str:
    """Use folder-based modality when running structured validation."""
    return modality


def run_validation(data_root: str = DEFAULT_DATA_ROOT):
    print("=" * 60)
    print("   MEDVISION FOCUSED 12-CONDITION VALIDATOR")
    print("=" * 60)
    print(f"Data root: {data_root}")

    validation_runs = []
    total_scans = 0
    correct_scans = 0
    class_summary = []

    for modality in MODALITIES:
        print(f"\n=== {modality} ===")
        for target_class in CLASSES[modality]:
            class_dir = os.path.join(data_root, modality, target_class)
            if not os.path.isdir(class_dir):
                print(f"  [{target_class}] MISSING folder — skipped")
                class_summary.append((modality, target_class, 0, 0, 0))
                continue

            files = [
                os.path.join(class_dir, f)
                for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
            files = sorted(files)[:SAMPLES_PER_CLASS]

            if not files:
                print(f"  [{target_class}] No images — skipped")
                class_summary.append((modality, target_class, 0, 0, 0))
                continue

            class_correct = 0
            for filepath in files:
                img = cv2.imread(filepath)
                if img is None:
                    continue

                total_scans += 1
                masked = f"scan_{uuid.uuid4().hex[:8]}.jpg"
                try:
                    predicted, confidence, severity, region = ai_pipeline_service.select_disease(
                        img, modality, masked
                    )
                    is_correct = predicted == target_class
                    if is_correct:
                        class_correct += 1
                        correct_scans += 1
                    status = "PASS" if is_correct else "FAIL"
                    validation_runs.append({
                        "modality": modality,
                        "ground_truth": target_class,
                        "file": os.path.basename(filepath),
                        "predicted": predicted,
                        "confidence": f"{confidence * 100:.1f}%",
                        "status": status,
                    })
                    if not is_correct:
                        print(f"    FAIL {os.path.basename(filepath)}: expected {target_class}, got {predicted} ({confidence:.1%})")
                except Exception as exc:
                    print(f"    ERROR {os.path.basename(filepath)}: {exc}")

            acc = (class_correct / len(files) * 100) if files else 0
            class_summary.append((modality, target_class, class_correct, len(files), acc))
            mark = "PASS" if class_correct == len(files) else "FAIL"
            print(f"  [{target_class}] {class_correct}/{len(files)} ({acc:.0f}%) {mark}")

    report_path = os.path.join(os.path.dirname(__file__), "clinical_validation_run.md")
    overall = (correct_scans / total_scans * 100) if total_scans else 0

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# MedVision Focused Validation Report\n\n")
        f.write(f"**Overall accuracy: {overall:.1f}%** ({correct_scans}/{total_scans})\n\n")
        f.write("## Per-class summary\n\n")
        f.write("| Modality | Disease | Correct | Total | Accuracy |\n")
        f.write("| --- | --- | --- | --- | --- |\n")
        for mod, cls, corr, tot, acc in class_summary:
            f.write(f"| {mod} | {cls} | {corr} | {tot} | {acc:.0f}% |\n")
        f.write("\n## All runs\n\n")
        f.write("| Modality | Expected | File | Predicted | Confidence | Status |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for r in validation_runs:
            f.write(f"| {r['modality']} | {r['ground_truth']} | {r['file']} | {r['predicted']} | {r['confidence']} | {r['status']} |\n")

    print("\n" + "=" * 60)
    print(f"Total: {correct_scans}/{total_scans} correct ({overall:.1f}%)")
    print(f"Report: {report_path}")
    print("=" * 60)
    return overall, correct_scans, total_scans


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_ROOT
    run_validation(root)
