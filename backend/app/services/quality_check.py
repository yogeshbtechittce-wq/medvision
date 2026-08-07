import cv2
import numpy as np
from typing import Dict, Any

class QualityCheckService:
    def __init__(self, blur_threshold: float = 5.0):
        self.blur_threshold = blur_threshold

    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """
        Reads an image and checks its quality indicators:
        - Blurriness (using Laplacian variance)
        - Orientation (using image aspect ratio and distribution)
        - Contrast/Brightness checks
        """
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                return {
                    "is_valid": False,
                    "reason": "Unable to read image file or invalid format.",
                    "blur_score": 0.0,
                    "is_blurry": False,
                    "orientation": "unknown",
                    "orientation_correct": False,
                    "contrast_score": 0.0,
                    "brightness_score": 0.0
                }

            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape

            # 1. Blur Detection (Laplacian Variance)
            # Higher variance = sharper edges. Lower variance = blurry.
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            is_blurry = laplacian_var < self.blur_threshold

            # 2. Orientation Detection
            # Medical images (X-rays, MRI, Eye Fundus) are generally portrait or square.
            # If the aspect ratio is extremely horizontal (width / height > 1.6), 
            # it might have a wrong orientation, or require rotation.
            aspect_ratio = width / height
            orientation = "Landscape" if aspect_ratio > 1.2 else ("Portrait" if aspect_ratio < 0.8 else "Square")
            
            # Orientation is informational only — Google / PACS exports are often landscape.
            # Do not reject on aspect ratio; crop + models handle both orientations.
            orientation_correct = True

            # 3. Brightness and Contrast
            mean_brightness = float(np.mean(gray))
            contrast_score = float(np.std(gray))

            # Quality rules — keep only hard failures (unreadable images)
            is_valid = True
            reason = "Image meets clinical quality standards."

            if is_blurry and laplacian_var < 2.0:
                is_valid = False
                reason = f"Image is too blurry (sharpness score {laplacian_var:.1f}). Please re-upload a sharper scan."
            elif mean_brightness < 5:
                is_valid = False
                reason = "Image is too dark. Low brightness level detected."
            elif mean_brightness > 250:
                is_valid = False
                reason = "Image is overexposed. High brightness level detected."
            elif is_blurry:
                # Soft warning only — still allow inference (common for compressed Google images)
                reason = f"Image sharpness is low ({laplacian_var:.1f}); prediction confidence may be reduced."

            return {
                "is_valid": is_valid,
                "reason": reason,
                "blur_score": float(round(laplacian_var, 2)),
                "is_blurry": bool(is_blurry),
                "orientation": orientation,
                "orientation_correct": bool(orientation_correct),
                "contrast_score": float(round(contrast_score, 2)),
                "brightness_score": float(round(mean_brightness, 2)),
                "dimensions": f"{width}x{height} px"
            }

        except Exception as e:
            return {
                "is_valid": False,
                "reason": f"Quality checking failed: {str(e)}",
                "blur_score": 0.0,
                "is_blurry": False,
                "orientation": "unknown",
                "orientation_correct": False,
                "contrast_score": 0.0,
                "brightness_score": 0.0
            }

quality_check_service = QualityCheckService()
