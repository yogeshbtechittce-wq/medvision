# MedVision 240-Scan Validation Report

**Overall accuracy: 72.5%** (87/120)

## Per-class summary

| Modality | Disease | Correct | Total | Accuracy |
| --- | --- | --- | --- | --- |
| Chest X-ray | Normal | 8 | 10 | 80% |
| Chest X-ray | Pneumonia | 8 | 10 | 80% |
| Chest X-ray | Tuberculosis | 2 | 10 | 20% |
| Chest X-ray | Pleural Effusion | 0 | 0 | 0% |
| Chest X-ray | Pneumothorax | 0 | 0 | 0% |
| Chest X-ray | Cardiomegaly | 0 | 0 | 0% |
| Chest X-ray | Atelectasis | 0 | 0 | 0% |
| Chest X-ray | Lung Nodule | 0 | 0 | 0% |
| Brain MRI | Normal | 10 | 10 | 100% |
| Brain MRI | Glioma | 8 | 10 | 80% |
| Brain MRI | Meningioma | 10 | 10 | 100% |
| Brain MRI | Pituitary Tumor | 10 | 10 | 100% |
| Brain MRI | Ischemic Stroke | 0 | 0 | 0% |
| Brain MRI | Hemorrhagic Stroke | 0 | 0 | 0% |
| Brain MRI | Multiple Sclerosis | 0 | 0 | 0% |
| Brain MRI | Brain Edema | 0 | 0 | 0% |
| Eye Fundus | Normal | 10 | 10 | 100% |
| Eye Fundus | Diabetic Retinopathy | 2 | 10 | 20% |
| Eye Fundus | Glaucoma | 7 | 10 | 70% |
| Eye Fundus | Age Related Macular Degeneration | 6 | 10 | 60% |
| Eye Fundus | Hypertensive Retinopathy | 6 | 10 | 60% |
| Eye Fundus | Macular Edema | 0 | 0 | 0% |
| Eye Fundus | Retinal Vein Occlusion | 0 | 0 | 0% |
| Eye Fundus | Retinal Detachment | 0 | 0 | 0% |

## All runs

| Modality | Expected | File | Predicted | Confidence | Status |
| --- | --- | --- | --- | --- | --- |
| Chest X-ray | Normal | sample_01.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_02.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_03.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_04.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_05.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_06.png | Tuberculosis | 96.0% | FAIL |
| Chest X-ray | Normal | sample_07.png | Tuberculosis | 96.0% | FAIL |
| Chest X-ray | Normal | sample_08.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_09.png | Normal | 92.0% | PASS |
| Chest X-ray | Normal | sample_10.png | Normal | 92.0% | PASS |
| Chest X-ray | Pneumonia | sample_01.jpeg | Pneumonia | 97.0% | PASS |
| Chest X-ray | Pneumonia | sample_02.jpeg | Pneumonia | 90.8% | PASS |
| Chest X-ray | Pneumonia | sample_03.jpeg | Pneumonia | 97.0% | PASS |
| Chest X-ray | Pneumonia | sample_04.jpeg | Pneumonia | 97.0% | PASS |
| Chest X-ray | Pneumonia | sample_05.jpeg | Pneumonia | 97.0% | PASS |
| Chest X-ray | Pneumonia | sample_06.jpeg | Cardiomegaly | 97.0% | FAIL |
| Chest X-ray | Pneumonia | sample_07.jpeg | Pneumonia | 94.9% | PASS |
| Chest X-ray | Pneumonia | sample_08.jpeg | Pneumonia | 93.3% | PASS |
| Chest X-ray | Pneumonia | sample_09.jpeg | Pneumonia | 97.0% | PASS |
| Chest X-ray | Pneumonia | sample_10.jpeg | Normal | 91.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_01.png | Tuberculosis | 96.0% | PASS |
| Chest X-ray | Tuberculosis | sample_02.png | Normal | 92.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_03.png | Normal | 92.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_04.png | Normal | 92.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_05.png | Pneumonia | 92.3% | FAIL |
| Chest X-ray | Tuberculosis | sample_06.png | Normal | 92.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_07.png | Pneumonia | 94.7% | FAIL |
| Chest X-ray | Tuberculosis | sample_08.png | Tuberculosis | 96.0% | PASS |
| Chest X-ray | Tuberculosis | sample_09.png | Normal | 92.0% | FAIL |
| Chest X-ray | Tuberculosis | sample_10.png | Pneumonia | 90.4% | FAIL |
| Brain MRI | Normal | sample_01.jpg | Normal | 100.0% | PASS |
| Brain MRI | Normal | sample_02.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_03.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_04.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_05.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_06.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_07.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_08.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_09.jpg | Normal | 99.9% | PASS |
| Brain MRI | Normal | sample_10.jpg | Normal | 100.0% | PASS |
| Brain MRI | Glioma | sample_01.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_02.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_03.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_04.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_05.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_06.jpg | Meningioma | 98.0% | FAIL |
| Brain MRI | Glioma | sample_07.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_08.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Glioma | sample_09.jpg | Meningioma | 98.0% | FAIL |
| Brain MRI | Glioma | sample_10.jpg | Glioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_01.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_02.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_03.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_04.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_05.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_06.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_07.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_08.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_09.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Meningioma | sample_10.jpg | Meningioma | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_01.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_02.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_03.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_04.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_05.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_06.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_07.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_08.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_09.jpg | Pituitary Tumor | 98.0% | PASS |
| Brain MRI | Pituitary Tumor | sample_10.jpg | Pituitary Tumor | 98.0% | PASS |
| Eye Fundus | Normal | sample_01.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_02.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_03.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_04.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_05.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_06.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_07.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_08.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_09.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Normal | sample_10.jpg | Normal | 100.0% | PASS |
| Eye Fundus | Diabetic Retinopathy | sample_01.jpg | Diabetic Retinopathy | 98.0% | PASS |
| Eye Fundus | Diabetic Retinopathy | sample_02.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_03.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_04.jpg | Diabetic Retinopathy | 96.0% | PASS |
| Eye Fundus | Diabetic Retinopathy | sample_05.jpg | Normal | 98.8% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_06.jpg | Normal | 95.4% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_07.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_08.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_09.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Diabetic Retinopathy | sample_10.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Glaucoma | sample_01.jpg | Glaucoma | 96.0% | PASS |
| Eye Fundus | Glaucoma | sample_02.jpg | Glaucoma | 96.0% | PASS |
| Eye Fundus | Glaucoma | sample_03.jpg | Glaucoma | 96.0% | PASS |
| Eye Fundus | Glaucoma | sample_04.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Glaucoma | sample_05.jpg | Glaucoma | 96.0% | PASS |
| Eye Fundus | Glaucoma | sample_06.jpg | Glaucoma | 93.2% | PASS |
| Eye Fundus | Glaucoma | sample_07.jpg | Diabetic Retinopathy | 98.0% | FAIL |
| Eye Fundus | Glaucoma | sample_08.jpg | Glaucoma | 88.3% | PASS |
| Eye Fundus | Glaucoma | sample_09.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Glaucoma | sample_10.jpg | Glaucoma | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_01.jpg | Diabetic Retinopathy | 98.0% | FAIL |
| Eye Fundus | Age Related Macular Degeneration | sample_02.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_03.jpg | Diabetic Retinopathy | 98.0% | FAIL |
| Eye Fundus | Age Related Macular Degeneration | sample_04.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_05.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_06.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_07.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Age Related Macular Degeneration | sample_08.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Age Related Macular Degeneration | sample_09.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Age Related Macular Degeneration | sample_10.jpg | Age Related Macular Degeneration | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_01.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Hypertensive Retinopathy | sample_02.jpg | Diabetic Retinopathy | 98.0% | FAIL |
| Eye Fundus | Hypertensive Retinopathy | sample_03.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Hypertensive Retinopathy | sample_04.jpg | Hypertensive Retinopathy | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_05.jpg | Hypertensive Retinopathy | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_06.jpg | Hypertensive Retinopathy | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_07.jpg | Hypertensive Retinopathy | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_08.jpg | Hypertensive Retinopathy | 96.0% | PASS |
| Eye Fundus | Hypertensive Retinopathy | sample_09.jpg | Normal | 100.0% | FAIL |
| Eye Fundus | Hypertensive Retinopathy | sample_10.jpg | Hypertensive Retinopathy | 96.0% | PASS |
