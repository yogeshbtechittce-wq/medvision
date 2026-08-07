import os
import shutil
import uuid
import time
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database import get_db, Report
from app.config import settings
from app.services.ai_pipeline import ai_pipeline_service
from app.services.pdf_report import generate_clinical_pdf
from app.routers.auth import get_current_user, User
from typing import Optional

router = APIRouter(prefix="/api/analysis", tags=["analysis"])

@router.post("/upload")
def upload_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    token: Optional[str] = None
):
    """
    Primary analysis entrypoint. Accepts an image file, automatically validates,
    runs inference, creates visual layers, saves log details, and yields results.
    Optional token allows saving results to the user's history folder.
    """
    # 1. Save uploaded file to temporary path
    temp_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = ".jpg"
        
    temp_filename = f"temp_{temp_id}{ext}"
    temp_path = os.path.join(settings.MEDIA_DIR, temp_filename)
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # 2. Run the main processing pipeline
        pipeline_result = ai_pipeline_service.run_pipeline(temp_path, file.filename)
        
        # Remove temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        if not pipeline_result.get("success"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=pipeline_result.get("error", "Failed to analyze medical scan.")
            )
            
        # 3. Handle user authentication if token provided
        user_id = None
        if token:
            try:
                from app.routers.auth import get_user_from_token
                user = get_user_from_token(token, db)
                if user:
                    user_id = user.id
            except Exception:
                pass

        # 4. Generate PDF Report on disk
        report_id = pipeline_result["report_id"]
        pdf_filename = f"report_{report_id}.pdf"
        pdf_path = os.path.join(settings.MEDIA_DIR, pdf_filename)
        
        generate_clinical_pdf(
            report_id=report_id,
            original_image_path=pipeline_result["original_filepath"],
            heatmap_image_path=pipeline_result["heatmap_filepath"],
            modality=pipeline_result["image_type"],
            disease=pipeline_result["disease"],
            confidence=pipeline_result["confidence"],
            severity=pipeline_result["severity"],
            findings=pipeline_result["findings"],
            evidence=pipeline_result["evidence"],
            recommendations=pipeline_result["recommendations"],
            output_pdf_path=pdf_path
        )
        
        # Save pdf URL reference
        pipeline_result["pdf_url"] = f"/media/{pdf_filename}"

        # 5. Save report details to Database
        db_report = Report(
            id=report_id,
            user_id=user_id,
            image_type=pipeline_result["image_type"],
            original_filename=pipeline_result["original_filename"],
            filepath=pipeline_result["original_filepath"],
            original_url=pipeline_result["original_url"],
            heatmap_url=pipeline_result["heatmap_url"],
            mask_url=pipeline_result["mask_url"],
            pdf_url=pipeline_result["pdf_url"],
            disease=pipeline_result["disease"],
            confidence=pipeline_result["confidence"],
            severity=pipeline_result["severity"],
            findings=pipeline_result["findings"],
            evidence=pipeline_result["evidence"],
            recommendations=pipeline_result["recommendations"],
            quality_status=pipeline_result["quality_status"]
        )
        
        db.add(db_report)
        db.commit()
        db.refresh(db_report)

        return pipeline_result

    except Exception as e:
        # Cleanup temp file if there's an error
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis pipeline crashed: {str(e)}"
        )

@router.get("/status/{report_id}")
def get_analysis_status(report_id: str, db: Session = Depends(get_db)):
    """
    Retrieve report details by ID
    """
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Medical report not found."
        )
        
    return {
        "success": True,
        "report_id": report.id,
        "image_type": report.image_type,
        "original_filename": report.original_filename,
        "original_url": report.original_url,
        "heatmap_url": report.heatmap_url,
        "mask_url": report.mask_url,
        "pdf_url": report.pdf_url,
        "disease": report.disease,
        "confidence": report.confidence,
        "severity": report.severity,
        "findings": report.findings,
        "evidence": report.evidence,
        "recommendations": report.recommendations,
        "quality_status": report.quality_status,
        "created_at": report.created_at
    }
