from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import or_, desc, asc
from app.database import get_db, Report
from app.routers.auth import get_current_user, User
from typing import Optional, List

router = APIRouter(prefix="/api/reports", tags=["reports"])

@router.get("/history")
def get_reports_history(
    search: Optional[str] = Query(None),
    image_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    sort_by: str = Query("date_desc"),
    token: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Retrieves analysis logs. Supports searching by filename, disease, or findings.
    Supports filtering by image modality and severity levels.
    """
    user_id = None
    if token:
        try:
            from app.routers.auth import get_user_from_token
            user = get_user_from_token(token, db)
            if user:
                user_id = user.id
        except Exception:
            pass

    # Start query
    query = db.query(Report)
    
    # If logged in, filter by user. Otherwise, allow seeing all reports as demo data
    if user_id is not None:
        query = query.filter(Report.user_id == user_id)
        
    # Apply search filter
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            or_(
                Report.original_filename.like(search_filter),
                Report.disease.like(search_filter),
                Report.id.like(search_filter)
            )
        )
        
    # Apply image type filter
    if image_type:
        query = query.filter(Report.image_type == image_type)
        
    # Apply severity filter
    if severity:
        query = query.filter(Report.severity == severity)
        
    # Apply sorting
    if sort_by == "date_desc":
        query = query.order_by(desc(Report.created_at))
    elif sort_by == "date_asc":
        query = query.order_by(asc(Report.created_at))
    elif sort_by == "confidence_desc":
        query = query.order_by(desc(Report.confidence))
    elif sort_by == "confidence_asc":
        query = query.order_by(asc(Report.confidence))
        
    reports = query.all()
    
    return {
        "success": True,
        "count": len(reports),
        "reports": [
            {
                "report_id": r.id,
                "image_type": r.image_type,
                "original_filename": r.original_filename,
                "original_url": r.original_url,
                "heatmap_url": r.heatmap_url,
                "mask_url": r.mask_url,
                "pdf_url": r.pdf_url,
                "disease": r.disease,
                "confidence": r.confidence,
                "severity": r.severity,
                "created_at": r.created_at
            }
            for r in reports
        ]
    }

@router.delete("/delete/{report_id}")
def delete_report(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Deletes a report from user's history
    """
    report = db.query(Report).filter(Report.id == report_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found."
        )
        
    # Verify ownership
    if report.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to delete this report."
        )
        
    db.delete(report)
    db.commit()
    return {"success": True, "message": "Report deleted successfully."}
