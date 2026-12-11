from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.core import Patient, PredictionLog, User
from app.schemas.imaging import ImageAnalysisResponse, ImagePredictionLogOut
from app.services.imaging_service import analyze_medical_image, get_imaging_metrics
from app.services.security import get_current_user

router = APIRouter(prefix="/api/imaging", tags=["Medical Image Analysis (CNN)"])

ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/analyze", response_model=ImageAnalysisResponse)
async def analyze_image(
    file: UploadFile = File(..., description="Medical image (PNG, JPG, WEBP)"),
    patient_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Upload PNG, JPG, or WEBP.",
        )

    if patient_id is not None:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        if current_user.role != "clinician" and patient.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to analyze images for this patient",
            )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit")

    try:
        result = analyze_medical_image(image_bytes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    log_entry = PredictionLog(
        patient_id=patient_id,
        prediction_type="image_analysis",
        model_used=result["model_used"],
        input_summary={
            "filename": file.filename or "uploaded_image",
            "dimensions": result["image_dimensions"],
            "probabilities": result["class_probabilities"],
        },
        predicted_label=result["predicted_label"],
        confidence_score=result["confidence_score"],
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return ImageAnalysisResponse(
        prediction_id=log_entry.id,
        patient_id=patient_id,
        filename=file.filename or "uploaded_image",
        dataset_trained_on=result["dataset_trained_on"],
        model_used=result["model_used"],
        predicted_label=result["predicted_label"],
        confidence_score=result["confidence_score"],
        class_probabilities=result["class_probabilities"],
        disclaimer=result["disclaimer"],
    )


@router.get("/metrics")
def cnn_evaluation_metrics(current_user: User = Depends(get_current_user)):
    try:
        return get_imaging_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/history", response_model=List[ImagePredictionLogOut])
def imaging_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(PredictionLog).filter(
        PredictionLog.prediction_type == "image_analysis"
    )
    if current_user.role != "clinician":
        patient = db.query(Patient).filter(Patient.user_id == current_user.id).first()
        if not patient:
            return []
        query = query.filter(PredictionLog.patient_id == patient.id)

    return query.order_by(PredictionLog.created_at.desc()).limit(50).all()
