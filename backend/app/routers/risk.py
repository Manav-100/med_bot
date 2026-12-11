from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.core import Patient, PredictionLog, User
from app.schemas.risk import (
    MultiDiseaseRiskRequest,
    MultiDiseaseRiskResponse,
    PredictionLogOut,
)
from app.services.risk_service import get_model_metrics, predict_multi_disease_risk
from app.services.security import get_current_user

router = APIRouter(prefix="/api/risk", tags=["Disease Risk Prediction (ML)"])


@router.post("/predict", response_model=MultiDiseaseRiskResponse)
def predict_risk(
    payload: MultiDiseaseRiskRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if payload.patient_id is not None:
        patient = db.query(Patient).filter(Patient.id == payload.patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        if current_user.role != "clinician" and patient.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to log predictions for this patient",
            )

    input_features = payload.model_dump(exclude={"patient_id"})
    try:
        result = predict_multi_disease_risk(input_features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    summary_label = (
        f"Highest Risk: {result['highest_risk_condition']} "
        f"({result['risk_profile'][0]['risk_tier']})"
    )

    log_entry = PredictionLog(
        patient_id=payload.patient_id,
        prediction_type="disease_risk",
        model_used="BRFSS Multi-Disease Suite (5 models)",
        input_summary={
            "inputs": input_features,
            "scores": {
                item["disease_key"]: item["risk_score"]
                for item in result["risk_profile"]
            },
        },
        predicted_label=summary_label,
        confidence_score=result["highest_risk_score"],
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return MultiDiseaseRiskResponse(
        prediction_id=log_entry.id,
        patient_id=payload.patient_id,
        **result,
    )


@router.get("/models/comparison")
def model_comparison(current_user: User = Depends(get_current_user)):
    try:
        return get_model_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/history", response_model=List[PredictionLogOut])
def risk_prediction_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(PredictionLog).filter(
        PredictionLog.prediction_type == "disease_risk"
    )
    if current_user.role != "clinician":
        patient = db.query(Patient).filter(Patient.user_id == current_user.id).first()
        if not patient:
            return []
        query = query.filter(PredictionLog.patient_id == patient.id)

    return query.order_by(PredictionLog.created_at.desc()).limit(50).all()
