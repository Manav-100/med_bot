from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict


class ClassProbability(BaseModel):
    label: str
    probability: float


class ImageAnalysisResponse(BaseModel):
    prediction_id: int
    patient_id: Optional[int]
    filename: str
    dataset_trained_on: str
    model_used: str
    predicted_label: str
    confidence_score: float
    class_probabilities: List[ClassProbability]
    disclaimer: str


class ImagePredictionLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: Optional[int]
    prediction_type: str
    model_used: str
    input_summary: Dict
    predicted_label: str
    confidence_score: float
    created_at: datetime
