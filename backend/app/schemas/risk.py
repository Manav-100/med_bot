from datetime import datetime
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class MultiDiseaseRiskRequest(BaseModel):
    patient_id: Optional[int] = Field(
        None, description="Optional patient ID to link this screening record"
    )
    age: int = Field(..., ge=18, le=120, examples=[58])
    sex: Literal["Male", "Female"] = Field(..., examples=["Male"])
    bmi: float = Field(..., ge=10.0, le=90.0, examples=[31.4])
    smoking: bool = Field(
        ..., description="Smoked at least 100 cigarettes in lifetime", examples=[True]
    )
    alcohol_drinking: bool = Field(
        ..., description="Heavy alcohol consumption", examples=[False]
    )
    physical_health_days: int = Field(
        ..., ge=0, le=30, description="Days of poor physical health in last 30 days", examples=[8]
    )
    mental_health_days: int = Field(
        ..., ge=0, le=30, description="Days of poor mental health in last 30 days", examples=[4]
    )
    diff_walking: bool = Field(
        ..., description="Serious difficulty walking or climbing stairs", examples=[True]
    )
    physical_activity: bool = Field(
        ..., description="Physical activity/exercise in past 30 days", examples=[False]
    )
    gen_health: Literal["Poor", "Fair", "Good", "Very good", "Excellent"] = Field(
        ..., examples=["Fair"]
    )
    sleep_hours: float = Field(..., ge=1.0, le=24.0, examples=[6.0])


class SingleDiseaseRisk(BaseModel):
    disease_key: str
    disease_name: str
    model_used: str
    risk_score: float
    risk_tier: Literal["Low Risk", "Moderate Risk", "High Risk"]
    predicted_positive: bool
    top_model_factors: Dict[str, float]


class MultiDiseaseRiskResponse(BaseModel):
    prediction_id: int
    patient_id: Optional[int]
    highest_risk_condition: str
    highest_risk_score: float
    risk_profile: List[SingleDiseaseRisk]
    disclaimer: str


class PredictionLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: Optional[int]
    prediction_type: str
    model_used: str
    input_summary: Dict
    predicted_label: str
    confidence_score: float
    created_at: datetime
