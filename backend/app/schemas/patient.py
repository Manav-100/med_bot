from datetime import datetime
from typing import Optional, List, Literal, Any
from pydantic import BaseModel, ConfigDict, Field


# --- Auth Schemas ---
class UserRegister(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=255)
    role: Literal["patient", "clinician"] = "patient"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --- Appointment Schemas ---
class AppointmentCreate(BaseModel):
    doctor_name: str = Field(..., min_length=2, max_length=255)
    department: str = Field(..., min_length=2, max_length=100)
    scheduled_at: datetime
    notes: str = ""


class AppointmentStatusUpdate(BaseModel):
    status: Literal["booked", "completed", "cancelled"]


class AppointmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    doctor_name: str
    department: str
    scheduled_at: datetime
    status: str
    notes: str


# --- Report Summary Schema (populates once Module 2 is added) ---
class MedicalReportSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    filename: str
    ai_summary: Optional[str] = None
    key_terms: Optional[Any] = None
    uploaded_at: datetime


# --- Patient Schemas ---
class PatientCreate(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=255)
    age: int = Field(..., ge=0, le=130)
    gender: Literal["Male", "Female", "Other"]
    blood_group: Optional[str] = None
    medical_history: str = ""
    allergies: str = ""


class PatientUpdate(BaseModel):
    full_name: Optional[str] = None
    age: Optional[int] = Field(None, ge=0, le=130)
    gender: Optional[Literal["Male", "Female", "Other"]] = None
    blood_group: Optional[str] = None
    medical_history: Optional[str] = None
    allergies: Optional[str] = None


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: Optional[int]
    full_name: str
    age: int
    gender: str
    blood_group: Optional[str]
    medical_history: str
    allergies: str
    created_at: datetime


class PatientDetailOut(PatientOut):
    appointments: List[AppointmentOut] = []
    reports: List[MedicalReportSummaryOut] = []
