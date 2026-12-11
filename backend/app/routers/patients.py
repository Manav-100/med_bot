from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.core import User, Patient, Appointment, MedicalReport
from app.schemas.patient import (
    PatientCreate,
    PatientUpdate,
    PatientOut,
    PatientDetailOut,
    AppointmentCreate,
    AppointmentStatusUpdate,
    AppointmentOut,
    MedicalReportSummaryOut,
)
from app.services.security import get_current_user

router = APIRouter(prefix="/api/patients", tags=["Patient Management"])


def _get_patient_or_404(patient_id: int, db: Session) -> Patient:
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient


def _enforce_access(patient: Patient, current_user: User) -> None:
    if current_user.role != "clinician" and patient.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this patient record",
        )


@router.post("/", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(
    payload: PatientCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    linked_user_id = None
    if current_user.role == "patient":
        existing_profile = (
            db.query(Patient).filter(Patient.user_id == current_user.id).first()
        )
        if existing_profile:
            raise HTTPException(
                status_code=400, detail="Patient profile already exists for this user"
            )
        linked_user_id = current_user.id

    patient = Patient(user_id=linked_user_id, **payload.model_dump())
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


@router.get("/", response_model=List[PatientOut])
def list_patients(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role == "clinician":
        return db.query(Patient).order_by(Patient.created_at.desc()).all()
    return db.query(Patient).filter(Patient.user_id == current_user.id).all()


@router.get("/{patient_id}", response_model=PatientDetailOut)
def get_patient(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)
    return patient


@router.put("/{patient_id}", response_model=PatientOut)
def update_patient(
    patient_id: int,
    payload: PatientUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(patient, field, value)

    db.commit()
    db.refresh(patient)
    return patient


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)
    db.delete(patient)
    db.commit()
    return None


# --- Appointments ---
@router.post(
    "/{patient_id}/appointments",
    response_model=AppointmentOut,
    status_code=status.HTTP_201_CREATED,
)
def book_appointment(
    patient_id: int,
    payload: AppointmentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)

    appointment = Appointment(
        patient_id=patient.id,
        doctor_name=payload.doctor_name,
        department=payload.department,
        scheduled_at=payload.scheduled_at,
        status="booked",
        notes=payload.notes,
    )
    db.add(appointment)
    db.commit()
    db.refresh(appointment)
    return appointment


@router.get("/{patient_id}/appointments", response_model=List[AppointmentOut])
def list_appointments(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)
    return (
        db.query(Appointment)
        .filter(Appointment.patient_id == patient.id)
        .order_by(Appointment.scheduled_at.asc())
        .all()
    )


@router.patch("/appointments/{appointment_id}/status", response_model=AppointmentOut)
def update_appointment_status(
    appointment_id: int,
    payload: AppointmentStatusUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    appointment = (
        db.query(Appointment).filter(Appointment.id == appointment_id).first()
    )
    if not appointment:
        raise HTTPException(status_code=404, detail="Appointment not found")

    _enforce_access(appointment.patient, current_user)
    appointment.status = payload.status
    db.commit()
    db.refresh(appointment)
    return appointment


# --- Patient Reports ---
@router.get("/{patient_id}/reports", response_model=List[MedicalReportSummaryOut])
def list_patient_reports(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = _get_patient_or_404(patient_id, db)
    _enforce_access(patient, current_user)
    return (
        db.query(MedicalReport)
        .filter(MedicalReport.patient_id == patient.id)
        .order_by(MedicalReport.uploaded_at.desc())
        .all()
    )
