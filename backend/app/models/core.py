from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from app.database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(String(50), default="patient")  # "patient" or "clinician"
    created_at = Column(DateTime, default=datetime.utcnow)

    patient_profile = relationship("Patient", back_populates="user", uselist=False)


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=True)
    full_name = Column(String(255), nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String(20), nullable=False)
    blood_group = Column(String(10), nullable=True)
    medical_history = Column(Text, default="")
    allergies = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="patient_profile")
    appointments = relationship("Appointment", back_populates="patient", cascade="all, delete")
    reports = relationship("MedicalReport", back_populates="patient", cascade="all, delete")
    predictions = relationship("PredictionLog", back_populates="patient", cascade="all, delete")


class Appointment(Base):
    __tablename__ = "appointments"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    doctor_name = Column(String(255), nullable=False)
    department = Column(String(100), nullable=False)
    scheduled_at = Column(DateTime, nullable=False)
    status = Column(String(50), default="booked")  # booked, completed, cancelled
    notes = Column(Text, default="")

    patient = relationship("Patient", back_populates="appointments")


class MedicalReport(Base):
    __tablename__ = "medical_reports"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    extracted_text = Column(Text, nullable=False)
    ai_summary = Column(Text, nullable=True)
    key_terms = Column(JSON, nullable=True)  # [{"term": "...", "explanation": "..."}]
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="reports")


class PredictionLog(Base):
    """Stores both Module 4 (CNN imaging) and Module 5 (ML risk) outputs for Module 7 analytics."""
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=True)
    prediction_type = Column(String(50), nullable=False)  # "disease_risk" or "image_analysis"
    model_used = Column(String(100), nullable=False)
    input_summary = Column(JSON, nullable=False)
    predicted_label = Column(String(100), nullable=False)
    confidence_score = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="predictions")