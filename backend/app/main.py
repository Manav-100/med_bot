from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.database import Base, engine
from app.models import core  # noqa: F401 - registers ORM tables
from app.routers import auth, patients, risk, imaging

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="MediCore AI API",
    version="1.0.0",
    description="Informational AI Healthcare Platform — Not for clinical diagnosis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(patients.router)
app.include_router(risk.router)
app.include_router(imaging.router)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "MediCore AI",
        "disclaimer": "All AI outputs are informational/experimental and not medical advice.",
    }
