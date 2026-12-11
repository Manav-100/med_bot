import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "brfss_multidisease_models.joblib"
METRICS_PATH = ARTIFACTS_DIR / "brfss_multidisease_metrics.json"

GEN_HEALTH_MAP = {
    "Poor": 0,
    "Fair": 1,
    "Good": 2,
    "Very good": 3,
    "Excellent": 4,
}

DISCLAIMER = (
    "Informational and experimental ML risk profile based on CDC BRFSS survey data. "
    "Risk scores reflect class-balanced screening estimates, not clinical diagnoses."
)

_bundle_cache: Optional[Dict[str, Any]] = None
_metrics_cache: Optional[Dict[str, Any]] = None


def _age_to_bracket(age: int) -> int:
    if age < 25:
        return 0
    if age >= 80:
        return 12
    return (age - 25) // 5 + 1


def _load_bundle() -> Dict[str, Any]:
    global _bundle_cache
    if _bundle_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Multi-disease models not found. Run ml_pipelines/risk_prediction/train_brfss_multidisease.py first."
            )
        _bundle_cache = joblib.load(MODEL_PATH)
    return _bundle_cache


def get_model_metrics() -> Dict[str, Any]:
    global _metrics_cache
    if _metrics_cache is None:
        if not METRICS_PATH.exists():
            raise FileNotFoundError(
                "Metrics report not found. Run ml_pipelines/risk_prediction/train_brfss_multidisease.py first."
            )
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _metrics_cache = json.load(f)
    return _metrics_cache


def predict_multi_disease_risk(payload: Dict[str, Any]) -> Dict[str, Any]:
    bundle = _load_bundle()
    feature_order = bundle["feature_order"]
    models = bundle["models"]

    row = {
        "bmi": float(payload["bmi"]),
        "smoking": int(payload["smoking"]),
        "alcohol_drinking": int(payload["alcohol_drinking"]),
        "physical_health_days": float(payload["physical_health_days"]),
        "mental_health_days": float(payload["mental_health_days"]),
        "diff_walking": int(payload["diff_walking"]),
        "is_male": 1 if payload["sex"] == "Male" else 0,
        "age_bracket": _age_to_bracket(int(payload["age"])),
        "physical_activity": int(payload["physical_activity"]),
        "gen_health_score": GEN_HEALTH_MAP[payload["gen_health"]],
        "sleep_hours": float(payload["sleep_hours"]),
    }

    df = pd.DataFrame([row], columns=feature_order)
    risk_profile: List[Dict[str, Any]] = []

    for disease_key, entry in models.items():
        score = float(entry["model"].predict_proba(df)[0, 1])
        if score >= 0.65:
            tier = "High Risk"
        elif score >= 0.40:
            tier = "Moderate Risk"
        else:
            tier = "Low Risk"

        top_factors = dict(list(entry.get("feature_importances", {}).items())[:4])
        risk_profile.append(
            {
                "disease_key": disease_key,
                "disease_name": entry["display_name"],
                "model_used": entry["model_name"],
                "risk_score": round(score, 4),
                "risk_tier": tier,
                "predicted_positive": score >= 0.5,
                "top_model_factors": top_factors,
            }
        )

    # Rank highest risk condition first
    risk_profile.sort(key=lambda item: item["risk_score"], reverse=True)
    top = risk_profile[0]

    return {
        "highest_risk_condition": top["disease_name"],
        "highest_risk_score": top["risk_score"],
        "risk_profile": risk_profile,
        "disclaimer": DISCLAIMER,
    }
