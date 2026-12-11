import io
import json
from pathlib import Path
from typing import Any, Dict, Optional
from PIL import Image, UnidentifiedImageError
import torch

from app.services.imaging_model import MedicalCNN, get_eval_transform

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "medmnist_cnn.pth"
METRICS_PATH = ARTIFACTS_DIR / "medmnist_cnn_metrics.json"

DISCLAIMER = (
    "Experimental deep learning image classification output trained on MedMNIST v2. "
    "For educational and informational use only — not a radiological diagnosis."
)

_model_cache: Optional[Dict[str, Any]] = None
_metrics_cache: Optional[Dict[str, Any]] = None


def _load_cnn_bundle() -> Dict[str, Any]:
    global _model_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained CNN checkpoint not found. Run ml_pipelines/medical_imaging/train_medmnist_cnn.py first."
            )
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model = MedicalCNN(num_classes=checkpoint["num_classes"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        _model_cache = {
            "model": model,
            "model_name": checkpoint["model_name"],
            "dataset_flag": checkpoint["dataset_flag"],
            "image_size": checkpoint["image_size"],
            "class_names": checkpoint["class_names"],
            "transform": get_eval_transform(checkpoint["image_size"]),
        }
    return _model_cache


def get_imaging_metrics() -> Dict[str, Any]:
    global _metrics_cache
    if _metrics_cache is None:
        if not METRICS_PATH.exists():
            raise FileNotFoundError(
                "CNN metrics file not found. Run ml_pipelines/medical_imaging/train_medmnist_cnn.py first."
            )
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _metrics_cache = json.load(f)
    return _metrics_cache


def analyze_medical_image(image_bytes: bytes) -> Dict[str, Any]:
    bundle = _load_cnn_bundle()

    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

    width, height = pil_image.size
    tensor = bundle["transform"](pil_image).unsqueeze(0)

    with torch.no_grad():
        logits = bundle["model"](tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    class_names = bundle["class_names"]
    ranked = sorted(
        [
            {"label": name, "probability": round(float(p), 4)}
            for name, p in zip(class_names, probs)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    top = ranked[0]
    return {
        "dataset_trained_on": bundle["dataset_flag"],
        "model_used": bundle["model_name"],
        "predicted_label": top["label"],
        "confidence_score": top["probability"],
        "class_probabilities": ranked,
        "image_dimensions": f"{width}x{height}",
        "disclaimer": DISCLAIMER,
    }
