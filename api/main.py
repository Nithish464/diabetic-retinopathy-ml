"""
FastAPI — Diabetic Retinopathy Detection API
Upload retinal image → Get severity prediction + Grad-CAM explanation
Run: uvicorn api.main:app --reload --port 8003
"""

import io
import json
import base64
import torch
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

MODELS_DIR = Path(__file__).parent.parent / "models"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = _metadata = None


def load_model():
    global _model, _metadata
    metadata_path = MODELS_DIR / "metadata.json"
    model_path    = MODELS_DIR / "best_model.pth"

    if not model_path.exists():
        logger.warning("Model not found! Run src/train.py first.")
        return

    with open(metadata_path) as f:
        _metadata = json.load(f)

    from model import get_model
    _model = get_model(num_classes=5, pretrained=False)
    _model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    _model = _model.to(DEVICE)
    _model.eval()
    logger.info(f"✅ Model loaded | Kappa: {_metadata.get('best_kappa', 'N/A')}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Diabetic Retinopathy Detection API",
    description="""
## 👁️ AI-Powered Retinopathy Screening

Upload a retinal fundus image → Get:
- **Severity classification** (5 classes)
- **Confidence score**
- **Grad-CAM heatmap** showing WHERE disease detected
- **Referral recommendation**

### Severity Scale
- 0: No DR (Normal)
- 1: Mild DR
- 2: Moderate DR → Refer to ophthalmologist
- 3: Severe DR → URGENT referral
- 4: Proliferative DR → EMERGENCY
    """,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Analyze retinal image for diabetic retinopathy.
    Returns severity, confidence, and Grad-CAM heatmap.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train.py first.")

    try:
        contents = await file.read()
        image    = Image.open(io.BytesIO(contents)).convert("RGB")
        img_np   = np.array(image)

        from preprocessing import preprocess_single_image, ben_graham_preprocessing
        import cv2, tempfile, os

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            image.save(tmp.name)
            tensor = preprocess_single_image(tmp.name).to(DEVICE)
        os.unlink(tmp.name)

        from gradcam import generate_explanation
        result = generate_explanation(_model, tensor, img_np, DEVICE)

        # Encode overlay as base64
        import cv2
        _, buffer = cv2.imencode(".jpg", cv2.cvtColor(result["gradcam_overlay"], cv2.COLOR_RGB2BGR))
        overlay_b64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "predicted_class":   result["predicted_class"],
            "predicted_label":   result["predicted_label"],
            "confidence":        result["confidence"],
            "probabilities":     result["probabilities"],
            "severity_color":    result["severity_color"],
            "requires_referral": result["requires_referral"],
            "urgency":           result["urgency"],
            "gradcam_image_b64": overlay_b64,
            "disclaimer":        "For educational purposes only. Not a medical device.",
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
