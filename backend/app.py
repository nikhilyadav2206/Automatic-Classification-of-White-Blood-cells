
import io, base64, time, sys
from pathlib import Path
from typing import Optional
import torch
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(str(Path(__file__).parent.parent / "model"))
from hemavision_model import (
    HemaVisionModel, NUM_CLASSES, WBC_CLASSES, assess_risk, PENALTY_MATRIX
)

app = FastAPI(title="HemaVision API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
MODEL_PATH = Path(__file__).parent.parent / "checkpoints" / "best_model.pth"


FORCED_CLASS_ORDER = [
    "Neutrophil",       # 0
    "Lymphocyte",       # 1
    "Monocyte",         # 2
    "Eosinophil",       # 3
    "Basophil",         # 4
    "Blast_Malignant",  # 5  CRITICAL
]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model():
    global MODEL
    m = HemaVisionModel(NUM_CLASSES, pretrained=False).to(DEVICE)
    m.register_gradcam_hooks()
    if MODEL_PATH.exists():
        try:
            ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        except TypeError:
            ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
        m.load_state_dict(ckpt["state"])
        print(f"[HemaVision] Loaded: {MODEL_PATH}")
        print(f"[HemaVision] Class order: {FORCED_CLASS_ORDER}")
    else:
        print("[HemaVision] WARNING: No checkpoint. Demo mode.")
    m.eval()
    MODEL = m


@app.on_event("startup")
def on_startup():
    load_model()


def gradcam_overlay(img_np: np.ndarray, cam: np.ndarray) -> str:
    h, w = img_np.shape[:2]
    cam_r = cv2.resize(cam, (w, h))
    hm = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    ov = (0.5 * img_np + 0.5 * hm).astype(np.uint8)
    _, buf = cv2.imencode(".png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode()


class ClassResult(BaseModel):
    class_name: str
    class_idx: int
    confidence: float
    risk_level: str
    urgency: str
    advisory: str
    all_probs: dict
    gradcam_base64: Optional[str] = None
    inference_time_ms: float


@app.get("/")
def root():
    return {"message": "HemaVision API running", "version": "1.0.0"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "classes": FORCED_CLASS_ORDER,
    }


@app.post("/classify", response_model=ClassResult)
async def classify(
    file: UploadFile = File(...),
    generate_gradcam: bool = True,
):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        pil = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    img_np = np.array(pil)
    t0 = time.time()
    tensor = TRANSFORM(pil).unsqueeze(0).to(DEVICE)

    with torch.set_grad_enabled(generate_gradcam):
        logits = MODEL(tensor)

    probs    = torch.softmax(logits, dim=1).squeeze(0)
    pred_idx = probs.argmax().item()
    conf     = probs[pred_idx].item()
    ms       = (time.time() - t0) * 1000

    # THE KEY FIX: decode using FORCED_CLASS_ORDER not WBC_CLASSES
    predicted_class_name = FORCED_CLASS_ORDER[pred_idx]

    # Folder name "Blast_Malignant" vs WBC_CLASSES "Blast/Malignant"
    blast_names = {"Blast_Malignant", "Blast/Malignant"}
    risk_idx = 5 if predicted_class_name in blast_names else pred_idx

    gcam = None
    if generate_gradcam:
        try:
            gcam = gradcam_overlay(img_np, MODEL.get_gradcam(logits, pred_idx))
        except Exception as e:
            print(f"[GradCAM] Warning: {e}")

    risk = assess_risk(risk_idx, conf)
    all_probs = {
        FORCED_CLASS_ORDER[i]: round(probs[i].item() * 100, 2)
        for i in range(NUM_CLASSES)
    }

    return ClassResult(
        class_name=predicted_class_name,
        class_idx=pred_idx,
        confidence=round(conf * 100, 2),
        risk_level=risk["risk_level"],
        urgency=risk["urgency"],
        advisory=risk["advisory"],
        all_probs=all_probs,
        gradcam_base64=gcam,
        inference_time_ms=round(ms, 2),
    )


@app.get("/penalty_matrix")
def penalty_matrix():
    return {"penalty_matrix": {
        WBC_CLASSES[i]: {
            WBC_CLASSES[j]: float(PENALTY_MATRIX[i][j].item())
            for j in range(NUM_CLASSES)
        }
        for i in range(NUM_CLASSES)
    }}


@app.get("/class_order")
def class_order():
    """Debug: verify class index mapping at inference time."""
    return {
        "class_order": {i: c for i, c in enumerate(FORCED_CLASS_ORDER)},
        "note": "Must match training order"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
