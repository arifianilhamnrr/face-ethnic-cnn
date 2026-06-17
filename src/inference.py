"""
Inference pipeline for ethnicity classification.
Includes:
- MediaPipe face detection + cropping (with margin)
- Model loading (supports custom checkpoint)
- Preprocessing
- Prediction with probabilities
- Dummy model creation for demo / pipeline testing
"""

import os
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import cv2

from src.model import get_model
from src.utils import pil_to_cv2, cv2_to_pil, preprocess_for_model, IMG_SIZE

# Default class names for this project: 5 Etnis Indonesia (Telkom University dataset)
# Dataset: https://drive.google.com/drive/folders/1OxiaKOde7rnrPJi8OS1cH8ZP8aukChHu
# Classes sesuai riset Telkom University (Banjar, Bugis, Jawa, Melayu, Sunda)
DEFAULT_CLASS_NAMES = ["Banjar", "Bugis", "Jawa", "Melayu", "Sunda"]

# Load Haar cascade (always available with opencv-python)
# Falls back gracefully if the xml is missing (rare).
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not os.path.exists(HAAR_PATH):
    # Try common alternative locations
    HAAR_PATH = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(HAAR_PATH) if os.path.exists(HAAR_PATH) else None

if FACE_CASCADE is None or FACE_CASCADE.empty():
    print("[inference] WARNING: Haar cascade not found. Face detection will use center-crop fallback.")
    FACE_CASCADE = None


def create_dummy_checkpoint(
    num_classes: int = 5,
    model_name: str = "resnet18",
    save_path: Optional[str] = None,
    seed: int = 42,
) -> str:
    """
    Create and optionally save a dummy (randomly initialized) model checkpoint.
    Useful for testing the full pipeline + Gradio app immediately.
    """
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = get_model(model_name=model_name, num_classes=num_classes, pretrained=False, device=device)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "num_classes": num_classes,
            "class_names": DEFAULT_CLASS_NAMES[:num_classes],
        }, save_path)
        print(f"Dummy checkpoint saved to: {save_path}")
    return save_path


def load_model_and_meta(
    checkpoint_path: Optional[str] = None,
    model_name: str = "resnet18",
    num_classes: int = 5,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, List[str]]:
    """
    Load a trained checkpoint or fall back to a randomly initialized model.
    Returns (model, class_names)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path and os.path.isfile(checkpoint_path):
        print(f"[inference] Loading checkpoint from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model_name_ckpt = ckpt.get("model_name", model_name)
        num_classes_ckpt = ckpt.get("num_classes", num_classes)
        class_names = ckpt.get("class_names", DEFAULT_CLASS_NAMES[:num_classes_ckpt])

        model = get_model(
            model_name=model_name_ckpt,
            num_classes=num_classes_ckpt,
            pretrained=False,
            device=device,
        )
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
        model.eval()
        return model, class_names
    else:
        print("[inference] No valid checkpoint found. Using randomly initialized model (DEMO MODE).")
        model = get_model(model_name=model_name, num_classes=num_classes, pretrained=False, device=device)
        return model, DEFAULT_CLASS_NAMES[:num_classes]


def detect_and_crop_face(
    pil_image: Image.Image,
    margin: float = 0.30,
) -> Tuple[Image.Image, Dict]:
    """
    Detect face using OpenCV Haar cascade (reliable, no extra deps) and return cropped region.
    Falls back to center square crop of the image if no face found.
    Returns (cropped_pil, info_dict)
    """
    img_cv = pil_to_cv2(pil_image)
    h, w = img_cv.shape[:2]
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    faces = []
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

    if len(faces) == 0:
        # Fallback: center square crop (good enough for many portrait photos)
        side = int(min(h, w) * 0.85)
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        face_crop = img_cv[y1:y2, x1:x2]
        info = {"face_detected": False, "confidence": 0.0, "bbox": (x1, y1, x2, y2), "method": "center_crop_fallback"}
        return cv2_to_pil(face_crop), info

    # Pick largest face
    faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
    x, y, bw, bh = faces[0]

    # Add margin and make roughly square
    side = int(max(bw, bh) * (1 + margin))
    cx = x + bw // 2
    cy = y + bh // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)

    face_crop = img_cv[y1:y2, x1:x2]
    if face_crop.size == 0:
        # extreme edge case
        face_crop = img_cv

    cropped_pil = cv2_to_pil(face_crop)
    info = {
        "face_detected": True,
        "confidence": 0.85,   # Haar doesn't give calibrated confidence
        "bbox": (x1, y1, x2, y2),
        "method": "haar_cascade",
    }
    return cropped_pil, info


def predict_ethnicity(
    pil_image: Image.Image,
    model: torch.nn.Module,
    class_names: List[str],
    device: Optional[torch.device] = None,
    return_top_k: int = 3,
) -> Dict:
    """
    Full prediction pipeline.
    Returns dict with:
      - top_class, top_confidence
      - all_probs: list of {class, prob}
      - face_crop: PIL (the input to the model)
      - face_info
      - inference_time_ms
    """
    import time
    if device is None:
        device = next(model.parameters()).device

    start = time.time()

    # 1. Face detection + crop
    face_crop, face_info = detect_and_crop_face(pil_image)

    # 2. Preprocess
    input_tensor = preprocess_for_model(face_crop).to(device)

    # 3. Inference
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    elapsed = (time.time() - start) * 1000

    # Build results
    prob_list = [
        {"class": cls, "prob": float(p)}
        for cls, p in zip(class_names, probs)
    ]
    prob_list.sort(key=lambda x: x["prob"], reverse=True)

    top = prob_list[0]

    result = {
        "top_class": top["class"],
        "top_confidence": top["prob"],
        "all_probs": prob_list[:return_top_k],
        "full_probs": prob_list,
        "face_crop": face_crop,
        "face_info": face_info,
        "inference_time_ms": round(elapsed, 1),
        "num_classes": len(class_names),
    }
    return result


def format_results_for_ui(result: Dict) -> Dict:
    """Prepare friendly output for Gradio."""
    top_label = f"{result['top_class']} ({result['top_confidence']*100:.1f}%)"
    prob_dict = {item["class"]: round(item["prob"] * 100, 2) for item in result["full_probs"]}

    return {
        "prediction": top_label,
        "confidence": result["top_confidence"],
        "probabilities": prob_dict,
        "face_detected": result["face_info"].get("face_detected", False),
        "inference_ms": result["inference_time_ms"],
        "face_crop": result["face_crop"],  # for display
    }
