#!/usr/bin/env python3
"""
Helper: Generate a dummy model checkpoint so you can run the Gradio demo immediately.
Run:
    python scripts/init_demo_model.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import create_dummy_checkpoint

if __name__ == "__main__":
    out = ROOT / "checkpoints" / "demo_dummy_model.pth"
    create_dummy_checkpoint(
        num_classes=5,
        model_name="resnet18",
        save_path=str(out),
        seed=42,
    )
    print("Done. You can now run the web app:")
    print("  python app/gradio_app.py")
