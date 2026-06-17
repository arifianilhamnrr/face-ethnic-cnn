"""
Gradio Web App: Klasifikasi Etnis dari Citra Wajah (CNN)
- Upload foto atau deteksi realtime via webcam
- Deteksi wajah otomatis (OpenCV Haar)
- Inference PyTorch + probabilitas per kelas

Jalankan:
    python app/gradio_app.py
    python app/gradio_app.py --port 7860
"""

from __future__ import annotations

import base64
import io
import os
import sys
import argparse
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import (
    load_model_and_meta,
    predict_ethnicity,
    format_results_for_ui,
    create_dummy_checkpoint,
    DEFAULT_CLASS_NAMES,
)

FA_HEAD = """
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/4.7.0/css/font-awesome.min.css">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap" rel="stylesheet">
"""

START_LIVE_WEBCAM_JS = """
() => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const rootId = 'live-cam-feed';

  const clickEl = (el) => {
    if (!el) return false;
    el.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    el.click();
    el.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }));
    return true;
  };

  const isStreaming = (root) => {
    const video = root.querySelector('video');
    const track = video?.srcObject?.getVideoTracks?.()?.[0];
    const liveTrack = track && track.readyState === 'live';
    const recording = !!root.querySelector('[title="stop recording"]');
    return liveTrack && recording;
  };

  async function tryStart() {
    const root = document.getElementById(rootId);
    if (!root) return false;
    if (isStreaming(root)) return true;

    clickEl(root.querySelector('button.svelte-1dqolfz'));
    clickEl(root.querySelector('[title="grant webcam access"]'));
    await sleep(600);

    const startRec =
      root.querySelector('[title="start recording"]')?.closest('.icon-with-text') ||
      root.querySelector('[title="start recording"]');
    if (startRec) {
      clickEl(startRec);
      await sleep(400);
    }

    return isStreaming(root) || !!root.querySelector('[title="stop recording"]');
  }

  (async () => {
    for (let i = 0; i < 60; i++) {
      const root = document.getElementById(rootId);
      if (root && isStreaming(root)) break;
      if (await tryStart()) break;
      await sleep(300);
    }
  })();
}
"""

CUSTOM_CSS = """
:root {
    --primary: #b91c1c;
    --primary-dark: #7f1d1d;
    --surface: #ffffff;
    --bg: #f1f5f9;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --card-shadow: 0 4px 24px rgba(15, 23, 42, 0.08);
    --page-pad: clamp(12px, 2vw, 24px);
}
html, body {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    overflow-x: hidden !important;
}
#root, .gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: var(--page-pad) !important;
    box-sizing: border-box !important;
}
.gradio-container {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    background: var(--bg) !important;
}
.gradio-container .main,
.gradio-container .contain,
.gradio-container .wrap,
.gradio-container .column,
.gradio-container .row,
.gradio-container .tabs,
.gradio-container .tabitem,
.gradio-container .form,
.gradio-container .block {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}
.gradio-container .row {
    gap: 16px !important;
    flex-wrap: wrap !important;
}
.gradio-container .column {
    min-width: 0 !important;
    flex: 1 1 320px !important;
}
.gradio-container footer {
    max-width: 100% !important;
}
.app-header {
    background: linear-gradient(135deg, var(--primary-dark) 0%, var(--primary) 55%, #dc2626 100%);
    border-radius: 16px;
    padding: 28px 32px;
    color: #fff;
    margin-bottom: 20px;
    box-shadow: var(--card-shadow);
}
.app-header h1 {
    margin: 0 0 8px;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.app-header h1 .fa { margin-right: 10px; opacity: 0.95; }
.app-header .subtitle { margin: 0; opacity: 0.92; font-size: 1rem; }
.app-header .domain {
    margin: 10px 0 0;
    font-size: 0.85rem;
    opacity: 0.8;
}
.app-header .domain .fa { margin-right: 6px; }
.ethics-box {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 18px;
    color: #78350f;
    font-size: 0.92rem;
    line-height: 1.55;
}
.ethics-box strong { color: #92400e; }
.ethics-box .fa { color: #d97706; margin-right: 8px; }
.section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text);
    margin: 0 0 12px;
}
.section-title .fa {
    color: var(--primary);
    margin-right: 8px;
    width: 18px;
    text-align: center;
}
.panel-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 4px 4px 8px;
    box-shadow: var(--card-shadow);
}
.result-card {
    background: linear-gradient(180deg, #f8fafc 0%, #fff 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    line-height: 1.6;
}
.result-card, .result-card h3, .result-card p, .result-card div, .result-card span {
    color: #0f172a !important;
}
.result-card h3 {
    margin: 0 0 12px;
    font-size: 1.2rem;
}
.result-card h3 .fa { color: var(--primary); margin-right: 8px; }
.result-meta {
    display: grid;
    gap: 8px;
    font-size: 0.95rem;
    color: var(--muted);
}
.result-meta span { color: var(--text); font-weight: 600; }
.status-ok { color: #15803d !important; }
.status-warn { color: #b45309 !important; }
.status-err { color: #b91c1c !important; }
.hint-list {
    font-size: 0.9rem;
    color: #1e293b !important;
    line-height: 1.7;
    margin: 10px 0 0;
    padding: 14px 16px;
    list-style: none;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}
.hint-list li {
    margin-bottom: 8px;
    color: #1e293b !important;
}
.hint-list li:last-child { margin-bottom: 0; }
.hint-list li b {
    color: #0f172a !important;
    font-weight: 700;
}
.hint-list .fa {
    color: var(--primary) !important;
    margin-right: 8px;
    width: 14px;
}
.app-footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.82rem;
    margin-top: 8px;
    padding: 12px;
}
.app-footer .fa { margin: 0 4px; color: #94a3b8; }
button.primary-btn .fa { margin-right: 6px; }
.tabs-wrap { margin-top: 4px; }
.live-badge {
    display: inline-block;
    background: #fef2f2;
    color: var(--primary);
    border: 1px solid #fecaca;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 10px;
}
.live-badge .fa { margin-right: 6px; animation: pulse 1.5s infinite; }
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
.tool-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0 12px; }
.tool-row button { min-width: 130px; }
#live-cam-feed, #upload-cam-feed {
    border-radius: 12px;
    overflow: hidden;
}
#live-cam-feed [title="capture photo"] {
    display: none !important;
}
#live-cam-feed:fullscreen, #upload-cam-feed:fullscreen {
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    background: #000;
    padding: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
}
#live-cam-feed:fullscreen video,
#live-cam-feed:fullscreen img,
#upload-cam-feed:fullscreen video,
#upload-cam-feed:fullscreen img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    max-height: 100vh !important;
}
"""


def _resolve_model_path() -> str:
    env = os.environ.get("ETHNIC_CNN_MODEL")
    if env and os.path.isfile(env):
        return env
    for candidate in [
        ROOT / "checkpoints" / "imsfd_ethnic.pth",
        ROOT / "checkpoints" / "hybrid_model.pth",
        ROOT / "checkpoints" / "imsfd_gender.pth",
        ROOT / "checkpoints" / "best_model.pth",
        ROOT / "checkpoints" / "demo_dummy_model.pth",
    ]:
        if candidate.is_file():
            return str(candidate)
    return str(ROOT / "checkpoints" / "demo_dummy_model.pth")


MODEL_PATH = _resolve_model_path()
MODEL_NAME = "resnet18"

MODEL = None
CLASS_NAMES: list[str] = list(DEFAULT_CLASS_NAMES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

APP_THEME = gr.themes.Soft(
    primary_hue="red",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("DM Sans"), "system-ui", "sans-serif"],
)


def ensure_demo_model() -> None:
    global MODEL, CLASS_NAMES

    ckpt_path = Path(MODEL_PATH)
    if not ckpt_path.exists():
        print("[gradio] No trained model found. Creating a dummy checkpoint for demo...")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        create_dummy_checkpoint(
            num_classes=len(DEFAULT_CLASS_NAMES),
            model_name=MODEL_NAME,
            save_path=str(ckpt_path),
            seed=123,
        )

    MODEL, CLASS_NAMES = load_model_and_meta(
        checkpoint_path=str(ckpt_path) if ckpt_path.exists() else None,
        model_name=MODEL_NAME,
        num_classes=len(DEFAULT_CLASS_NAMES),
        device=DEVICE,
    )
    print(f"[gradio] Model ready on {DEVICE}. Classes: {CLASS_NAMES}")


def _to_pil(image) -> Image.Image | None:
    if image is None:
        return None

    if isinstance(image, dict):
        image = image.get("path") or image.get("image") or image.get("url")

    if isinstance(image, (str, Path)):
        text = str(image)
        if text.startswith("data:image"):
            _, payload = text.split(",", 1)
            return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        path = Path(text)
        if not path.is_file():
            return None
        return Image.open(path).convert("RGB")

    if isinstance(image, np.ndarray):
        arr = image.astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return Image.fromarray(arr)

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    return None


def _classes_label() -> str:
    return " / ".join(CLASS_NAMES)


def _build_summary_html(ui: dict) -> str:
    face_ok = ui["face_detected"]
    status_class = "status-ok" if face_ok else "status-warn"
    status_icon = "fa-check-circle" if face_ok else "fa-exclamation-triangle"
    status_text = (
        "Wajah terdeteksi"
        if face_ok
        else "Wajah tidak terdeteksi (crop seluruh gambar)"
    )
    pred_name = ui["prediction"].split(" (")[0] if " (" in ui["prediction"] else ui["prediction"]

    return f"""
<div class="result-card">
  <h3><i class="fa fa-crosshairs"></i> Prediksi: <span>{pred_name}</span></h3>
  <div class="result-meta">
    <div><i class="fa fa-percent"></i> Confidence: <span>{ui['confidence']*100:.1f}%</span></div>
    <div><i class="fa fa-clock-o"></i> Inferensi: <span>{ui['inference_ms']} ms</span></div>
    <div><i class="fa {status_icon} {status_class}"></i> Status: <span class="{status_class}">{status_text}</span></div>
  </div>
</div>
"""


def _status_html(message: str, status: str = "warning") -> str:
    icon = "fa-info-circle" if status == "warning" else "fa-times-circle"
    cls = "status-warn" if status == "warning" else "status-err"
    return f"""
<div class="result-card">
  <p class="{cls}"><i class="fa {icon}"></i> {message}</p>
</div>
"""


def _empty_response(message: str, status: str = "warning"):
    return _status_html(message, status), None, None, "", ""


def _empty_realtime(frame, message: str, status: str = "warning"):
    """Selalu 6 nilai: frame, summary, label, crop, top, meta."""
    return (
        frame,
        _status_html(message, status),
        {},
        None,
        "",
        "",
    )


def annotate_frame(frame: np.ndarray, top_class: str, confidence: float, face_detected: bool) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    bar_h = min(72, max(56, h // 8))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    label = f"{top_class}  {confidence * 100:.1f}%"
    status = "Wajah OK" if face_detected else "Tanpa deteksi wajah"
    cv2.putText(out, label, (14, h - bar_h // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, status, (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)

    bar_w = int((w - 28) * confidence)
    cv2.rectangle(out, (14, h - bar_h + 10), (w - 14, h - bar_h + 18), (51, 65, 85), -1)
    cv2.rectangle(out, (14, h - bar_h + 10), (14 + bar_w, h - bar_h + 18), (185, 28, 28), -1)
    return out


def classify_static(image):
    pil = _to_pil(image)
    if pil is None:
        return _empty_response("Upload foto atau ambil snapshot dari kamera terlebih dahulu.")

    try:
        result = predict_ethnicity(
            pil_image=pil,
            model=MODEL,
            class_names=CLASS_NAMES,
            device=DEVICE,
        )
        ui = format_results_for_ui(result)
        probs = {k: v / 100.0 for k, v in ui["probabilities"].items()}
        meta = (
            f"Deteksi: {'Ya' if ui['face_detected'] else 'Tidak'} | "
            f"{ui['inference_ms']} ms | Kelas: {_classes_label()}"
        )
        return (
            _build_summary_html(ui),
            probs,
            ui["face_crop"],
            ui["prediction"].split(" (")[0],
            meta,
        )
    except Exception as e:
        return _empty_response(f"Error inferensi: {e}", status="error")


def _to_numpy_rgb(image) -> np.ndarray | None:
    pil = _to_pil(image)
    if pil is None:
        return None
    return np.array(pil, dtype=np.uint8)


def classify_realtime(frame):
    if frame is None:
        return _empty_realtime(None, "Menunggu feed kamera… izinkan akses webcam jika diminta browser.")

    arr = _to_numpy_rgb(frame)
    if arr is None:
        return _empty_realtime(None, "Frame kamera tidak valid.")

    try:
        result = predict_ethnicity(
            pil_image=Image.fromarray(arr),
            model=MODEL,
            class_names=CLASS_NAMES,
            device=DEVICE,
        )
        ui = format_results_for_ui(result)
        top_name = result["top_class"]
        annotated = annotate_frame(
            arr,
            top_name,
            result["top_confidence"],
            ui["face_detected"],
        )
        probs = {k: v / 100.0 for k, v in ui["probabilities"].items()}
        meta = (
            f"Live | Deteksi: {'Ya' if ui['face_detected'] else 'Tidak'} | "
            f"{ui['inference_ms']} ms"
        )
        return (
            annotated,
            _build_summary_html(ui),
            probs,
            ui["face_crop"],
            top_name,
            meta,
        )
    except Exception as e:
        return _empty_realtime(None, f"Error inferensi: {e}", status="error")


def build_interface():
    classes_text = _classes_label()

    with gr.Blocks(
        title="Klasifikasi Etnis Indonesia | CNN",
        fill_width=True,
    ) as demo:
        gr.HTML(f"""
        <div class="app-header">
            <h1><i class="fa fa-user-circle"></i> Klasifikasi Etnis Indonesia dari Citra Wajah</h1>
            <p class="subtitle">
                <i class="fa fa-database"></i> CNN Research Demo
                &nbsp;&middot;&nbsp;
                <i class="fa fa-tags"></i> Kelas model: <b id="class-list">{classes_text}</b>
            </p>
            <p class="domain"><i class="fa fa-globe"></i> cnn.arnr.dev</p>
        </div>
        """)

        gr.HTML("""
        <div class="ethics-box">
            <strong><i class="fa fa-shield"></i> Peringatan Etika &amp; Penelitian</strong><br>
            Proyek ini hanya untuk riset dan kuliah. Hasil prediksi bersifat eksperimental.
            Jangan digunakan untuk identifikasi individu, diskriminasi, surveillance, atau keputusan yang merugikan orang.
        </div>
        """)

        with gr.Tabs(elem_classes=["tabs-wrap"]):
            with gr.TabItem("Upload Foto") as upload_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML('<p class="section-title"><i class="fa fa-upload"></i> Input Gambar</p>')
                        input_img = gr.Image(
                            label="Upload atau snapshot kamera",
                            type="pil",
                            sources=["upload", "webcam"],
                            height=360,
                            elem_id="upload-cam-feed",
                            buttons=["fullscreen", "download"],
                        )
                        with gr.Row(elem_classes=["tool-row"]):
                            predict_btn = gr.Button(
                                "Klasifikasikan",
                                variant="primary",
                                elem_classes=["primary-btn"],
                            )
                            upload_fs_btn = gr.Button("Fullscreen", variant="secondary")
                            clear_btn = gr.Button("Reset", variant="secondary")
                        gr.HTML("""
                        <ul class="hint-list">
                            <li><i class="fa fa-lightbulb-o"></i> Gunakan wajah frontal &amp; pencahayaan cukup.</li>
                            <li><i class="fa fa-crop"></i> Wajah otomatis di-crop sebelum inferensi.</li>
                            <li><i class="fa fa-hand-pointer-o"></i> Klik <b>Klasifikasikan</b> setelah memilih gambar.</li>
                        </ul>
                        """)

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML('<p class="section-title"><i class="fa fa-bar-chart"></i> Hasil Klasifikasi</p>')
                        output_summary = gr.HTML(
                            value='<div class="result-card"><p><i class="fa fa-info-circle"></i> Upload foto lalu klik <b>Klasifikasikan</b> — hasil muncul di sini.</p></div>'
                        )
                        output_label = gr.Label(
                            label=f"Probabilitas ({_classes_label()})",
                            num_top_classes=max(len(CLASS_NAMES), 3),
                        )
                        output_crop = gr.Image(label="Wajah yang diproses", type="pil", height=200)
                        with gr.Row():
                            output_top = gr.Textbox(label="Prediksi utama", interactive=False)
                            output_meta = gr.Textbox(label="Status", interactive=False)

                classify_outputs = [
                    output_summary,
                    output_label,
                    output_crop,
                    output_top,
                    output_meta,
                ]
                predict_btn.click(
                    classify_static,
                    inputs=[input_img],
                    outputs=classify_outputs,
                    show_progress="full",
                )
                input_img.upload(
                    classify_static,
                    inputs=[input_img],
                    outputs=classify_outputs,
                    show_progress="full",
                )
                input_img.change(
                    classify_static,
                    inputs=[input_img],
                    outputs=classify_outputs,
                    show_progress="minimal",
                )
                upload_fs_btn.click(
                    fn=None,
                    inputs=None,
                    outputs=None,
                    js="() => { const el = document.getElementById('upload-cam-feed'); if (!el) return; if (!document.fullscreenElement) el.requestFullscreen(); else document.exitFullscreen(); }",
                )
                clear_btn.click(
                    fn=lambda: (None, "", None, None, "", ""),
                    outputs=[input_img, output_summary, output_label, output_crop, output_top, output_meta],
                )

            with gr.TabItem(
                "Deteksi Realtime",
                elem_id="live-tab-panel",
                render_children=True,
            ) as live_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML("""
                        <p class="live-badge"><i class="fa fa-circle"></i> Mode Live — prediksi otomatis</p>
                        <p class="section-title"><i class="fa fa-video-camera"></i> Kamera Realtime</p>
                        """)
                        live_cam = gr.Image(
                            label="Kamera live + prediksi",
                            sources=["webcam"],
                            type="numpy",
                            streaming=True,
                            height=400,
                            elem_id="live-cam-feed",
                            buttons=["fullscreen"],
                            webcam_options=gr.WebcamOptions(
                                mirror=True,
                                constraints={"facingMode": "user", "width": 640, "height": 480},
                            ),
                        )
                        with gr.Row(elem_classes=["tool-row"]):
                            restart_live_btn = gr.Button(
                                "Mulai / Nyalakan Ulang Live",
                                variant="primary",
                                elem_classes=["primary-btn"],
                            )
                            live_fs_btn = gr.Button("Fullscreen", variant="secondary")
                        gr.HTML("""
                        <ul class="hint-list">
                            <li><i class="fa fa-play-circle"></i> Buka tab ini → izinkan webcam → live <b>mulai otomatis</b>.</li>
                            <li><i class="fa fa-ban"></i> <b>Tidak perlu upload</b> atau klik ikon foto — prediksi jalan sendiri.</li>
                            <li><i class="fa fa-hand-pointer-o"></i> Jika belum jalan, klik <b>Mulai / Nyalakan Ulang Live</b>.</li>
                        </ul>
                        """)

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML('<p class="section-title"><i class="fa fa-line-chart"></i> Hasil Live</p>')
                        live_summary = gr.HTML(
                            value='<div class="result-card"><p><i class="fa fa-info-circle"></i> Menunggu feed kamera… hasil prediksi muncul otomatis di sini.</p></div>'
                        )
                        live_label = gr.Label(
                            label=f"Probabilitas live ({_classes_label()})",
                            num_top_classes=max(len(CLASS_NAMES), 3),
                        )
                        live_crop = gr.Image(label="Crop wajah terakhir", type="pil", height=200)
                        with gr.Row():
                            live_top = gr.Textbox(label="Prediksi utama", interactive=False)
                            live_meta = gr.Textbox(label="Status live", interactive=False)

                live_outputs = [
                    live_cam,
                    live_summary,
                    live_label,
                    live_crop,
                    live_top,
                    live_meta,
                ]

                live_tab.select(fn=None, js=START_LIVE_WEBCAM_JS)
                restart_live_btn.click(fn=None, js=START_LIVE_WEBCAM_JS)
                live_fs_btn.click(
                    fn=None,
                    inputs=None,
                    outputs=None,
                    js="() => { const el = document.getElementById('live-cam-feed'); if (!el) return; if (!document.fullscreenElement) el.requestFullscreen(); else document.exitFullscreen(); }",
                )

                stream_every = 0.6 if DEVICE.type == "cpu" else 0.2
                live_cam.stream(
                    classify_realtime,
                    inputs=[live_cam],
                    outputs=live_outputs,
                    time_limit=300,
                    stream_every=stream_every,
                    show_progress="hidden",
                    concurrency_limit=4 if DEVICE.type == "cpu" else 12,
                )

        gr.HTML("""
        <div class="app-footer">
            <i class="fa fa-flask"></i> Riset &amp; Kuliah
            <i class="fa fa-circle" style="font-size:4px;vertical-align:middle;"></i>
            PyTorch + Gradio + Cloudflare
            <i class="fa fa-circle" style="font-size:4px;vertical-align:middle;"></i>
            2026
        </div>
        """)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("=" * 60)
    print("Starting Ethnic Face CNN Web Demo")
    print(f"   Device: {DEVICE}")
    print(f"   Model path: {MODEL_PATH}")
    print("=" * 60)

    ensure_demo_model()

    demo = build_interface()
    demo.queue(default_concurrency_limit=8)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
        head=FA_HEAD,
        theme=APP_THEME,
    )