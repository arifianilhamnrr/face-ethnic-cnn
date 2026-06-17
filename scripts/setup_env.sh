#!/usr/bin/env bash
# Quick helper to activate env and install everything (run from project root)

set -e

echo "Activating venv at /root/.venv ..."
source /root/.venv/bin/activate

echo "Installing requirements..."
pip install -r requirements.txt

echo "Ensuring PyTorch CPU is present..."
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio --quiet

echo "Creating dummy model (optional)..."
python scripts/init_demo_model.py || true

echo "✅ Environment ready!"
echo "Run the web demo with: python app/gradio_app.py"
