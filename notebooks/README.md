# Notebooks

Tempatkan Jupyter notebooks di sini.

Contoh yang direkomendasikan:
- `01_data_preparation.ipynb` — eksplorasi dataset, distribusi kelas, visualisasi wajah per kelas, split train/val.
- `02_model_training.ipynb` — training loop interaktif, hyperparam tuning, logging metrics + confusion matrix.
- `03_evaluation_fairness.ipynb` — evaluasi per subgrup (gender/age jika metadata ada), bias analysis, Grad-CAM.
- `04_inference_demo.ipynb` — contoh load model + prediksi pada gambar baru.

Karena ini environment CLI, kamu bisa:
```bash
# Install jupyter jika mau
pip install jupyterlab

jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```
