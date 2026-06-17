# Klasifikasi Etnis Berdasarkan Citra Wajah Menggunakan CNN

Proyek penelitian untuk membangun model Convolutional Neural Network (CNN) yang mengklasifikasikan etnis/ras dari citra wajah manusia. Output utama adalah sebuah **aplikasi web interaktif** yang mendukung:
- Upload foto wajah
- Akses kamera live (webcam) langsung di browser
- Menampilkan prediksi kelas etnis + confidence score
- Visualisasi wajah yang terdeteksi

> **PERINGATAN PENTING (ETHICS & RESPONSIBILITY)**
> 
> Klasifikasi etnis/ras berdasarkan wajah adalah topik **sangat sensitif**. 
> - Manusia memiliki keragaman genetik dan penampilan yang kontinum, bukan kategori diskrit yang bersih.
> - Model ML cenderung bias terhadap data training, pencahayaan, pose, usia, gender, dan kualitas gambar.
> - Hasil prediksi **bukan** identitas biologis yang akurat atau definitif.
> - Penggunaan untuk surveillance, diskriminasi, atau tanpa informed consent sangat tidak direkomendasikan dan bisa melanggar hukum (GDPR, PDPA, UU PDP Indonesia, dll).
> - Untuk penelitian akademik: Dokumentasikan dataset secara transparan, ukur fairness metrics (demographic parity, equalized odds), audit bias, dan publikasikan limitation secara jujur.
> - Dataset publik seperti UTKFace menggunakan label "race" kasar (White/Black/Asian/Indian/Others) yang merupakan simplifikasi sosial.
> 
> **Gunakan proyek ini hanya untuk tujuan edukasi dan penelitian yang bertanggung jawab.**

## Fitur Saat Ini (MVP Web App)

- Gradio web interface modern.
- Dukungan upload gambar + webcam capture.
- Deteksi wajah otomatis menggunakan MediaPipe.
- Preprocessing standar (resize, normalize).
- Inference pipeline siap pakai (bisa pakai model dummy atau model trained milikmu).
- Output: Top prediction + probability bars untuk semua kelas.
- Info: Waktu inferensi, confidence.

## Struktur Proyek

```
face-ethnic-cnn/
├── README.md
├── requirements.txt
├── .gitignore
├── setup_env.sh          # script helper (opsional)
├── data/
│   ├── raw/              # letakkan dataset di sini (UTKFace, FairFace, custom, dll)
│   └── processed/
├── notebooks/
│   ├── 01_exploration.ipynb
│   └── 02_training.ipynb
├── src/
│   ├── model.py          # definisi arsitektur CNN
│   ├── dataset.py        # PyTorch Dataset + DataLoader
│   ├── train.py          # training script + metrics
│   ├── inference.py      # fungsi prediksi + face crop
│   └── utils.py
├── app/
│   └── gradio_app.py     # WEB APP UTAMA (jalankan ini!)
├── checkpoints/          # simpan .pth trained models
├── models/               # arsitektur atau export
└── scripts/
```

## Setup Environment (Linux)

1. Pastikan kamu berada di root project:
   ```bash
   cd /root/face-ethnic-cnn
   ```

2. Activate virtual environment:
   ```bash
   source /root/.venv/bin/activate
   ```

3. Install dependencies (sudah dilakukan):
   ```bash
   pip install -r requirements.txt
   ```

4. **Download & Siapkan Dataset Utama (5 Etnis Indonesia)** ⭐

   Dataset rekomendasi primer:
   - **Telkom University — 5 Etnis (Banjar, Bugis, Jawa, Melayu, Sunda)**
   - Link: https://drive.google.com/drive/folders/1OxiaKOde7rnrPJi8OS1cH8ZP8aukChHu

   Cara otomatis (sudah ada script):
   ```bash
   # Download (butuh gdown)
   python -m pip install gdown
   gdown --folder "https://drive.google.com/drive/folders/1OxiaKOde7rnrPJi8OS1cH8ZP8aukChHu" -O data/raw/indonesian_ethnic

   # Siapkan split train/val + struktur processed
   python scripts/prepare_indonesian_ethnic_dataset.py \
       --raw_dir data/raw/indonesian_ethnic \
       --processed_dir data/processed \
       --val_split 0.2
   ```

   Struktur akhir yang diharapkan:
   ```
   data/processed/
   ├── Banjar/
   │   ├── train/
   │   └── val/
   ├── Bugis/
   ├── Jawa/
   ├── Melayu/
   └── Sunda/
   ```

   Atau gunakan `data/processed_flat/<kelas>/*` (script juga membuatnya).

   Dataset lain yang bisa dipakai:
   - IMSFD (Mendeley)
   - FairFace (filter Southeast Asian)

5. Jalankan web app lokal:
   ```bash
   python app/gradio_app.py
   ```
   Buka `http://127.0.0.1:7860`

   Untuk training model:
   ```bash
   python src/train.py --data_dir data/processed --epochs 30 --save_path checkpoints/best_model.pth
   ```

   **Catatan webcam**: Browser akan minta izin kamera. Izinkan. Untuk "live", ambil snapshot dari webcam lalu klik tombol prediksi (atau aktifkan mode live jika diimplementasikan).

## Cara Melatih Model (Penelitian)

Lihat `src/train.py` dan notebook `02_training.ipynb`.

Contoh command singkat (setelah data siap):
```bash
python src/train.py \
  --data_dir data/processed \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-4 \
  --model_name resnet18 \
  --num_classes 5 \
  --save_path checkpoints/best_model.pth
```

Arsitektur default:
- Backbone: ResNet18 / EfficientNet (mudah diganti)
- Custom head untuk klasifikasi 5 kelas
- Augmentasi: random flip, color jitter, dll.
- Loss: CrossEntropy
- Metric: Accuracy + per-class

**Tips penelitian**:
- Gunakan stratified split.
- Monitor confusion matrix antar kelas.
- Cek bias: akurasi per kelompok usia/gender jika metadata tersedia.
- Gunakan teknik seperti re-weighting loss atau focal loss jika imbalanced.

## Menggunakan Model di Web App

Edit `app/gradio_app.py`:
- Ubah `MODEL_PATH` ke path checkpoint `.pth` kamu.
- Sesuaikan `CLASS_NAMES` jika kelas berbeda.
- Model akan otomatis di-load di CPU/GPU.

Saat ini jika tidak ada model valid, app akan fallback ke **mode demo** (prediksi random dengan seed konsisten berdasarkan gambar untuk testing UI).

## Live Camera

- Gunakan komponen webcam di Gradio.
- Tiap frame yang kamu "capture" atau submit akan diproses: deteksi wajah → crop → CNN → hasil.
- Untuk pengalaman lebih real-time, bisa dikembangkan lebih lanjut dengan:
  - Gradio streaming + queue.
  - Atau pindah ke FastAPI + WebRTC (aiortc) + frontend custom.
  - Optimasi: TensorRT / ONNX + quantization untuk edge.

## Roadmap & Ide Pengembangan Lanjutan

- [ ] Fine-tune model yang lebih baik (EfficientNet-B3/B4, ConvNeXt, Vision Transformer kecil).
- [ ] Face alignment (landmark) sebelum klasifikasi.
- [ ] Support multi-face + pilih wajah utama.
- [ ] Export ke ONNX / TorchScript untuk deployment lebih cepat.
- [ ] UI lebih kaya (histogram confidence, top-3, explainability Grad-CAM).
- [ ] Logging prediksi + feedback loop untuk active learning.
- [ ] Integrasi FairFace atau dataset lain yang lebih balanced.
- [ ] Backend FastAPI terpisah + frontend React/Next.js.
- [ ] Docker container.
- [ ] Evaluasi fairness + bias report otomatis.

## Referensi Penting

- UTKFace dataset
- FairFace: https://github.com/joojs/fairface (lebih balanced race/ethnicity)
- Paper klasik: "Face Recognition" + demographic attribute papers.
- Libraries: torchvision, timm (untuk lebih banyak backbone), gradio, mediapipe.

## Lisensi & Kontribusi

Proyek ini untuk **keperluan riset/pendidikan**. Jangan gunakan untuk tujuan komersial atau yang berpotensi merugikan kelompok tertentu tanpa audit etika ketat.

Selamat meneliti secara bertanggung jawab!

---

Dibuat dengan ❤️ menggunakan PyTorch + Gradio. Siap untuk eksperimen CNN kamu.
