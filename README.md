# ⚽ CoachMind AI - Football Player Detection & Analysis System

**Sistem Deteksi dan Analisis Pemain Sepak Bola Berbasis AI**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![Gemini](https://img.shields.io/badge/Google-Gemini%20AI-4285F4.svg)

---

## 👥 Tim Pengembang - Kelompok 4

**Ketua Kelompok:**
- **Palenewen, Imanuel** 

**Anggota:**
- **Jones, Hikari** 
- **Kapal, David** 
- **Tjiu, Kevin** 
- **Umboh, Timothy** 
- **Rarentewan, Mayjen** 

**Mata Kuliah:** Artificial Intelligence  
**Semester:** 5  
**Tahun Akademik:** 2024/2025

---

## 📖 Tentang Proyek

CoachMind AI adalah sistem deteksi dan analisis pemain sepak bola berbasis kecerdasan buatan yang dirancang untuk membantu pelatih, analis, dan penggemar sepak bola dalam memahami dinamika permainan secara lebih mendalam.

### ✨ Fitur Utama

- 🎯 **Deteksi Otomatis**: Deteksi pemain, wasit, dan bola menggunakan YOLOv5
- 🏟️ **Pitch Detection**: Deteksi titik kunci lapangan menggunakan YOLOv8-Pose
- 📊 **Analisis Statistik**: Kecepatan pemain, jarak tempuh, dan kepemilikan bola
- 🧠 **AI Tactical Insights**: Analisis taktik menggunakan Google Gemini AI
- 📸 **Dukungan Multi-Format**: Image (JPG, PNG) dan Video (MP4, AVI, MOV)
- 🗂️ **Riwayat Analisis**: Simpan dan akses kembali hasil analisis
- 🎨 **UI Modern**: Interface responsif dengan Tailwind CSS
- ⚡ **Real-time Processing**: Analisis cepat dengan caching

### 🛠️ Teknologi yang Digunakan

- **Backend**: Flask (Python)
- **Computer Vision**: OpenCV
- **Object Detection**: 
  - YOLOv5 (Player, Referee, Ball Detection)
  - YOLOv8-Pose (Pitch Keypoint Detection)
- **Object Tracking**: ByteTrack
- **AI Analysis**: Google Gemini 2.5 Flash API
- **Database**: SQLite + SQLAlchemy
- **Frontend**: HTML5, JavaScript, Tailwind CSS
- **Video Processing**: FFmpeg, NumPy, OpenCV

---

## 🚀 Cara Instalasi dan Menjalankan

### 📋 Prasyarat

- Python 3.8 atau lebih tinggi
- pip (Python package manager)
- Git
- 8GB RAM minimum (16GB direkomendasikan)
- Koneksi internet (untuk instalasi dan API Gemini)

### 📥 Langkah 1: Clone Repository

```bash
git clone https://github.com/Imanuelpalenewen/AI-Football_Detection_Player.git
cd AI-Football_Detection_Player
```

### 🔧 Langkah 2: Buat Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 📦 Langkah 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

⏱️ *Proses instalasi membutuhkan waktu 5-10 menit tergantung koneksi internet*

### 🤖 Langkah 4: Download Model Files

**⚠️ PENTING**: File model tidak disertakan dalam repository karena melebihi batas GitHub (100MB).

**Download model files:**

1. **Player_Detection.pt** (~185MB)  
2. **Pitch_Detection.pt** (~133MB)  
   📥 [Download dari Google Drive](https://drive.google.com/drive/folders/1vuFjjCJwOOG_GMotkRPf-jEmmJk8HDKd?usp=sharing)


**Cara menempatkan file model:**
```bash
# Buat folder models jika belum ada
mkdir models

# Pindahkan file yang sudah didownload ke folder models/
# File harus bernama:
# - models/Player_Detection.pt
# - models/Pitch_Detection.pt
```

### 🔑 Langkah 5: Setup Google Gemini API Key

1. Kunjungi [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Login dengan akun Google Anda
3. Klik **"Create API Key"**
4. Copy API key yang diberikan

5. Buat file `.env` di root folder project:

```bash
# Windows (PowerShell)
New-Item .env

# macOS/Linux
touch .env
```

6. Edit file `.env` dan tambahkan API key:

```env
GEMINI_API_KEY=AIzaSy_your_actual_api_key_here
```

7. Test API key:

```bash
python test_gemini_key.py
```

### ▶️ Langkah 6: Jalankan Aplikasi

```bash
python app.py
```

Aplikasi akan berjalan di: **http://127.0.0.1:5000**

Buka browser dan akses URL tersebut untuk mulai menggunakan CoachMind AI! 🎉

---

## 📱 Cara Menggunakan

### 1️⃣ Upload Media
- Klik tombol **"Try It Now"** atau scroll ke bagian upload
- Pilih **Image** atau **Video** mode
- Upload file atau gunakan demo showcase
- Klik **"Process"** untuk memulai analisis

### 2️⃣ Lihat Hasil Deteksi
- Hasil akan muncul di bagian **"Comparison Results"**
- Lihat perbandingan Before vs After
- Statistik deteksi akan ditampilkan (jumlah pemain, wasit, dll)

### 3️⃣ Dapatkan AI Insights (Opsional)
- Klik tombol **"Get AI Analysis"** di hasil analisis
- Tunggu 5-30 detik untuk analisis AI (hanya untuk input foto)
- Baca insight taktik dalam Bahasa Indonesia

### 4️⃣ Akses Riwayat
- Klik **"History"** di navbar
- Lihat semua analisis yang pernah dilakukan
- Klik **"View Details"** untuk melihat kembali hasil

---

## 🗂️ Struktur Project

```
FIX/
├── models/                    # Model YOLOv8 (download terpisah)
│   ├── Player_Detection.pt    # Model deteksi pemain
│   └── Pitch_Detection.pt     # Model deteksi lapangan
├── templates/                 # HTML templates
│   ├── index.html            # Halaman utama
│   └── history.html          # Halaman riwayat
├── static/                    # Assets (CSS, images, videos)
├── utils/                     # Utility functions
│   ├── llm_analyzer.py       # Gemini AI integration
│   ├── analytics.py          # Analisis statistik
│   └── video_utils.py        # Video processing
├── trackers/                  # Object tracking
│   └── tracker.py            # ByteTrack implementation
├── app.py                     # Flask application (main)
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables (buat sendiri)
└── README.md                  # Dokumentasi ini
```

---

## ⚠️ Troubleshooting

### ❌ Error: "GEMINI_API_KEY not found"
**Solusi:**
- Pastikan file `.env` ada di root folder
- Isi dengan: `GEMINI_API_KEY=your_key_here`
- Jalankan: `python test_gemini_key.py` untuk validasi

### ❌ Error: "Module not found"
**Solusi:**
```bash
pip install -r requirements.txt --upgrade
```

### ❌ Error: "Model file not found"
**Solusi:**
- Download model files dari link yang disediakan
- Pastikan file ada di folder `models/`
- Nama file harus sesuai: `Player_Detection.pt` dan `Pitch_Detection.pt`

### ❌ Video tidak bisa diproses
**Solusi:**
- Pastikan format video didukung (MP4, AVI, MOV)
- Ukuran file maksimal 500MB
- Coba compress video terlebih dahulu

### ❌ AI Insights tidak muncul
**Solusi:**
- Cek koneksi internet
- Validasi API key dengan `python test_gemini_key.py`
- Cek quota API (60 requests/menit untuk free tier)

---

## 📊 Performa System

| Metric | Value |
|--------|-------|
| **Detection Accuracy** | ~92% mAP |
| **Processing Speed (Image)** | 1-2 detik |
| **Processing Speed (Video 30s)** | ~35-45 detik (CPU optimized) |
| **AI Analysis Time** | 3-7 detik |
| **Supported Formats** | JPG, PNG, MP4, AVI, MOV |
| **Max File Size** | 500MB |

### ⚡ Performance Optimizations (Nov 2025)

**CPU Optimizations Applied:**
- ✅ Confidence threshold increased to 0.35 (fewer false positives)
- ✅ Input resolution optimized to 640px (faster processing)
- ✅ Batch size tuned for CPU (10 frames)
- ✅ Result: **2-3x faster** than original implementation

**For GPU Users:**
- Install CUDA-enabled PyTorch for 5-10x additional speedup
- Recommended: NVIDIA RTX 3060 12GB or higher
- Cloud alternative: Google Colab Pro ($10/month)

---

## 🎓 Referensi & Credits

- **YOLOv5**: [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
- **YOLOv8-Pose**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **ByteTrack**: [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- **Google Gemini**: [Google AI Studio](https://ai.google.dev/)
- **Flask**: [Flask Documentation](https://flask.palletsprojects.com/)
- **OpenCV**: [OpenCV Library](https://opencv.org/)

---

## 📝 Lisensi

Proyek ini dibuat untuk keperluan akademik (Tugas Akhir AI - Semester 5).

---

## 📂 Lampiran Dokumentasi (PDF)

File .pdf nya sudah ada di dalam Folder `docs/` 

## 📧 Kontak

Untuk pertanyaan atau feedback, silakan hubungi:

- **GitHub**: [Imanuelpalenewen](https://github.com/Imanuelpalenewen)
- **Repository**: [AI-Football_Detection_Player](https://github.com/Imanuelpalenewen/AI-Football_Detection_Player)

---

<div align="center">

**⚽ Dibuat dengan ❤️ oleh Kelompok 4 - AI Class 2025**

*Transforming Football Analysis with Artificial Intelligence*

</div>
# Coachmind-AI
# Coachmind-AI
