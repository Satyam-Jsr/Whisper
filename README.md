# AI-Powered Multilingual Video Dubbing & DSP Pipeline

## 📖 Overview
The **AI-Powered Multilingual Video Dubbing & DSP Pipeline** is an automated, end-to-end video localization application. It extracts source audio from video files, transcribes the speech with highly accurate timestamps, translates the content into target languages, and generates precisely synchronized Neural TTS voiceovers. Finally, it seamlessly remuxes the newly generated audio back into the original video, preserving the visual timeline.

This project was built to solve the **"Syllabic Truncation"** and **"Timeline Drift"** problems commonly found in automated dubbing tools, where translated texts take longer to speak than the original audio, leading to overlapping or cut-off speech.

---

## ✨ Key Features & Novelties

### 1. Algorithmic Audio Alignment & Duration-Locking
Engineered a custom Digital Signal Processing (DSP) duration-locking mechanism using 1D linear interpolation (
umpy.interp). This stretches or compresses synthesized audio arrays to perfectly match the original speech bounding boxes, eliminating syllabic truncation safely without requiring heavy phase vocoder overhead. 

### 2. Resilient Distributed Architecture (Asynchronous Fallback)
Designed a highly available failover system that guards against Microsoft Edge-TTS server outages (HTTP 503) or rate limits. If the online Neural generation fails, the system seamlessly falls back to offline Windows SAPI generation, ensuring zero downtime and continuous batch processing.

### 3. High-Performance Concurrency (Multi-Threading)
Built a responsive Desktop GUI using PyQt5’s QRunnable thread pools. This decouples heavy DSP workloads, machine learning transcription inference, and FFmpeg subprocess remuxing from the main event loop, ensuring the UI remains perfectly fluid and responsive during 100% CPU utilization.

### 4. Precision AI Transcription & Hallucination Prevention
Integrated aster-whisper with dynamic Voice Activity Detection (VAD) and deterministic generation (setting temperature to 0.0). This strictly limits the AI from hallucinating background noise into text and ensures frame-accurate timestamping for the downstream TTS engine.

---

## 🛠️ Technology Stack
* **Language:** Python 3.10+
* **GUI Framework:** PyQt5
* **Machine Learning / ASR:** aster-whisper (CTranslate2)
* **Text-to-Speech (TTS):** edge-tts (Online Neural), Windows SAPI (Offline Engine)
* **Translation:** deep-translator (Google Translate API)
* **DSP & Math:** 
umpy, soundfile
* **Media Processing:** FFmpeg (Subprocess)

---

## 🚀 Installation & Setup

### Prerequisites
1. **Python 3.10+** installed on your system.
2. **FFmpeg** installed and accessible in your system's PATH.

### Step-by-Step Guide
1. **Clone the repository:**
   \\\ash
   git clone https://github.com/Satyam-Jsr/Whisper.git
   cd Whisper
   \\\

2. **Create and activate a virtual environment:**
   \\\ash
   python -m venv dfn_env
   # On Windows:
   dfn_env\Scripts\activate
   # On macOS/Linux:
   source dfn_env/bin/activate
   \\\

3. **Install required dependencies:**
   *(Ensure you install the packages required by the pipeline)*
   \\\ash
   pip install PyQt5 faster-whisper edge-tts deep-translator numpy soundfile
   \\\

---

## 💻 Usage Instructions

### 1. Graphical User Interface (GUI)
The easiest way to use the pipeline is via the desktop interface.
\\\ash
python deepfilter_app.py
\\\
* Select your input MP4 file.
* Choose your desired target language from the dropdown menu.
* Select a Neural Voice.
* Click **Start Video Dubbing** and monitor progress in the real-time logging console.

### 2. Command Line Interface (CLI)
For batch processing or headless server execution, use the CLI pipeline script:
\\\ash
python scripts/professional_voiceover_pipeline.py \
    --input-video input.mp4 \
    --output-video output_dubbed.mp4 \
    --language en \
    --auto-translate hi \
    --voice hi-IN-MadhurNeural
\\\

---

## 📂 Project Documentation
If you are reviewing this project for academic or deep-technical purposes, please refer to the extensive markdown reports included in the repository:
* 📄 **FULL_PROJECT_REPORT.md**: Comprehensive 15-20 page academic thesis detailing the system architecture, mathematics, literature survey, and real-time factor (RTF) metrics.
* 📄 **SIMULATION_AND_CODES.md**: Essential source code highlights, algorithmic breakdowns, and theoretical simulation hardware contexts.

---

## 🤝 Acknowledgements
This repository originally started as a fork/implementation environment related to DeepFilterNet, but has evolved into a fully custom Automated Video Dubbing mechanism. The original DeepFilterNet README has been preserved as \README_DeepFilterNet.md\ for historical reference and licensing compliance.
