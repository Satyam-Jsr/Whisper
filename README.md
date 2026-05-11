# AI-Powered Multilingual Video Dubbing & DSP Pipeline

## Overview
An automated, end-to-end video dubbing application that extracts source audio, transcribes speech with exact timestamps, translates content, and generates precisely synchronized Neural TTS voiceovers, seamlessly remuxing them into the final video.

## Key Features & Novelties
* **Algorithmic Audio Alignment:** Engineered a custom Digital Signal Processing (DSP) duration-locking mechanism using 1D linear interpolation (`numpy.interp`) to time-stretch synthesized audio, matching original speech lengths and eliminating syllabic truncation.
* **Resilient Distributed Architecture:** Designed a highly available asynchronous failover system that handles Microsoft Edge-TTS server outages (HTTP 503) by seamlessly falling back to offline Windows SAPI generation, ensuring zero downtime.
* **High-Performance Concurrency:** Built a responsive Desktop GUI using PyQt5’s `QRunnable` thread pools to decouple heavy DSP workloads, machine learning inference (`faster-whisper`), and FFmpeg subprocess muxing from the main event loop.
* **Precision AI Transcription:** Integrated `faster-whisper` with Voice Activity Detection (VAD) and deterministic generation (temperature 0.0) to strictly prevent AI hallucination and ensure frame-accurate timestamping.

## Project Structure
* `deepfilter_app.py`: The PyQt5 GUI application orchestrating the dubbing pipeline.
* `scripts/professional_voiceover_pipeline.py`: The core standalone CLI script performing the end-to-end extraction, generation, DSP timeline lock, and video remuxing.
* `FULL_PROJECT_REPORT.md`: Comprehensive academic thesis detailing the system architecture, mathematics, literature survey, and real-time factor (RTF) metrics.
* `SIMULATION_AND_CODES.md`: Selected foundational source code highlights and theoretical simulation hardware contexts.

## Setup & Usage
Activate your Python environment and execute the graphical interface:

```bash
python deepfilter_app.py
```

Alternatively, use the command-line interface for automation:

```bash
python scripts/professional_voiceover_pipeline.py --input-video my_video.mp4 --output-video output_dubbed.mp4 --language en
```