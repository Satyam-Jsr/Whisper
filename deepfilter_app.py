"""
DeepFilterNet Audio Enhancement Desktop App  v2
PyQt6 + DeepFilterNet + sounddevice

New in v2:
  * Waveform viewer -- dual-track (original/enhanced) with click-to-seek playhead
  * Timeline slider -- elapsed / total time, seekable while playing
  * Pause / Resume support  (Space bar shortcut)
  * Volume control slider
  * Suppression-strength slider  (maps to atten_lim_db)
  * Audio info badge  (duration, sample rate, channels)
  * VU meters for Live mode  (IN / OUT RMS bars)
  * Drag-and-drop file loading
  * Keyboard shortcuts  Ctrl+O open  |  Space play/pause
"""

import os
import sys
import csv
import queue
import shutil
import subprocess
import threading
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

# -- torchaudio backend guard -------------------------------------------------
os.environ.setdefault("TORCHAUDIO_USE_BACKEND_DISPATCHER", "1")

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import torchaudio as ta

warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")

import matplotlib
matplotlib.use("QtAgg")          # must be set before any other matplotlib import
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PyQt6.QtCore import (
    QObject, QRect, QRunnable, QSettings, QThread, QThreadPool, Qt,
    pyqtSignal, pyqtSlot,
)
from PyQt6.QtGui import (
    QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen, QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QStatusBar, QVBoxLayout, QWidget,
)

# -- DeepFilterNet ------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "DeepFilterNet"))
from df.enhance import enhance, init_df
from df.io import load_audio, save_audio

DF_SR         = 48_000
CHUNK         = 480        # 10 ms @ 48 kHz
LIVE_CHANNELS = 1
WAVE_PTS      = 3_000      # waveform display resolution


# =============================================================================
#  Utility helpers
# =============================================================================
def _fmt_time(seconds: float) -> str:
    m = int(seconds) // 60
    s = int(seconds) % 60
    d = int((seconds - int(seconds)) * 10)
    return f"{m}:{s:02d}.{d}"


def _load_waveform_info(path: str) -> dict:
    """Peak-envelope downsample + file metadata.  Runs in worker thread."""
    info    = sf.info(path)
    data, _ = sf.read(path, dtype="float32", always_2d=True)
    mono    = data.mean(axis=1)          # collapse to mono  (N,)
    n       = len(mono)
    if n > WAVE_PTS:
        factor  = n // WAVE_PTS
        n_trim  = (n // factor) * factor
        blocks  = mono[:n_trim].reshape(-1, factor)
        pos_pk  = blocks.max(axis=1)
        neg_pk  = blocks.min(axis=1)
        peaks   = np.where(np.abs(pos_pk) > np.abs(neg_pk), pos_pk, neg_pk)
    else:
        peaks = mono
    return {
        "peaks":    peaks,
        "duration": info.duration,
        "sr":       info.samplerate,
        "channels": info.channels,
    }


def _run_ffmpeg(args: list[str]):
    """Run ffmpeg and raise a readable error when it fails."""
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "Unknown ffmpeg error"
        raise RuntimeError(msg)


def _find_ffmpeg() -> str | None:
    """Resolve ffmpeg path from PATH, env var, or common local folders."""
    env = os.environ.get("FFMPEG_PATH", "").strip().strip('"')
    if env:
        p = Path(env)
        if p.is_file():
            return str(p)
        if p.is_dir():
            for rel in (
                "ffmpeg.exe", "ffmpeg",
                os.path.join("bin", "ffmpeg.exe"),
                os.path.join("bin", "ffmpeg"),
            ):
                c = p / rel
                if c.is_file():
                    return str(c)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    base = Path(__file__).resolve().parent
    candidates = [
        base / "ffmpeg.exe",
        base / "ffmpeg" / "bin" / "ffmpeg.exe",
        base / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
        base / "bin" / "ffmpeg.exe",
        Path.home() / "ffmpeg" / "bin" / "ffmpeg.exe",
        Path.home() / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _snr_proxy_db(noisy: np.ndarray, enhanced: np.ndarray) -> float:
    """Simple proxy SNR using enhanced signal power vs residual power."""
    eps = 1e-12
    if noisy.ndim != 2 or enhanced.ndim != 2:
        return float("nan")
    n = min(noisy.shape[1], enhanced.shape[1])
    if n <= 0:
        return float("nan")
    x = noisy[:, :n]
    y = enhanced[:, :n]
    r = x - y
    sig = float(np.mean(y ** 2))
    noi = float(np.mean(r ** 2))
    return 10.0 * np.log10((sig + eps) / (noi + eps))


def _enhance_adaptive(
    model,
    df_state,
    audio: torch.Tensor,
    base_atten_lim_db: float | None = None,
    progress_cb=None,
) -> tuple[torch.Tensor, dict]:
    """Frame-wise adaptive attenuation control on top of DeepFilterNet inference."""
    if audio.ndim != 2:
        raise ValueError(f"Expected audio shape [C, T], got {tuple(audio.shape)}")

    # Keep adaptation bounded; fixed-mode baseline still uses the slider directly.
    a_min = 3.0
    a_max = float(base_atten_lim_db) if base_atten_lim_db is not None else 24.0
    a_max = float(np.clip(a_max, a_min + 1.0, 30.0))
    a_prev = min(12.0, a_max)

    # Controller hyper-parameters.
    alpha = 0.35
    tau = 8.0
    beta = 0.85
    eps = 1e-9

    total = int(audio.shape[1])
    out_chunks = []
    atten_hist = []

    # Reset recurrent state for reproducible per-file processing.
    if hasattr(model, "reset_h0"):
        try:
            model.reset_h0(batch_size=1, device=next(model.parameters()).device)
        except Exception:
            pass
    if hasattr(df_state, "reset"):
        try:
            df_state.reset()
        except Exception:
            pass

    for i, start in enumerate(range(0, total, CHUNK)):
        frame = audio[:, start:start + CHUNK]
        if frame.numel() == 0:
            continue

        with torch.no_grad():
            enhanced = enhance(
                model,
                df_state,
                frame,
                pad=True,
                atten_lim_db=float(a_prev),
            )
        enhanced = enhanced[:, : frame.shape[1]]
        out_chunks.append(enhanced)

        # Estimate SNR/speech confidence from current frame and residual.
        x_np = frame.detach().float().cpu().numpy()
        y_np = enhanced.detach().float().cpu().numpy()
        n_np = x_np - y_np

        rms_x = float(np.sqrt(np.mean(x_np ** 2)) + eps)
        rms_y = float(np.sqrt(np.mean(y_np ** 2)) + eps)
        rms_n = float(np.sqrt(np.mean(n_np ** 2)) + eps)
        snr_db = 10.0 * np.log10((rms_y ** 2 + eps) / (rms_n ** 2 + eps))

        vad_gate = 1.0 if rms_x > 1e-3 else 0.0
        v_t = 1.0 / (1.0 + np.exp(-(snr_db - 3.0) / 6.0))
        v_t *= vad_gate

        raw = a_min + (a_max - a_min) * (
            1.0 / (1.0 + np.exp(alpha * (snr_db - tau)))
        ) * (1.0 - v_t)
        a_prev = float(np.clip(beta * a_prev + (1.0 - beta) * raw, a_min, a_max))
        atten_hist.append(a_prev)

        if progress_cb and (i % 8 == 0 or (start + frame.shape[1]) >= total):
            progress_cb((start + frame.shape[1]) / max(1, total))

    if not out_chunks:
        return audio, {"atten_values_db": atten_hist}
    return torch.cat(out_chunks, dim=1), {"atten_values_db": atten_hist}


def _numpy_spectrogram(x: np.ndarray, sr: int,
                        nperseg: int = 512, noverlap: int = 384):
    """Pure-numpy short-time power spectrogram.  Returns (freqs, times, Sxx)."""
    hop   = nperseg - noverlap
    win   = np.hanning(nperseg)
    n_fr  = (len(x) - nperseg) // hop + 1
    cols  = []
    for k in range(n_fr):
        seg = x[k * hop: k * hop + nperseg] * win
        S   = np.fft.rfft(seg)
        cols.append(np.abs(S) ** 2)
    Sxx   = np.column_stack(cols) if cols else np.zeros((nperseg // 2 + 1, 1))
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    times = (np.arange(n_fr) * hop + nperseg // 2) / sr
    return freqs, times, Sxx


def _compute_analysis(orig_path: str, enh_path: str) -> dict:
    """Compute all signals needed to populate the analysis window."""
    orig, sr_o = sf.read(orig_path, dtype="float32", always_2d=True)
    enh,  sr_e = sf.read(enh_path,  dtype="float32", always_2d=True)

    # collapse to mono
    orig_m = orig.mean(axis=1).astype(np.float64)
    enh_m  = enh.mean(axis=1).astype(np.float64)

    # align lengths
    n = min(len(orig_m), len(enh_m))
    orig_m, enh_m = orig_m[:n], enh_m[:n]
    sr = sr_o
    t  = np.arange(n) / sr

    # ---- noise residual --------------------------------------------------
    noise = orig_m - enh_m

    # ---- RMS envelope  (20 ms frames) ------------------------------------
    frame = max(1, int(0.020 * sr))
    def rms_env(x):
        n_f  = len(x) // frame
        xc   = x[:n_f * frame].reshape(n_f, frame)
        return np.sqrt((xc ** 2).mean(axis=1))

    t_frame   = np.arange(len(orig_m) // frame) * frame / sr
    rms_orig  = rms_env(orig_m)
    rms_enh   = rms_env(enh_m)
    rms_noise = rms_env(noise)

    # ---- power spectrum  (mag² averaged over 50 % overlap frames) --------
    win = np.hanning(2048)
    hop = 1024

    def avg_power_spectrum(x):
        frames = []
        for i in range(0, len(x) - 2048, hop):
            s = np.fft.rfft(x[i:i + 2048] * win)
            frames.append(np.abs(s) ** 2)
        if not frames:
            return np.zeros(1025), np.zeros(1025)
        avg = np.mean(frames, axis=0)
        freqs = np.fft.rfftfreq(2048, 1.0 / sr)
        return freqs, avg

    freqs, ps_orig  = avg_power_spectrum(orig_m)
    _,     ps_enh   = avg_power_spectrum(enh_m)
    _,     ps_noise = avg_power_spectrum(noise)
    ps_eps = 1e-12

    # ---- SNR per 1/3-octave band -----------------------------------------
    ref_freq = 1000.0
    bands = []
    for k in range(-18, 14):   # roughly 31.5 Hz – 16 kHz
        fc   = ref_freq * (2.0 ** (k / 3.0))
        f_lo = fc / (2 ** (1 / 6))
        f_hi = fc * (2 ** (1 / 6))
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if mask.sum() == 0:
            continue
        sig_pow   = ps_enh[mask].mean()
        noise_pow = ps_noise[mask].mean()
        snr_db    = 10 * np.log10((sig_pow + ps_eps) / (noise_pow + ps_eps))
        bands.append((fc, snr_db))
    band_freqs = np.array([b[0] for b in bands])
    band_snr   = np.array([b[1] for b in bands])

    # ---- crest factor (dB) over 20 ms frames -----------------------------
    def crest_factor(x):
        n_f  = len(x) // frame
        xc   = x[:n_f * frame].reshape(n_f, frame)
        peak = np.abs(xc).max(axis=1)
        rms  = np.sqrt((xc ** 2).mean(axis=1)) + 1e-12
        return 20 * np.log10(peak / rms)

    cf_orig = crest_factor(orig_m)
    cf_enh  = crest_factor(enh_m)

    # ---- spectrograms  (short-time FFT) ----------------------------------
    f_spec, t_spec, Sxx_orig  = _numpy_spectrogram(orig_m, sr)
    _,      _,      Sxx_enh   = _numpy_spectrogram(enh_m,  sr)
    _,      _,      Sxx_noise = _numpy_spectrogram(noise,  sr)
    eps = 1e-12
    Sxx_orig_db  = 10 * np.log10(Sxx_orig  + eps)
    Sxx_enh_db   = 10 * np.log10(Sxx_enh   + eps)
    Sxx_noise_db = 10 * np.log10(Sxx_noise + eps)
    # noise reduction map per TF bin
    nr_map = Sxx_orig_db - Sxx_enh_db

    return dict(
        sr=sr, t=t, orig_m=orig_m, enh_m=enh_m, noise=noise,
        t_frame=t_frame, rms_orig=rms_orig, rms_enh=rms_enh, rms_noise=rms_noise,
        freqs=freqs, ps_orig=ps_orig, ps_enh=ps_enh, ps_noise=ps_noise, ps_eps=ps_eps,
        band_freqs=band_freqs, band_snr=band_snr,
        cf_orig=cf_orig, cf_enh=cf_enh,
        f_spec=f_spec, t_spec=t_spec,
        Sxx_orig_db=Sxx_orig_db, Sxx_enh_db=Sxx_enh_db,
        Sxx_noise_db=Sxx_noise_db, nr_map=nr_map,
    )


# =============================================================================
#  Shared signal container
# =============================================================================
class WorkerSignals(QObject):
    started  = pyqtSignal()
    finished = pyqtSignal()
    error    = pyqtSignal(str)
    progress = pyqtSignal(int)
    result   = pyqtSignal(object)


# =============================================================================
#  Waveform display widget
# =============================================================================
class WaveformWidget(QWidget):
    """Dual-track waveform with animated playhead.
    Click anywhere -> emits seek_requested(float 0-1)."""

    seek_requested = pyqtSignal(float)

    _C_BG   = QColor("#11111b")
    _C_GRID = QColor("#313244")
    _C_ORIG = QColor("#89b4fa")
    _C_ENH  = QColor("#a6e3a1")
    _C_HEAD = QColor("#f38ba8")
    _C_BDR  = QColor("#45475a")
    _C_TXT  = QColor("#585b70")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._orig: np.ndarray | None = None
        self._enh:  np.ndarray | None = None
        self._pos:  float = 0.0
        self.setMinimumHeight(120)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to seek")

    # -- public API -----------------------------------------------------------
    def set_original(self, peaks: np.ndarray):
        self._orig = peaks
        self.update()

    def set_enhanced(self, peaks: np.ndarray):
        self._enh = peaks
        self.update()

    def clear_enhanced(self):
        self._enh = None
        self.update()

    def set_position(self, pos: float):
        if abs(pos - self._pos) > 0.0005:
            self._pos = pos
            self.update()

    def reset(self):
        self._orig = None
        self._enh  = None
        self._pos  = 0.0
        self.update()

    # -- interaction ----------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._orig is not None:
            rel = event.position().x() / max(1, self.width())
            self.seek_requested.emit(max(0.0, min(1.0, rel)))

    # -- painting -------------------------------------------------------------
    def paintEvent(self, _event):
        p  = QPainter(self)
        w  = self.width()
        h  = self.height()
        th = h // 2          # height of each track

        p.fillRect(0, 0, w, h, self._C_BG)

        # per-track grid lines (top/bottom of each band)
        p.setPen(QPen(self._C_GRID, 1))
        for y in (th // 2, th, th + th // 2):
            p.drawLine(0, y, w, y)

        # top track label + waveform  — Original
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fnt = p.font(); fnt.setPointSize(9); p.setFont(fnt)
        if self._orig is not None:
            c = QColor(self._C_ORIG); c.setAlpha(200)
            self._paint_wave(p, self._orig, c, w, th, track_top=0)
            p.setPen(QPen(self._C_ORIG, 1))
            p.drawText(6, 14, "● Original")
        else:
            p.setPen(QPen(self._C_TXT, 1))
            p.drawText(QRect(0, 0, w, th), Qt.AlignmentFlag.AlignCenter,
                       "Load a file to see the waveform")

        # bottom track label + waveform  — Enhanced
        if self._enh is not None:
            c = QColor(self._C_ENH); c.setAlpha(200)
            self._paint_wave(p, self._enh, c, w, th, track_top=th)
            p.setPen(QPen(self._C_ENH, 1))
            p.drawText(6, th + 14, "● Enhanced")
        elif self._orig is not None:
            p.setPen(QPen(self._C_TXT, 1))
            p.drawText(QRect(0, th, w, th), Qt.AlignmentFlag.AlignCenter,
                       "Enhance audio to compare")

        # playhead (full height)
        if self._pos > 0.0:
            x = int(self._pos * w)
            p.setPen(QPen(self._C_HEAD, 2))
            p.drawLine(x, 0, x, h)

        # border
        p.setPen(QPen(self._C_BDR, 1))
        p.drawRect(0, 0, w - 1, h - 1)

    @staticmethod
    def _paint_wave(painter: QPainter, data: np.ndarray, color: QColor,
                    w: int, track_h: int, track_top: int):
        n = len(data)
        if n < 2:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QPen(color, 1))
        mid  = track_top + track_h / 2.0
        xs   = np.linspace(0.0, float(w), n)
        ys   = mid - data * (track_h / 2.0) * 0.88
        path = QPainterPath()
        path.moveTo(float(xs[0]), float(ys[0]))
        for i in range(1, n):
            path.lineTo(float(xs[i]), float(ys[i]))
        painter.drawPath(path)


# =============================================================================
#  VU meter widget  (IN + OUT horizontal bars)
# =============================================================================
class VUMeterWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._in  = 0.0
        self._out = 0.0
        self.setFixedHeight(56)
        self.setMinimumWidth(200)

    def set_levels(self, in_lvl: float, out_lvl: float):
        self._in  = max(0.0, min(1.0, in_lvl))
        self._out = max(0.0, min(1.0, out_lvl))
        self.update()

    def paintEvent(self, _event):
        p     = QPainter(self)
        w     = self.width()
        h     = self.height()
        p.fillRect(0, 0, w, h, QColor("#181825"))
        bar_h   = 18
        label_w = 30
        gap     = 6
        fnt = p.font()
        fnt.setPointSize(8)
        p.setFont(fnt)

        for row, (label, level) in enumerate(
            [("IN", self._in), ("OUT", self._out)]
        ):
            y       = gap // 2 + row * (bar_h + gap)
            track_x = label_w + 4
            track_w = w - track_x - 4

            # label
            p.setPen(QPen(QColor("#a6adc8"), 1))
            p.drawText(0, y, label_w, bar_h,
                       Qt.AlignmentFlag.AlignVCenter |
                       Qt.AlignmentFlag.AlignRight, label)

            # track background
            p.fillRect(track_x, y, track_w, bar_h, QColor("#313244"))

            # fill
            fill_w = int(level * track_w)
            if fill_w > 0:
                if level < 0.60:
                    color = QColor("#a6e3a1")
                elif level < 0.85:
                    color = QColor("#f9e2af")
                else:
                    color = QColor("#f38ba8")
                p.fillRect(track_x, y, fill_w, bar_h, color)

            # tick marks at 25 % intervals
            p.setPen(QPen(QColor("#585b70"), 1))
            for frac in (0.25, 0.5, 0.75):
                tx = track_x + int(frac * track_w)
                p.drawLine(tx, y, tx, y + bar_h)

            # border
            p.setPen(QPen(QColor("#45475a"), 1))
            p.drawRect(track_x, y, track_w - 1, bar_h - 1)


# =============================================================================
#  Analysis worker  (QRunnable)
# =============================================================================
class AnalysisWorker(QRunnable):
    def __init__(self, orig_path: str, enh_path: str):
        super().__init__()
        self.orig_path = orig_path
        self.enh_path  = enh_path
        self.signals   = WorkerSignals()

    @pyqtSlot()
    def run(self):
        try:
            data = _compute_analysis(self.orig_path, self.enh_path)
            self.signals.result.emit(data)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


# =============================================================================
#  Analysis window  (matplotlib figure embedded in a QDialog)
# =============================================================================
class AnalysisWindow(QDialog):
    """Shows 9 publication-quality comparison plots."""

    _DARK_BG   = "#1e1e2e"
    _DARK_FG   = "#cdd6f4"
    _DARK_GRID = "#45475a"
    _COL_ORIG  = "#89b4fa"   # blue
    _COL_ENH   = "#a6e3a1"   # green
    _COL_NOISE = "#fab387"   # peach
    _COL_NR    = "#cba6f7"   # mauve

    def __init__(self, data: dict, orig_name: str, enh_name: str,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Waveform & Spectral Analysis")
        self.resize(1280, 960)

        plt.rcParams.update({
            "figure.facecolor":  self._DARK_BG,
            "axes.facecolor":    "#181825",
            "axes.edgecolor":    self._DARK_GRID,
            "axes.labelcolor":   self._DARK_FG,
            "axes.titlecolor":   self._DARK_FG,
            "xtick.color":       self._DARK_FG,
            "ytick.color":       self._DARK_FG,
            "grid.color":        self._DARK_GRID,
            "text.color":        self._DARK_FG,
            "legend.facecolor":  "#313244",
            "legend.edgecolor":  self._DARK_GRID,
            "legend.labelcolor": self._DARK_FG,
        })

        self._build(data, orig_name, enh_name)

    # -- layout ---------------------------------------------------------------
    def _build(self, d: dict, orig_name: str, enh_name: str):
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { background:#1e1e2e; border:none; }"
        )
        root_lay.addWidget(scroll)

        container = QWidget()
        container.setStyleSheet("background:#1e1e2e;")
        c_lay = QVBoxLayout(container)
        c_lay.setContentsMargins(8, 8, 8, 8)
        scroll.setWidget(container)

        # title
        ttl = QLabel(
            f"Audio Analysis  \u2014  "
            f"<span style='color:#89b4fa'>{orig_name}</span>  vs  "
            f"<span style='color:#a6e3a1'>{enh_name}</span>"
        )
        ttl.setTextFormat(Qt.TextFormat.RichText)
        ttl_font = QFont()
        ttl_font.setPointSize(13)
        ttl_font.setBold(True)
        ttl.setFont(ttl_font)
        ttl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ttl.setStyleSheet("color:#cdd6f4; padding:6px;")
        c_lay.addWidget(ttl)

        # stats badge row
        stats_row = QHBoxLayout()
        stats_row.addStretch()
        for label, value in self._compute_stats(d):
            badge = QLabel(f"<b>{label}</b><br><span style='font-size:14px'>{value}</span>")
            badge.setTextFormat(Qt.TextFormat.RichText)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                "background:#313244; border:1px solid #45475a;"
                "border-radius:6px; padding:8px 14px; color:#cdd6f4;"
            )
            badge.setFixedWidth(160)
            stats_row.addWidget(badge)
        stats_row.addStretch()
        c_lay.addLayout(stats_row)

        # matplotlib figure
        fig = self._make_figure(d, orig_name, enh_name)
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(2200)
        c_lay.addWidget(canvas)

        # close button
        close_btn = QPushButton("Close")
        close_btn.setFixedHeight(34)
        close_btn.setFixedWidth(120)
        close_btn.setStyleSheet(
            "background:#313244; color:#cdd6f4;"
            "border:1px solid #45475a; border-radius:5px;"
        )
        close_btn.clicked.connect(self.close)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        c_lay.addLayout(btn_row)

    # -- stats badges ---------------------------------------------------------
    @staticmethod
    def _compute_stats(d: dict) -> list:
        eps  = 1e-12
        dur  = len(d["orig_m"]) / d["sr"]
        orig_rms = float(np.sqrt(np.mean(d["orig_m"] ** 2)))
        enh_rms  = float(np.sqrt(np.mean(d["enh_m"]  ** 2)))
        noise_rms = float(np.sqrt(np.mean(d["noise"] ** 2)))
        global_snr = 20 * np.log10((enh_rms + eps) / (noise_rms + eps))
        peak_orig  = float(np.abs(d["orig_m"]).max())
        peak_enh   = float(np.abs(d["enh_m"]).max())
        noise_red  = 20 * np.log10((orig_rms + eps) / (noise_rms + eps))
        return [
            ("Duration",         f"{dur:.2f} s"),
            ("Sample Rate",      f"{d['sr'] // 1000} kHz"),
            ("Global SNR",       f"{global_snr:.1f} dB"),
            ("Noise Reduction",  f"{noise_red:.1f} dB"),
            ("Peak (orig)",      f"{20*np.log10(peak_orig+eps):.1f} dBFS"),
            ("Peak (enh)",       f"{20*np.log10(peak_enh+eps):.1f} dBFS"),
        ]

    # -- matplotlib figure ----------------------------------------------------
    def _make_figure(
        self, d: dict, orig_name: str, enh_name: str
    ) -> plt.Figure:
        fig = plt.figure(figsize=(16, 28), constrained_layout=True)
        gs  = gridspec.GridSpec(9, 2, figure=fig)

        C_O = self._COL_ORIG
        C_E = self._COL_ENH
        C_N = self._COL_NOISE
        C_NR= self._COL_NR
        sr  = d["sr"]
        t   = d["t"]

        # helper: thin down time-domain signals to at most 50 k pts for speed
        MAX_T = 50_000
        step  = max(1, len(t) // MAX_T)
        ts, os_, es_, ns_ = t[::step], d["orig_m"][::step], d["enh_m"][::step], d["noise"][::step]

        def _ax(row, col=None, colspan=1):
            if col is None:
                return fig.add_subplot(gs[row, :])
            return fig.add_subplot(gs[row, col])

        # ── Row 0  Time-domain overlay ─────────────────────────────────────────
        ax = _ax(0)
        ax.plot(ts, os_, color=C_O, lw=0.6, alpha=0.85, label="Original")
        ax.plot(ts, es_, color=C_E, lw=0.6, alpha=0.85, label="Enhanced")
        ax.set_title("Time-Domain Waveforms (Overlay)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, lw=0.4)

        # ── Row 1  Time-domain side-by-side───────────────────────────────────
        ax1 = _ax(1, 0)
        ax1.plot(ts, os_, color=C_O, lw=0.6)
        ax1.set_title("Original Waveform")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Amplitude")
        ax1.grid(True, lw=0.4)

        ax2 = _ax(1, 1)
        ax2.plot(ts, es_, color=C_E, lw=0.6)
        ax2.set_title("Enhanced Waveform")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Amplitude")
        ax2.grid(True, lw=0.4)

        # ── Row 2  Noise residual ─────────────────────────────────────────────
        ax = _ax(2)
        ax.plot(ts, ns_, color=C_N, lw=0.6, alpha=0.9)
        ax.axhline(0, color=self._DARK_GRID, lw=0.8)
        ax.set_title("Noise Residual  (Original \u2212 Enhanced)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, lw=0.4)

        # ── Row 3  RMS Envelope ───────────────────────────────────────────────
        ax = _ax(3)
        ax.plot(d["t_frame"], d["rms_orig"],  color=C_O, lw=1.2, label="Original RMS")
        ax.plot(d["t_frame"], d["rms_enh"],   color=C_E, lw=1.2, label="Enhanced RMS")
        ax.plot(d["t_frame"], d["rms_noise"], color=C_N, lw=0.9,
                alpha=0.7, linestyle="--", label="Noise RMS")
        ax.set_title("RMS Envelope  (20 ms frames)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("RMS Amplitude")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, lw=0.4)

        # ── Row 4  Power Spectrum ─────────────────────────────────────────────
        ax = _ax(4)
        fr  = d["freqs"]
        eps = d["ps_eps"]
        ax.semilogx(fr[1:], 10 * np.log10(d["ps_orig"][1:]  + eps),
                    color=C_O, lw=1.0, label="Original")
        ax.semilogx(fr[1:], 10 * np.log10(d["ps_enh"][1:]   + eps),
                    color=C_E, lw=1.0, label="Enhanced")
        ax.semilogx(fr[1:], 10 * np.log10(d["ps_noise"][1:] + eps),
                    color=C_N, lw=0.8, alpha=0.7,
                    linestyle="--", label="Noise residual")
        ax.set_title("Average Power Spectrum")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power (dB)")
        ax.set_xlim([20, sr / 2])
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(True, which="both", lw=0.4)

        # ── Row 5  SNR per 1/3-octave band ────────────────────────────────────
        ax = _ax(5)
        colors = np.where(d["band_snr"] >= 0, C_E, C_N)
        bars   = ax.bar(
            range(len(d["band_freqs"])), d["band_snr"],
            color=colors, edgecolor="none", width=0.85,
        )
        ax.axhline(0, color=self._DARK_FG, lw=0.8, linestyle="--")
        step_b = max(1, len(d["band_freqs"]) // 10)
        ax.set_xticks(range(0, len(d["band_freqs"]), step_b))
        ax.set_xticklabels(
            [f"{f:.0f}" for f in d["band_freqs"][::step_b]], rotation=45, fontsize=7
        )
        ax.set_title("SNR per 1/3-Octave Band")
        ax.set_xlabel("Band Centre Frequency (Hz)")
        ax.set_ylabel("SNR (dB)")
        ax.grid(True, axis="y", lw=0.4)

        # ── Row 6  Crest factor ───────────────────────────────────────────────
        ax = _ax(6)
        ax.plot(d["t_frame"], d["cf_orig"], color=C_O, lw=1.0, label="Original")
        ax.plot(d["t_frame"], d["cf_enh"],  color=C_E, lw=1.0, label="Enhanced")
        ax.set_title("Crest Factor  (Peak / RMS) per 20 ms Frame")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Crest Factor (dB)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, lw=0.4)

        # ── Row 7  Spectrograms ───────────────────────────────────────────────
        vmin = -80
        ax_os = _ax(7, 0)
        im = ax_os.pcolormesh(
            d["t_spec"], d["f_spec"], d["Sxx_orig_db"],
            shading="gouraud", cmap="magma", vmin=vmin, vmax=0,
        )
        ax_os.set_title("Spectrogram — Original")
        ax_os.set_xlabel("Time (s)")
        ax_os.set_ylabel("Frequency (Hz)")
        fig.colorbar(im, ax=ax_os, label="dB", pad=0.02)

        ax_es = _ax(7, 1)
        im2 = ax_es.pcolormesh(
            d["t_spec"], d["f_spec"], d["Sxx_enh_db"],
            shading="gouraud", cmap="magma", vmin=vmin, vmax=0,
        )
        ax_es.set_title("Spectrogram — Enhanced")
        ax_es.set_xlabel("Time (s)")
        ax_es.set_ylabel("Frequency (Hz)")
        fig.colorbar(im2, ax=ax_es, label="dB", pad=0.02)

        # ── Row 8  Noise-reduction map ────────────────────────────────────────
        ax = _ax(8)
        im3 = ax.pcolormesh(
            d["t_spec"], d["f_spec"], d["nr_map"],
            shading="gouraud", cmap="RdYlGn", vmin=-10, vmax=30,
        )
        ax.set_title(
            "Noise-Reduction Map  (Original dB \u2212 Enhanced dB)  "
            "[green = noise suppressed, red = signal boost]"
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        fig.colorbar(im3, ax=ax, label="Reduction (dB)", pad=0.02)

        return fig


# =============================================================================
#  Model loader  (QThread, runs once at startup)
# =============================================================================
class ModelLoader(QThread):
    loaded = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def run(self):
        try:
            model, df_state, _, _ = init_df(
                config_allow_defaults=True,
                log_level="WARNING",
                log_file=None,
            )
            model.eval()
            self.loaded.emit(model, df_state)
        except Exception:
            self.failed.emit(traceback.format_exc())


# =============================================================================
#  Waveform loader  (QRunnable, background pool)
# =============================================================================
class WaveformLoader(QRunnable):
    def __init__(self, path: str, which: str):
        super().__init__()
        self.path    = path
        self.which   = which
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        try:
            info = _load_waveform_info(self.path)
            self.signals.result.emit((self.which, self.path, info))
        except Exception:
            self.signals.error.emit(traceback.format_exc())


# =============================================================================
#  Enhancement worker  (QRunnable)
# =============================================================================
class EnhanceWorker(QRunnable):
    def __init__(self, model, df_state, input_path: str, output_path: str,
                 atten_lim_db: float | None = None, adaptive: bool = False):
        super().__init__()
        self.model        = model
        self.df_state     = df_state
        self.input_path   = input_path
        self.output_path  = output_path
        self.atten_lim_db = atten_lim_db
        self.adaptive     = adaptive
        self.signals      = WorkerSignals()

    @pyqtSlot()
    def run(self):
        self.signals.started.emit()
        try:
            t0 = time.perf_counter()
            self.signals.progress.emit(10)
            audio, _ = load_audio(self.input_path, sr=DF_SR)
            self.signals.progress.emit(40)
            adaptive_meta = {}
            with torch.no_grad():
                if self.adaptive:
                    enhanced, adaptive_meta = _enhance_adaptive(
                        self.model,
                        self.df_state,
                        audio,
                        base_atten_lim_db=self.atten_lim_db,
                        progress_cb=lambda frac: self.signals.progress.emit(
                            40 + int(40 * frac)
                        ),
                    )
                else:
                    enhanced = enhance(
                        self.model, self.df_state, audio,
                        pad=True, atten_lim_db=self.atten_lim_db,
                    )
            self.signals.progress.emit(80)
            out_dir = os.path.dirname(self.output_path)
            os.makedirs(out_dir, exist_ok=True)
            save_audio(
                self.input_path, enhanced, sr=DF_SR,
                output_dir=out_dir, suffix="enhanced", log=False,
            )
            x_np = audio.detach().float().cpu().numpy()
            y_np = enhanced.detach().float().cpu().numpy()
            snr_proxy = _snr_proxy_db(x_np, y_np)
            att_vals = adaptive_meta.get("atten_values_db", [])
            result = {
                "out_path": self.output_path,
                "input_path": self.input_path,
                "mode": "adaptive" if self.adaptive else "fixed",
                "runtime_sec": float(time.perf_counter() - t0),
                "base_atten_db": self.atten_lim_db,
                "atten_mean_db": float(np.mean(att_vals)) if att_vals else (
                    None if self.atten_lim_db is None else float(self.atten_lim_db)
                ),
                "atten_min_db": float(np.min(att_vals)) if att_vals else None,
                "atten_max_db": float(np.max(att_vals)) if att_vals else None,
                "snr_proxy_db": float(snr_proxy),
            }
            self.signals.progress.emit(100)
            self.signals.result.emit(result)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


# =============================================================================
#  Video workers  (extract audio from mp4 / remux cleaned audio)
# =============================================================================
class VideoExtractWorker(QRunnable):
    def __init__(self, video_path: str, audio_out_path: str):
        super().__init__()
        self.video_path = video_path
        self.audio_out_path = audio_out_path
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        self.signals.started.emit()
        try:
            ffmpeg = _find_ffmpeg()
            if not ffmpeg:
                raise RuntimeError(
                    "FFmpeg not found. Install FFmpeg, add it to PATH, or set "
                    "FFMPEG_PATH to ffmpeg.exe."
                )
            out_dir = os.path.dirname(self.audio_out_path) or "."
            os.makedirs(out_dir, exist_ok=True)
            self.signals.progress.emit(20)
            _run_ffmpeg([
                ffmpeg, "-y",
                "-i", self.video_path,
                "-vn",
                "-ac", "1",
                "-ar", str(DF_SR),
                "-c:a", "pcm_s16le",
                self.audio_out_path,
            ])
            self.signals.progress.emit(100)
            self.signals.result.emit(self.audio_out_path)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


class VideoRemuxWorker(QRunnable):
    def __init__(self, video_path: str, audio_path: str, out_video_path: str):
        super().__init__()
        self.video_path = video_path
        self.audio_path = audio_path
        self.out_video_path = out_video_path
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        self.signals.started.emit()
        try:
            ffmpeg = _find_ffmpeg()
            if not ffmpeg:
                raise RuntimeError(
                    "FFmpeg not found. Install FFmpeg, add it to PATH, or set "
                    "FFMPEG_PATH to ffmpeg.exe."
                )
            if not os.path.isfile(self.video_path):
                raise RuntimeError(f"Input video not found: {self.video_path}")
            if not os.path.isfile(self.audio_path):
                raise RuntimeError(f"Enhanced audio not found: {self.audio_path}")
            if os.path.abspath(self.out_video_path) == os.path.abspath(self.video_path):
                raise RuntimeError(
                    "Output path must be different from input video path."
                )

            out_dir = os.path.dirname(self.out_video_path) or "."
            os.makedirs(out_dir, exist_ok=True)
            self.signals.progress.emit(25)
            _run_ffmpeg([
                ffmpeg, "-y",
                "-i", self.video_path,
                "-i", self.audio_path,
                "-map", "0:v?",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                "-shortest",
                self.out_video_path,
            ])
            self.signals.progress.emit(100)
            self.signals.result.emit(self.out_video_path)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


class ProfessionalVoiceoverWorker(QRunnable):
    def __init__(
        self,
        input_media: str,
        output_media: str,
        is_video_input: bool,
        transcript_file: str,
        tts_engine: str,
        voice: str,
        language: str,
        work_dir: str,
        whisper_model: str = "small",
        asr_beam_size: int = 3,
        tts_rate: str = "-2%",
        tts_pitch: str = "+0Hz",
        tts_volume: str = "+0%",
        merge_gap: float = 0.20,
        merge_max_duration: float = 5.0,
        merge_max_chars: int = 140,
        edge_single_chunk: bool = False,
        lock_min_rate: float = 0.85,
        lock_max_rate: float = 1.18,
        **kwargs,
    ):
        super().__init__()
        self.input_media = input_media
        self.output_media = output_media
        self.is_video_input = is_video_input
        self.transcript_file = transcript_file
        self.tts_engine = tts_engine
        self.voice = voice
        self.language = language
        self.auto_translate = kwargs.get("auto_translate", "")
        self.work_dir = work_dir
        self.whisper_model = whisper_model
        self.asr_beam_size = asr_beam_size
        self.tts_rate = tts_rate
        self.tts_pitch = tts_pitch
        self.tts_volume = tts_volume
        self.merge_gap = merge_gap
        self.merge_max_duration = merge_max_duration
        self.merge_max_chars = merge_max_chars
        self.edge_single_chunk = edge_single_chunk
        self.lock_min_rate = lock_min_rate
        self.lock_max_rate = lock_max_rate
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        self.signals.started.emit()
        try:
            script = Path(__file__).resolve().parent / "scripts" / "professional_voiceover_pipeline.py"
            if not script.is_file():
                raise RuntimeError(f"Missing script: {script}")

            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--tts-engine", self.tts_engine,
                "--voice", self.voice,
                "--work-dir", self.work_dir,
                "--whisper-model", self.whisper_model,
                "--asr-beam-size", str(self.asr_beam_size),
                f"--tts-rate={self.tts_rate}",
                f"--tts-pitch={self.tts_pitch}",
                f"--tts-volume={self.tts_volume}",
                f"--merge-gap={self.merge_gap}",
                f"--merge-max-duration={self.merge_max_duration}",
                f"--merge-max-chars={self.merge_max_chars}",
                f"--lock-min-rate={self.lock_min_rate}",
                f"--lock-max-rate={self.lock_max_rate}",
            ]
            if self.is_video_input:
                cmd += ["--input-video", self.input_media, "--output-video", self.output_media]
            else:
                cmd += ["--input-audio", self.input_media, "--output-audio", self.output_media]
            if self.transcript_file:
                cmd += ["--transcript-file", self.transcript_file]
            if self.language:
                cmd += ["--language", self.language]
            if self.auto_translate:
                cmd += ["--auto-translate", self.auto_translate]
            if self.edge_single_chunk and self.tts_engine == "edge":
                cmd += ["--edge-single-chunk"]

            self.signals.progress.emit(5)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            stage_map = {
                "[1/5]": 15,
                "[2/5]": 35,
                "[3/5]": 55,
                "[4/5]": 80,
                "[5/5]": 95,
            }
            out_lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line:
                    continue
                out_lines.append(line)
                for key, pct in stage_map.items():
                    if line.startswith(key):
                        self.signals.progress.emit(pct)
                        break

            ret = proc.wait()

            if ret != 0:
                msg = "\n".join(out_lines[-30:]) or "Voiceover pipeline failed"
                raise RuntimeError(msg)
            self.signals.progress.emit(100)
            self.signals.result.emit({
                "out_path": self.output_media,
                "log": "\n".join(out_lines),
            })
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


class ProfessionalVoiceoverDialog(QDialog):
    def __init__(self, default_output: str, is_video_output: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Professional Voiceover Settings")
        self.setModal(True)
        self.setMinimumWidth(620)
        self.is_video_output = is_video_output

        root = QVBoxLayout(self)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit(default_output)
        out_btn = QPushButton("Browse")
        out_btn.clicked.connect(self._pick_output)
        out_row.addWidget(self.out_edit)
        out_row.addWidget(out_btn)
        out_w = QWidget()
        out_w.setLayout(out_row)
        form.addRow("Output file:", out_w)

        tr_row = QHBoxLayout()
        self.transcript_edit = QLineEdit("")
        tr_btn = QPushButton("Optional transcript")
        tr_btn.clicked.connect(self._pick_transcript)
        tr_row.addWidget(self.transcript_edit)
        tr_row.addWidget(tr_btn)
        tr_w = QWidget()
        tr_w.setLayout(tr_row)
        form.addRow("Transcript:", tr_w)

        self.voice_combo = QComboBox()
        self.voice_combo.addItems([
            "en-US-AriaNeural (F, US)",
            "en-US-GuyNeural (M, US)",
            "en-GB-SoniaNeural (F, UK)",
            "en-GB-RyanNeural (M, UK)",
            "en-IN-NeerjaNeural (F, India)",
            "en-IN-PrabhatNeural (M, India)",
            "hi-IN-SwaraNeural (F, Hindi)",
            "hi-IN-MadhurNeural (M, Hindi)",
            "Custom voice ID...",
        ])
        self.voice_combo.currentIndexChanged.connect(self._voice_changed)
        form.addRow("Voice preset:", self.voice_combo)

        self.custom_voice = QLineEdit("en-US-AriaNeural")
        self.custom_voice.setEnabled(False)
        form.addRow("Custom voice:", self.custom_voice)

        self.profile_combo = QComboBox()
        self.profile_combo.addItems([
            "Natural (less cutty, recommended)",
            "Balanced",
            "Tight sync (may sound robotic)",
        ])
        form.addRow("Quality profile:", self.profile_combo)

        self.tts_engine_combo = QComboBox()
        self.tts_engine_combo.addItems([
            "Online Edge (higher quality, needs internet)",
            "Offline Windows SAPI (faster, no internet)",
        ])
        form.addRow("TTS engine:", self.tts_engine_combo)

        self.edge_single_chunk_chk = QCheckBox("Strict single-chunk online (max voice consistency)")
        self.edge_single_chunk_chk.setChecked(True)
        form.addRow("Online stability:", self.edge_single_chunk_chk)

        self.lang_edit = QLineEdit("en")
        self.lang_edit.setPlaceholderText("en / hi / fr / blank for auto")
        form.addRow("Language:", self.lang_edit)

        self.translate_edit = QLineEdit("")
        self.translate_edit.setPlaceholderText("hi / es / fr / blank for no translation")
        form.addRow("Auto-Translate Output:", self.translate_edit)

        root.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    def _voice_changed(self, _idx: int):
        is_custom = self.voice_combo.currentText().startswith("Custom")
        self.custom_voice.setEnabled(is_custom)

    def _pick_output(self):
        filt = "Video Files (*.mp4);;All Files (*)" if self.is_video_output else "Audio Files (*.wav *.flac *.mp3 *.m4a);;All Files (*)"
        title = "Save Professional Voiceover MP4" if self.is_video_output else "Save Professional Voiceover Audio"
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            self.out_edit.text().strip() or str(Path.home() / ("output_professional.mp4" if self.is_video_output else "output_professional.wav")),
            filt,
        )
        if path:
            self.out_edit.setText(path)

    def _pick_transcript(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Optional transcript file",
            str(Path.home()),
            "Text Files (*.txt);;All Files (*)",
        )
        if path:
            self.transcript_edit.setText(path)

    def values(self) -> dict:
        voice_txt = self.voice_combo.currentText()
        tts_engine = "sapi" if self.tts_engine_combo.currentText().startswith("Offline") else "edge"
        edge_single_chunk = bool(self.edge_single_chunk_chk.isChecked())
        if voice_txt.startswith("Custom"):
            voice_id = self.custom_voice.text().strip() or "en-US-AriaNeural"
        else:
            voice_id = voice_txt.split(" ", 1)[0].strip()
        if tts_engine == "sapi" and not voice_txt.startswith("Custom"):
            voice_id = "__default__"

        profile = self.profile_combo.currentText()
        if profile.startswith("Natural"):
            tts_rate, tts_pitch, tts_volume = "+15%", "+0Hz", "+0%"
            whisper_model, asr_beam_size = "small", 3
            merge_gap, merge_max_duration, merge_max_chars = 0.28, 6.0, 180
            lock_min_rate, lock_max_rate = 0.65, 1.35
        elif profile.startswith("Balanced"):
            tts_rate, tts_pitch, tts_volume = "+20%", "+0Hz", "+0%"
            whisper_model, asr_beam_size = "small", 2
            merge_gap, merge_max_duration, merge_max_chars = 0.20, 5.0, 140
            lock_min_rate, lock_max_rate = 0.60, 1.40
        else:
            tts_rate, tts_pitch, tts_volume = "+25%", "+0Hz", "+0%"
            whisper_model, asr_beam_size = "base", 1
            merge_gap, merge_max_duration, merge_max_chars = 0.12, 3.8, 120
            lock_min_rate, lock_max_rate = 0.55, 1.45

        return {
            "output_path": self.out_edit.text().strip(),
            "transcript_file": self.transcript_edit.text().strip(),
            "tts_engine": tts_engine,
            "edge_single_chunk": edge_single_chunk,
            "voice": voice_id,
            "language": self.lang_edit.text().strip(),
            "auto_translate": self.translate_edit.text().strip(),
            "whisper_model": whisper_model,
            "asr_beam_size": asr_beam_size,
            "tts_rate": tts_rate,
            "tts_pitch": tts_pitch,
            "tts_volume": tts_volume,
            "merge_gap": merge_gap,
            "merge_max_duration": merge_max_duration,
            "merge_max_chars": merge_max_chars,
            "lock_min_rate": lock_min_rate,
            "lock_max_rate": lock_max_rate,
        }


# =============================================================================
#  Playback thread  (position, seek, pause, volume)
# =============================================================================
class PlaybackThread(QThread):
    position_changed = pyqtSignal(float, float)  # elapsed_secs, total_secs
    started_playing  = pyqtSignal(float)          # total_secs
    finished         = pyqtSignal()
    error            = pyqtSignal(str)

    BLOCK = 2048

    def __init__(self, path: str, start_pos: float = 0.0):
        super().__init__()
        self.path        = path
        self.start_pos   = start_pos
        self._volume     = 1.0
        self._stop_flag  = threading.Event()
        self._pause_flag = threading.Event()
        self._pause_flag.set()               # not paused initially
        self._seek_to: float | None = None
        self._lock = threading.Lock()

    # -- controls (call from main thread) -------------------------------------
    def stop(self):
        self._stop_flag.set()
        self._pause_flag.set()   # unblock pause wait

    def pause(self):
        self._pause_flag.clear()

    def resume(self):
        self._pause_flag.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_flag.is_set()

    def seek(self, pos: float):
        with self._lock:
            self._seek_to = max(0.0, min(1.0, pos))
        self._pause_flag.set()   # unblock if paused

    def set_volume(self, vol: float):
        self._volume = max(0.0, min(2.0, vol))

    # -- audio loop -----------------------------------------------------------
    def run(self):
        try:
            data, sr = sf.read(self.path, dtype="float32", always_2d=True)
            total    = len(data)
            silence  = np.zeros((self.BLOCK, data.shape[1]), dtype="float32")
            self.started_playing.emit(total / sr)
            idx = int(self.start_pos * total)

            with sd.OutputStream(samplerate=sr, channels=data.shape[1],
                                  dtype="float32") as stream:
                while idx < total and not self._stop_flag.is_set():

                    # seek
                    with self._lock:
                        if self._seek_to is not None:
                            idx = max(0, min(total - 1, int(self._seek_to * total)))
                            self._seek_to = None

                    # paused: write silence and wait
                    if not self._pause_flag.is_set():
                        stream.write(silence)
                        self.position_changed.emit(idx / sr, total / sr)
                        self._pause_flag.wait(timeout=0.05)
                        continue

                    chunk   = data[idx: idx + self.BLOCK].copy()
                    chunk  *= self._volume
                    stream.write(chunk)
                    idx    += len(chunk)
                    self.position_changed.emit(idx / sr, total / sr)

        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            self.finished.emit()


# =============================================================================
#  Live mode thread  (mic -> enhance -> speaker, with VU levels)
# =============================================================================
class LiveModeThread(QThread):
    status_update = pyqtSignal(str)
    level_update  = pyqtSignal(float, float)   # in_rms, out_rms
    error         = pyqtSignal(str)

    def __init__(self, model, df_state):
        super().__init__()
        self.model    = model
        self.df_state = df_state
        self._running = threading.Event()
        self._running.set()

    def stop(self):
        self._running.clear()

    def run(self):
        try:
            if hasattr(self.model, "reset_h0"):
                self.model.reset_h0(
                    batch_size=1,
                    device=next(self.model.parameters()).device,
                )

            q_in  = queue.Queue(maxsize=40)
            q_out = queue.Queue(maxsize=40)

            def _in_cb(indata, frames, _t, _s):
                q_in.put(indata.copy())

            def _out_cb(outdata, frames, _t, _s):
                try:
                    outdata[:] = q_out.get_nowait()[:frames]
                except queue.Empty:
                    outdata[:] = 0.0

            lvl_ctr = [0]

            with (
                sd.InputStream(samplerate=DF_SR, channels=LIVE_CHANNELS,
                                dtype="float32", blocksize=CHUNK, callback=_in_cb),
                sd.OutputStream(samplerate=DF_SR, channels=LIVE_CHANNELS,
                                 dtype="float32", blocksize=CHUNK, callback=_out_cb),
            ):
                self.status_update.emit(
                    "Live mode active  -- speak into microphone"
                )
                while self._running.is_set():
                    try:
                        raw = q_in.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    audio = torch.from_numpy(raw.T)   # [1, CHUNK]
                    with torch.no_grad():
                        clean = enhance(
                            self.model, self.df_state, audio, pad=True
                        )

                    out_np = clean.numpy().T           # [CHUNK, 1]
                    if out_np.shape[0] < CHUNK:
                        out_np = np.pad(
                            out_np, ((0, CHUNK - out_np.shape[0]), (0, 0))
                        )
                    else:
                        out_np = out_np[:CHUNK]

                    try:
                        q_out.put_nowait(out_np)
                    except queue.Full:
                        pass

                    # emit VU levels every ~10 blocks (~100 ms)
                    lvl_ctr[0] += 1
                    if lvl_ctr[0] >= 10:
                        lvl_ctr[0] = 0
                        in_rms  = float(np.sqrt(np.mean(raw    ** 2))) * 4.0
                        out_rms = float(np.sqrt(np.mean(out_np ** 2))) * 4.0
                        self.level_update.emit(
                            min(in_rms, 1.0), min(out_rms, 1.0)
                        )

        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            self.status_update.emit("Live mode stopped")
            self.level_update.emit(0.0, 0.0)


# =============================================================================
#  Main window
# =============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeepFilterNet -- Audio Enhancer")
        self.setMinimumSize(840, 800)
        self.setAcceptDrops(True)

        self.model       = None
        self.df_state    = None
        self.input_path:  str | None = None
        self.input_video_path: str | None = None
        self.output_path: str | None = None
        self.output_dir:  str        = str(Path.home())

        self._now_playing: str | None      = None   # "original" | "enhanced"
        self._playback:    PlaybackThread | None = None
        self._live_thread: LiveModeThread  | None = None
        self._seeking:     bool = False
        self._pool = QThreadPool.globalInstance()
        self._settings = QSettings("DeepFilterNet", "DeepFilterNet Audio Enhancer")
        self._load_saved_ffmpeg_path()

        self._build_ui()
        self._refresh_ffmpeg_status()
        self._apply_theme()
        self._bind_shortcuts()
        self._load_model()

    def _load_saved_ffmpeg_path(self):
        saved = str(self._settings.value("ffmpeg/path", "")).strip()
        if saved and Path(saved).is_file():
            os.environ["FFMPEG_PATH"] = saved
        elif saved:
            self._settings.remove("ffmpeg/path")

    def _refresh_ffmpeg_status(self):
        ffmpeg = _find_ffmpeg()
        if ffmpeg:
            self._lbl_ffmpeg.setText("FFmpeg ready")
            self._lbl_ffmpeg.setToolTip(ffmpeg)
            self._lbl_ffmpeg.setStyleSheet("color: #a6e3a1;")
        else:
            self._lbl_ffmpeg.setText("FFmpeg not found")
            self._lbl_ffmpeg.setToolTip(
                "Set path manually, or install ffmpeg and add it to PATH."
            )
            self._lbl_ffmpeg.setStyleSheet("color: #f9e2af;")

    # -- drag & drop ----------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            ext = Path(path).suffix.lower()
            if ext in (".wav", ".flac", ".mp3", ".ogg"):
                self.input_video_path = None
                self._load_file(path)
            elif ext == ".mp4":
                self._import_video(path)

    # -- keyboard shortcuts ---------------------------------------------------
    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(
            self._on_load_file
        )
        QShortcut(QKeySequence("Space"), self).activated.connect(
            self._space_key
        )

    def _space_key(self):
        if self._playback and self._playback.isRunning():
            self._on_pause_resume()
        elif self.input_path:
            self._play(original=(self._now_playing != "enhanced"))

    # -- build UI -------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(16, 14, 16, 10)

        # Header
        hdr = QHBoxLayout()
        title = QLabel("DeepFilterNet Audio Enhancer")
        f = QFont()
        f.setPointSize(15)
        f.setBold(True)
        title.setFont(f)
        self._model_status = QLabel("  Loading model...")
        self._model_status.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._model_status)
        root.addLayout(hdr)
        root.addWidget(_hline())

        # File I/O group
        io_group = QGroupBox("File")
        io_lay   = QVBoxLayout(io_group)
        io_lay.setSpacing(6)

        row1 = QHBoxLayout()
        self._btn_load = QPushButton("   Load File  (Ctrl+O)")
        self._btn_load.setFixedHeight(34)
        self._btn_load.clicked.connect(self._on_load_file)
        row1.addWidget(self._btn_load)
        self._btn_load_video = QPushButton("   Import MP4")
        self._btn_load_video.setFixedHeight(34)
        self._btn_load_video.clicked.connect(self._on_load_video)
        row1.addWidget(self._btn_load_video)
        self._lbl_input = QLabel("No file selected  -- or drag and drop here")
        self._lbl_input.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        row1.addWidget(self._lbl_input)
        self._lbl_info = QLabel("")
        self._lbl_info.setObjectName("infoBadge")
        row1.addWidget(self._lbl_info)
        io_lay.addLayout(row1)

        row2 = QHBoxLayout()
        self._btn_out_dir = QPushButton("   Output Folder")
        self._btn_out_dir.setFixedHeight(34)
        self._btn_out_dir.clicked.connect(self._on_select_output_dir)
        row2.addWidget(self._btn_out_dir)
        self._lbl_output_dir = QLabel(self.output_dir)
        self._lbl_output_dir.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        row2.addWidget(self._lbl_output_dir)
        io_lay.addLayout(row2)

        row3 = QHBoxLayout()
        self._btn_ffmpeg = QPushButton("   FFmpeg Path")
        self._btn_ffmpeg.setFixedHeight(34)
        self._btn_ffmpeg.clicked.connect(self._on_pick_ffmpeg)
        row3.addWidget(self._btn_ffmpeg)
        self._lbl_ffmpeg = QLabel("FFmpeg status unknown")
        self._lbl_ffmpeg.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        row3.addWidget(self._lbl_ffmpeg)
        self._btn_ffmpeg_clear = QPushButton("Clear")
        self._btn_ffmpeg_clear.setFixedHeight(34)
        self._btn_ffmpeg_clear.clicked.connect(self._on_clear_ffmpeg)
        row3.addWidget(self._btn_ffmpeg_clear)
        io_lay.addLayout(row3)
        root.addWidget(io_group)

        # Waveform group
        wf_group = QGroupBox("Waveform")
        wf_lay   = QVBoxLayout(wf_group)
        wf_lay.setContentsMargins(6, 6, 6, 6)
        self._waveform = WaveformWidget()
        self._waveform.seek_requested.connect(self._on_waveform_seek)
        wf_lay.addWidget(self._waveform)
        root.addWidget(wf_group)

        # Enhancement group
        enh_group = QGroupBox("Enhancement")
        enh_lay   = QVBoxLayout(enh_group)
        enh_lay.setSpacing(6)

        s_row = QHBoxLayout()
        s_row.addWidget(QLabel("Suppression:"))
        self._slider_strength = QSlider(Qt.Orientation.Horizontal)
        self._slider_strength.setRange(0, 100)
        self._slider_strength.setValue(100)
        self._slider_strength.setToolTip(
            "Noise-reduction strength  (right = maximum)"
        )
        self._slider_strength.valueChanged.connect(self._on_strength_changed)
        s_row.addWidget(self._slider_strength)
        self._lbl_strength = QLabel("Max")
        self._lbl_strength.setFixedWidth(34)
        s_row.addWidget(self._lbl_strength)
        enh_lay.addLayout(s_row)

        self._chk_adaptive = QCheckBox("Adaptive suppression (research)")
        self._chk_adaptive.setToolTip(
            "Frame-wise attenuation controller based on residual/noise dynamics"
        )
        enh_lay.addWidget(self._chk_adaptive)

        b_row = QHBoxLayout()
        self._btn_enhance = QPushButton("  Enhance")
        self._btn_enhance.setFixedHeight(38)
        self._btn_enhance.setEnabled(False)
        self._btn_enhance.clicked.connect(self._on_enhance)
        b_row.addWidget(self._btn_enhance)
        self._btn_analyze = QPushButton("  Analyze")
        self._btn_analyze.setFixedHeight(38)
        self._btn_analyze.setEnabled(False)
        self._btn_analyze.setToolTip(
            "Open a detailed comparison window with 9 plots"
        )
        self._btn_analyze.clicked.connect(self._on_analyze)
        b_row.addWidget(self._btn_analyze)
        self._btn_export_mp4 = QPushButton("  Export Cleaned MP4")
        self._btn_export_mp4.setFixedHeight(38)
        self._btn_export_mp4.setEnabled(False)
        self._btn_export_mp4.setToolTip(
            "Attach enhanced audio back to the imported MP4"
        )
        self._btn_export_mp4.clicked.connect(self._on_export_mp4)
        b_row.addWidget(self._btn_export_mp4)
        self._progress = QProgressBar()
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        b_row.addWidget(self._progress)
        enh_lay.addLayout(b_row)

        p_row = QHBoxLayout()
        self._btn_prof_voice = QPushButton("  Professional Voiceover MP4")
        self._btn_prof_voice.setFixedHeight(38)
        self._btn_prof_voice.setEnabled(False)
        self._btn_prof_voice.setToolTip(
            "Auto-transcribe + neural TTS + duration-locked remux"
        )
        self._btn_prof_voice.clicked.connect(self._on_professional_voiceover)
        p_row.addWidget(self._btn_prof_voice)
        enh_lay.addLayout(p_row)
        root.addWidget(enh_group)

        # Playback group
        pb_group = QGroupBox("Playback")
        pb_lay   = QVBoxLayout(pb_group)
        pb_lay.setSpacing(6)

        btn_row = QHBoxLayout()
        self._btn_play_orig = QPushButton("  Play Original")
        self._btn_play_orig.setFixedHeight(34)
        self._btn_play_orig.setEnabled(False)
        self._btn_play_orig.clicked.connect(lambda: self._play(original=True))
        btn_row.addWidget(self._btn_play_orig)

        self._btn_play_enh = QPushButton("  Play Enhanced")
        self._btn_play_enh.setFixedHeight(34)
        self._btn_play_enh.setEnabled(False)
        self._btn_play_enh.clicked.connect(lambda: self._play(original=False))
        btn_row.addWidget(self._btn_play_enh)

        self._btn_pause = QPushButton("  Pause")
        self._btn_pause.setFixedHeight(34)
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(self._on_pause_resume)
        btn_row.addWidget(self._btn_pause)

        self._btn_stop = QPushButton("  Stop")
        self._btn_stop.setFixedHeight(34)
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_playback)
        btn_row.addWidget(self._btn_stop)
        pb_lay.addLayout(btn_row)

        # Timeline row
        tl_row = QHBoxLayout()
        self._lbl_elapsed = QLabel("0:00.0")
        self._lbl_elapsed.setFixedWidth(46)
        self._lbl_elapsed.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        tl_row.addWidget(self._lbl_elapsed)

        self._timeline = QSlider(Qt.Orientation.Horizontal)
        self._timeline.setRange(0, 10_000)
        self._timeline.setValue(0)
        self._timeline.setEnabled(False)
        self._timeline.sliderPressed.connect(self._on_seek_press)
        self._timeline.sliderReleased.connect(self._on_seek_release)
        tl_row.addWidget(self._timeline)

        self._lbl_total = QLabel("0:00.0")
        self._lbl_total.setFixedWidth(46)
        tl_row.addWidget(self._lbl_total)
        pb_lay.addLayout(tl_row)

        # Volume row
        vol_row = QHBoxLayout()
        vol_row.addWidget(QLabel("Volume:"))
        self._slider_vol = QSlider(Qt.Orientation.Horizontal)
        self._slider_vol.setRange(0, 150)
        self._slider_vol.setValue(100)
        self._slider_vol.setFixedWidth(140)
        self._slider_vol.setToolTip(
            "Playback volume  (100 = original level, max 150%)"
        )
        self._slider_vol.valueChanged.connect(self._on_volume_changed)
        vol_row.addWidget(self._slider_vol)
        self._lbl_vol = QLabel("100%")
        self._lbl_vol.setFixedWidth(38)
        vol_row.addWidget(self._lbl_vol)
        vol_row.addStretch()
        pb_lay.addLayout(vol_row)
        root.addWidget(pb_group)

        # Live mode group
        live_group = QGroupBox("Live Microphone Mode")
        live_lay   = QVBoxLayout(live_group)
        live_lay.setSpacing(6)

        live_top = QHBoxLayout()
        self._btn_live = QPushButton("  Start Live Mode")
        self._btn_live.setFixedHeight(38)
        self._btn_live.setCheckable(True)
        self._btn_live.setEnabled(False)
        self._btn_live.toggled.connect(self._on_live_toggled)
        live_top.addWidget(self._btn_live)
        self._lbl_live_status = QLabel("Idle")
        self._lbl_live_status.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        live_top.addWidget(self._lbl_live_status)
        live_top.addStretch()
        live_lay.addLayout(live_top)

        self._vu = VUMeterWidget()
        live_lay.addWidget(self._vu)
        root.addWidget(live_group)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage(
            "Ready  --  drag & drop audio/video or use Load File / Import MP4"
        )

    # -- theme ----------------------------------------------------------------
    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #45475a;
                border-radius: 6px;
                margin-top: 12px;
                padding: 10px 6px 6px 6px;
                font-weight: bold;
                color: #89b4fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 5px;
                padding: 4px 12px;
            }
            QPushButton:hover   { background-color: #45475a; }
            QPushButton:pressed { background-color: #585b70; }
            QPushButton:disabled { color: #585b70; border-color: #313244; }
            QPushButton:checked {
                background-color: #a6e3a1;
                color: #1e1e2e;
                font-weight: bold;
                border-color: #a6e3a1;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #313244;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                width: 14px;
                height: 14px;
                background: #89b4fa;
                border-radius: 7px;
                margin: -5px 0;
            }
            QSlider::sub-page:horizontal {
                background: #89b4fa;
                border-radius: 2px;
            }
            QSlider::handle:horizontal:disabled { background: #45475a; }
            QProgressBar {
                border: 1px solid #45475a;
                border-radius: 4px;
                background-color: #313244;
                text-align: center;
                color: #cdd6f4;
            }
            QProgressBar::chunk {
                background-color: #89b4fa;
                border-radius: 3px;
            }
            QLabel           { color: #cdd6f4; }
            QLabel#infoBadge {
                color: #a6adc8;
                font-size: 11px;
                padding: 2px 7px;
                border: 1px solid #45475a;
                border-radius: 4px;
            }
            QStatusBar {
                color: #a6adc8;
                border-top: 1px solid #313244;
            }
            QFrame[frameShape="4"] { color: #45475a; }
        """)

    # -- model loading --------------------------------------------------------
    def _load_model(self):
        self._loader = ModelLoader()
        self._loader.loaded.connect(self._on_model_loaded)
        self._loader.failed.connect(self._on_model_failed)
        self._loader.start()

    @pyqtSlot(object, object)
    def _on_model_loaded(self, model, df_state):
        self.model    = model
        self.df_state = df_state
        self._model_status.setText("DeepFilterNet3  48 kHz")
        self._model_status.setStyleSheet("color: #a6e3a1; font-size: 12px;")
        self._btn_live.setEnabled(True)
        self._update_enhance_btn()
        self._status.showMessage("Model ready")

    @pyqtSlot(str)
    def _on_model_failed(self, tb: str):
        self._model_status.setText("Model failed to load")
        self._model_status.setStyleSheet("color: #f38ba8;")
        QMessageBox.critical(self, "Model Load Error", tb)

    # -- file I/O -------------------------------------------------------------
    def _on_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Audio File", str(Path.home()),
            "Audio Files (*.wav *.flac *.mp3 *.ogg);;All Files (*)",
        )
        if path:
            self.input_video_path = None
            self._load_file(path)

    def _on_load_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select MP4 Video", str(Path.home()),
            "Video Files (*.mp4);;All Files (*)",
        )
        if path:
            self._import_video(path)

    def _import_video(self, video_path: str):
        stem = Path(video_path).stem
        audio_path = str(Path(self.output_dir) / f"{stem}_source.wav")
        self._progress.setValue(0)
        self._btn_load.setEnabled(False)
        self._btn_load_video.setEnabled(False)
        self._btn_enhance.setEnabled(False)
        self._btn_export_mp4.setEnabled(False)
        self._btn_prof_voice.setEnabled(False)
        self._status.showMessage("Extracting audio from MP4...")

        worker = VideoExtractWorker(video_path, audio_path)
        worker.signals.progress.connect(self._progress.setValue)
        worker.signals.result.connect(
            lambda p: self._on_video_import_done(video_path, p)
        )
        worker.signals.error.connect(self._on_video_import_error)
        worker.signals.finished.connect(
            lambda: (
                self._btn_load.setEnabled(True),
                self._btn_load_video.setEnabled(True),
                self._update_enhance_btn(),
            )
        )
        self._pool.start(worker)

    def _on_video_import_done(self, video_path: str, audio_path: str):
        self.input_video_path = video_path
        self._load_file(audio_path)
        self._status.showMessage("MP4 imported. Audio extracted and ready to enhance.")

    @pyqtSlot(str)
    def _on_video_import_error(self, tb: str):
        self._status.showMessage("MP4 import failed")
        QMessageBox.critical(self, "Video Import Error", tb)

    def _load_file(self, path: str):
        self._stop_playback(wait=True)
        self.input_path  = path
        self.output_path = None
        self._now_playing = None
        self._lbl_input.setText(Path(path).name)
        self._lbl_input.setToolTip(path)
        self._lbl_info.setText("")
        self._btn_play_orig.setEnabled(True)
        self._btn_play_enh.setEnabled(False)
        self._btn_analyze.setEnabled(False)
        self._btn_export_mp4.setEnabled(False)
        self._btn_prof_voice.setEnabled(self.input_path is not None)
        self._timeline.setValue(0)
        self._timeline.setEnabled(False)
        self._lbl_elapsed.setText("0:00.0")
        self._lbl_total.setText("0:00.0")
        self._progress.setValue(0)
        self._waveform.reset()
        self._update_enhance_btn()
        self._status.showMessage(f"Loaded: {path}")

        ldr = WaveformLoader(path, "original")
        ldr.signals.result.connect(self._on_waveform_loaded)
        ldr.signals.error.connect(lambda _: None)
        self._pool.start(ldr)

    def _on_select_output_dir(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", self.output_dir
        )
        if folder:
            self.output_dir = folder
            self._lbl_output_dir.setText(folder)
            self._lbl_output_dir.setToolTip(folder)

    def _on_pick_ffmpeg(self):
        start_dir = str(Path.home())
        saved = str(self._settings.value("ffmpeg/path", "")).strip()
        if saved and Path(saved).exists():
            start_dir = str(Path(saved).parent)

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ffmpeg executable",
            start_dir,
            "Executable (ffmpeg.exe ffmpeg);;All Files (*)",
        )
        if not path:
            return

        if not Path(path).is_file():
            QMessageBox.warning(self, "FFmpeg Path", "Selected file does not exist.")
            return

        try:
            _run_ffmpeg([path, "-version"])
        except Exception as e:
            QMessageBox.critical(
                self,
                "FFmpeg Path",
                f"Selected file is not a working ffmpeg executable.\n\n{e}",
            )
            return

        os.environ["FFMPEG_PATH"] = path
        self._settings.setValue("ffmpeg/path", path)
        self._refresh_ffmpeg_status()
        self._status.showMessage("FFmpeg path saved")

    def _on_clear_ffmpeg(self):
        self._settings.remove("ffmpeg/path")
        os.environ.pop("FFMPEG_PATH", None)
        self._refresh_ffmpeg_status()
        self._status.showMessage("FFmpeg custom path cleared")

    def _update_enhance_btn(self):
        self._btn_enhance.setEnabled(
            self.input_path is not None and self.model is not None
        )

    def _append_enhancement_log(self, meta: dict):
        def _num(v, nd=4):
            if isinstance(v, (int, float)) and np.isfinite(v):
                return f"{float(v):.{nd}f}"
            return ""

        log_path = Path(self.output_dir) / "enhancement_metrics.csv"
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": str(meta.get("mode", "")),
            "input_path": str(meta.get("input_path", self.input_path or "")),
            "output_path": str(meta.get("out_path", self.output_path or "")),
            "input_video_path": str(self.input_video_path or ""),
            "runtime_sec": _num(meta.get("runtime_sec"), 3),
            "snr_proxy_db": _num(meta.get("snr_proxy_db"), 3),
            "base_atten_db": _num(meta.get("base_atten_db"), 3),
            "atten_mean_db": _num(meta.get("atten_mean_db"), 3),
            "atten_min_db": _num(meta.get("atten_min_db"), 3),
            "atten_max_db": _num(meta.get("atten_max_db"), 3),
        }
        cols = list(row.keys())
        write_header = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_header:
                w.writeheader()
            w.writerow(row)

    # -- waveform -------------------------------------------------------------
    @pyqtSlot(object)
    def _on_waveform_loaded(self, payload):
        which, path, info = payload
        if which == "original":
            if path != self.input_path:
                return   # stale
            self._waveform.set_original(info["peaks"])
            dur = info["duration"]
            sr  = info["sr"]
            ch  = info["channels"]
            self._lbl_info.setText(
                f"{_fmt_time(dur)}  "
                f"{sr // 1000}kHz  "
                f"{'Mono' if ch == 1 else 'Stereo'}"
            )
            self._lbl_total.setText(_fmt_time(dur))
        else:
            if path != self.output_path:
                return   # stale
            self._waveform.set_enhanced(info["peaks"])

    @pyqtSlot(float)
    def _on_waveform_seek(self, pos: float):
        self._timeline.setValue(int(pos * self._timeline.maximum()))
        self._waveform.set_position(pos)
        if self._playback and self._playback.isRunning():
            self._playback.seek(pos)

    # -- suppression slider ---------------------------------------------------
    def _on_strength_changed(self, value: int):
        for rng, lbl in (
            (range(0,  20), "Min"),
            (range(20, 45), "Low"),
            (range(45, 70), "Mid"),
            (range(70, 90), "High"),
        ):
            if value in rng:
                self._lbl_strength.setText(lbl)
                return
        self._lbl_strength.setText("Max")

    def _get_atten_lim(self) -> float | None:
        v = self._slider_strength.value()
        if v >= 100:
            return None
        return 30.0 * (1.0 - v / 100.0)

    # -- enhancement ----------------------------------------------------------
    def _on_enhance(self):
        if not self.input_path or not self.model:
            return
        inp = Path(self.input_path)
        self.output_path = str(
            Path(self.output_dir) / f"{inp.stem}_enhanced{inp.suffix}"
        )
        self._progress.setValue(0)
        self._btn_enhance.setEnabled(False)
        self._btn_play_enh.setEnabled(False)
        self._btn_export_mp4.setEnabled(False)
        self._waveform.clear_enhanced()
        mode = "adaptive" if self._chk_adaptive.isChecked() else "fixed"
        self._status.showMessage(f"Enhancing... ({mode} suppression)")

        worker = EnhanceWorker(
            self.model, self.df_state,
            self.input_path, self.output_path,
            atten_lim_db=self._get_atten_lim(),
            adaptive=self._chk_adaptive.isChecked(),
        )
        worker.signals.progress.connect(self._progress.setValue)
        worker.signals.result.connect(self._on_enhance_done)
        worker.signals.error.connect(self._on_enhance_error)
        worker.signals.finished.connect(
            lambda: self._btn_enhance.setEnabled(
                self.input_path is not None and self.model is not None
            )
        )
        self._pool.start(worker)

    @pyqtSlot(object)
    def _on_enhance_done(self, payload):
        if isinstance(payload, dict):
            meta = payload
            out_path = str(payload.get("out_path", ""))
        else:
            out_path = str(payload)
            meta = {
                "out_path": out_path,
                "input_path": self.input_path or "",
                "mode": "fixed",
            }
        if not out_path:
            self._status.showMessage("Enhancement finished, but output path is missing")
            return

        self.output_path = out_path
        self._btn_play_enh.setEnabled(True)
        self._btn_analyze.setEnabled(True)
        self._btn_export_mp4.setEnabled(self.input_video_path is not None)
        try:
            self._append_enhancement_log(meta)
            self._status.showMessage(
                "Saved: "
                f"{out_path} | mode={meta.get('mode', '')} | "
                f"SNR*={meta.get('snr_proxy_db', float('nan')):.2f} dB"
            )
        except Exception:
            self._status.showMessage(f"Saved: {out_path} (log write failed)")

        ldr = WaveformLoader(out_path, "enhanced")
        ldr.signals.result.connect(self._on_waveform_loaded)
        ldr.signals.error.connect(lambda _: None)
        self._pool.start(ldr)

    def _on_export_mp4(self):
        if not self.input_video_path:
            QMessageBox.information(
                self, "Export MP4",
                "Import an MP4 first, then enhance audio before exporting."
            )
            return
        if not self.output_path or not os.path.isfile(self.output_path):
            QMessageBox.warning(
                self, "Export MP4",
                "Enhanced audio not found. Run Enhance first."
            )
            return

        default_out = str(
            Path(self.output_dir) / f"{Path(self.input_video_path).stem}_cleaned.mp4"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Cleaned MP4", default_out,
            "Video Files (*.mp4);;All Files (*)",
        )
        if not out_path:
            return

        self._progress.setValue(0)
        self._btn_export_mp4.setEnabled(False)
        self._status.showMessage("Exporting cleaned MP4...")

        worker = VideoRemuxWorker(self.input_video_path, self.output_path, out_path)
        worker.signals.progress.connect(self._progress.setValue)
        worker.signals.result.connect(self._on_export_mp4_done)
        worker.signals.error.connect(self._on_export_mp4_error)
        worker.signals.finished.connect(
            lambda: self._btn_export_mp4.setEnabled(
                self.input_video_path is not None and self.output_path is not None
            )
        )
        self._pool.start(worker)

    def _on_professional_voiceover(self):
        if not self.input_path:
            QMessageBox.information(
                self,
                "Professional Voiceover",
                "Load an audio file or import an MP4 first.",
            )
            return

        is_video_input = self.input_video_path is not None
        input_media = self.input_video_path if is_video_input else self.input_path

        if is_video_input:
            default_out = str(Path(self.output_dir) / f"{Path(input_media).stem}_professional.mp4")
        else:
            default_out = str(Path(self.output_dir) / f"{Path(input_media).stem}_professional.wav")

        dlg = ProfessionalVoiceoverDialog(default_out, is_video_output=is_video_input, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        vals = dlg.values()
        out_path = vals["output_path"]
        if not out_path:
            QMessageBox.warning(self, "Professional Voiceover", "Output path is required.")
            return

        work_dir = str(Path(self.output_dir) / "outputs_professional_voiceover")

        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._btn_prof_voice.setEnabled(False)
        self._status.showMessage("Building professional voiceover... [1/5 setup]")

        worker = ProfessionalVoiceoverWorker(
            input_media=input_media,
            output_media=out_path,
            is_video_input=is_video_input,
            transcript_file=vals["transcript_file"],
            tts_engine=vals["tts_engine"],
            voice=vals["voice"],
            language=vals["language"],
            work_dir=work_dir,
            whisper_model=vals["whisper_model"],
            asr_beam_size=vals["asr_beam_size"],
            tts_rate=vals["tts_rate"],
            tts_pitch=vals["tts_pitch"],
            tts_volume=vals["tts_volume"],
            merge_gap=vals["merge_gap"],
            merge_max_duration=vals["merge_max_duration"],
            merge_max_chars=vals["merge_max_chars"],
            edge_single_chunk=vals["edge_single_chunk"],
            lock_min_rate=vals["lock_min_rate"],
            lock_max_rate=vals["lock_max_rate"],
            auto_translate=vals.get("auto_translate", ""),
        )
        worker.signals.progress.connect(self._on_professional_voiceover_progress)
        worker.signals.progress.connect(self._progress.setValue)
        worker.signals.result.connect(self._on_professional_voiceover_done)
        worker.signals.error.connect(self._on_professional_voiceover_error)
        worker.signals.finished.connect(self._on_professional_voiceover_finished)
        self._pool.start(worker)

    @pyqtSlot(int)
    def _on_professional_voiceover_progress(self, value: int):
        if value < 20:
            self._status.showMessage("Professional voiceover: [1/5] extracting source audio")
        elif value < 45:
            self._status.showMessage("Professional voiceover: [2/5] transcribing speech")
        elif value < 70:
            self._status.showMessage("Professional voiceover: [3/5] synthesizing TTS voice")
        elif value < 98:
            self._status.showMessage("Professional voiceover: [4/5] duration-lock + render output")
        else:
            self._status.showMessage("Professional voiceover: [5/5] finalizing")

    @pyqtSlot(object)
    def _on_professional_voiceover_done(self, payload):
        out_path = str(payload.get("out_path", "")) if isinstance(payload, dict) else str(payload)
        if not out_path:
            self._status.showMessage("Professional voiceover finished, but no output path returned")
            return
        self._status.showMessage(f"Professional voiceover saved: {out_path}")
        QMessageBox.information(self, "Professional Voiceover", f"Saved:\n{out_path}")

    @pyqtSlot(str)
    def _on_professional_voiceover_error(self, tb: str):
        self._status.showMessage("Professional voiceover failed")
        QMessageBox.critical(self, "Professional Voiceover Error", tb)

    def _on_professional_voiceover_finished(self):
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._btn_prof_voice.setEnabled(self.input_path is not None)

    @pyqtSlot(object)
    def _on_export_mp4_done(self, out_path):
        out_path = str(out_path)
        self._status.showMessage(f"Cleaned MP4 saved: {out_path}")
        QMessageBox.information(self, "Export Complete", f"Saved:\n{out_path}")

    @pyqtSlot(str)
    def _on_export_mp4_error(self, tb: str):
        self._status.showMessage("MP4 export failed")
        QMessageBox.critical(self, "MP4 Export Error", tb)

    def _on_analyze(self):
        if not self.input_path or not self.output_path:
            return
        if not os.path.isfile(self.output_path):
            QMessageBox.warning(self, "Analyze",
                                "Enhanced file not found. Run Enhance first.")
            return
        self._btn_analyze.setEnabled(False)
        self._status.showMessage("Computing analysis...")
        w = AnalysisWorker(self.input_path, self.output_path)
        w.signals.result.connect(self._on_analysis_ready)
        w.signals.error.connect(self._on_analysis_error)
        w.signals.finished.connect(
            lambda: self._btn_analyze.setEnabled(
                self.output_path is not None
            )
        )
        self._pool.start(w)

    @pyqtSlot(object)
    def _on_analysis_ready(self, data: dict):
        self._status.showMessage("Analysis ready")
        orig_name = Path(self.input_path).name
        enh_name  = Path(self.output_path).name
        dlg = AnalysisWindow(data, orig_name, enh_name, parent=self)
        dlg.exec()

    @pyqtSlot(str)
    def _on_analysis_error(self, tb: str):
        self._status.showMessage("Analysis failed")
        QMessageBox.critical(self, "Analysis Error", tb)

    @pyqtSlot(str)
    def _on_enhance_error(self, tb: str):
        self._status.showMessage("Enhancement failed")
        QMessageBox.critical(self, "Enhancement Error", tb)

    # -- playback -------------------------------------------------------------
    def _play(self, original: bool, start_pos: float = 0.0):
        path = self.input_path if original else self.output_path
        if not path or not os.path.isfile(path):
            QMessageBox.warning(self, "Playback", "File not found.")
            return
        self._stop_playback(wait=True)
        self._now_playing = "original" if original else "enhanced"
        self._playback    = PlaybackThread(path, start_pos=start_pos)
        self._playback.position_changed.connect(self._on_position_changed)
        self._playback.started_playing.connect(self._on_playback_started)
        self._playback.finished.connect(self._on_playback_done)
        self._playback.error.connect(
            lambda tb: QMessageBox.critical(self, "Playback Error", tb)
        )
        self._playback.set_volume(self._slider_vol.value() / 100.0)
        self._playback.start()
        self._timeline.setEnabled(True)
        self._btn_pause.setEnabled(True)
        self._btn_stop.setEnabled(True)
        self._btn_pause.setText("  Pause")
        label = "original" if original else "enhanced"
        self._status.showMessage(
            f"Playing {label}...  [Space] pause/resume  |  click waveform to seek"
        )

    @pyqtSlot(float)
    def _on_playback_started(self, total_secs: float):
        if self.sender() is not self._playback:
            return
        self._lbl_total.setText(_fmt_time(total_secs))

    @pyqtSlot(float, float)
    def _on_position_changed(self, elapsed: float, total: float):
        if self.sender() is not self._playback:
            return
        frac = (elapsed / total) if total > 0 else 0.0
        self._waveform.set_position(frac)
        if not self._seeking and total > 0:
            self._timeline.setValue(int(frac * self._timeline.maximum()))
        self._lbl_elapsed.setText(_fmt_time(elapsed))

    def _on_seek_press(self):
        self._seeking = True

    def _on_seek_release(self):
        pos = self._timeline.value() / self._timeline.maximum()
        self._seeking = False
        self._waveform.set_position(pos)
        if self._playback and self._playback.isRunning():
            self._playback.seek(pos)

    def _on_pause_resume(self):
        if not self._playback:
            return
        if self._playback.is_paused:
            self._playback.resume()
            self._btn_pause.setText("  Pause")
            self._status.showMessage(f"Playing {self._now_playing}...")
        else:
            self._playback.pause()
            self._btn_pause.setText("  Resume")
            self._status.showMessage("Paused  --  [Space] to resume")

    def _stop_playback(self, wait: bool = False):
        if self._playback and self._playback.isRunning():
            self._playback.stop()
            if wait:
                self._playback.wait(2000)
        self._btn_pause.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_pause.setText("  Pause")

    def _on_playback_done(self):
        if self.sender() is not self._playback:
            return
        self._playback = None
        self._now_playing = None
        self._btn_pause.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_pause.setText("  Pause")
        self._waveform.set_position(0.0)
        self._timeline.setValue(0)
        self._lbl_elapsed.setText("0:00.0")
        self._status.showMessage("Playback finished")

    # -- volume ---------------------------------------------------------------
    def _on_volume_changed(self, value: int):
        self._lbl_vol.setText(f"{value}%")
        if self._playback:
            self._playback.set_volume(value / 100.0)

    # -- live mode ------------------------------------------------------------
    @pyqtSlot(bool)
    def _on_live_toggled(self, checked: bool):
        if checked:
            if not self.model:
                self._btn_live.setChecked(False)
                return
            self._stop_playback()
            self._live_thread = LiveModeThread(self.model, self.df_state)
            self._live_thread.status_update.connect(self._lbl_live_status.setText)
            self._live_thread.status_update.connect(self._status.showMessage)
            self._live_thread.level_update.connect(self._vu.set_levels)
            self._live_thread.error.connect(self._on_live_error)
            self._live_thread.finished.connect(self._on_live_stopped)
            self._live_thread.start()
            self._btn_live.setText("  Stop Live Mode")
        else:
            if self._live_thread and self._live_thread.isRunning():
                self._live_thread.stop()
                self._live_thread.wait(3000)

    def _on_live_stopped(self):
        self._btn_live.setChecked(False)
        self._btn_live.setText("  Start Live Mode")
        self._vu.set_levels(0.0, 0.0)

    @pyqtSlot(str)
    def _on_live_error(self, tb: str):
        self._btn_live.setChecked(False)
        self._btn_live.setText("  Start Live Mode")
        QMessageBox.critical(self, "Live Mode Error", tb)

    # -- window close ---------------------------------------------------------
    def closeEvent(self, event):
        if self._live_thread and self._live_thread.isRunning():
            self._live_thread.stop()
            self._live_thread.wait(3000)
        self._stop_playback(wait=True)
        super().closeEvent(event)


# ---------------------------------------------------------------------------
def _hline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFrameShadow(QFrame.Shadow.Sunken)
    return line


# ===========================================================================
def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("DeepFilterNet Audio Enhancer")
    app.setOrganizationName("DeepFilterNet")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
