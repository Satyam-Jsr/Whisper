#!/usr/bin/env python3
"""
Duration-locked voiceover pipeline (research prototype).

Given:
  1) A source MP4 (with original timing)
  2) A generated/professional voiceover WAV/MP3/FLAC

This script builds an aligned voiceover track by matching speech-segment durations
of the source audio, then remuxes it back into the MP4.

Pipeline:
  source.mp4 -> extract source wav (48k mono)
  voiceover.* -> extract wav (48k mono)
  VAD-like segment detection (energy-based)
  duration-locked placement per source speech segment
  aligned wav -> remux to output mp4

Note:
  This is designed as a practical major-novelty prototype. It is intentionally
  dependency-light (numpy + soundfile + ffmpeg) to keep reproducibility high.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


SR = 48_000


@dataclass
class Segment:
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def _find_ffmpeg() -> str | None:
    env = os.environ.get("FFMPEG_PATH", "").strip().strip('"')
    if env:
        p = Path(env)
        if p.is_file():
            return str(p)
        if p.is_dir():
            for rel in ("ffmpeg.exe", "ffmpeg", os.path.join("bin", "ffmpeg.exe")):
                c = p / rel
                if c.is_file():
                    return str(c)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    home = Path.home()
    candidates = [
        home / ".stacher" / "ffmpeg.exe",
        home / "ffmpeg" / "bin" / "ffmpeg.exe",
        Path.cwd() / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _run_ffmpeg(args: list[str]) -> None:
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


def _to_wav_mono_48k(ffmpeg: str, src: Path, dst_wav: Path) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ])


def _detect_speech_segments(
    x: np.ndarray,
    sr: int = SR,
    min_speech_s: float = 0.12,
    min_sil_s: float = 0.08,
    thr_db_offset: float = 8.0,
) -> list[Segment]:
    """Energy-based speech segmentation with temporal smoothing."""
    if len(x) == 0:
        return []

    frame = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    n_fr = 1 + max(0, (len(x) - frame) // hop)
    if n_fr <= 1:
        return [Segment(0, len(x))]

    rms = np.empty(n_fr, dtype=np.float64)
    for i in range(n_fr):
        s = i * hop
        fr = x[s:s + frame]
        rms[i] = np.sqrt(np.mean(fr * fr) + 1e-12)

    db = 20.0 * np.log10(rms + 1e-12)
    noise_floor = np.percentile(db, 20)
    thr = noise_floor + float(thr_db_offset)
    voiced = db > thr

    # Smooth binary activity to reduce flicker.
    min_speech_fr = max(1, int(float(min_speech_s) / (hop / sr)))
    min_sil_fr = max(1, int(float(min_sil_s) / (hop / sr)))

    def _remove_short_true(mask: np.ndarray, min_len: int) -> np.ndarray:
        out = mask.copy()
        i = 0
        n = len(out)
        while i < n:
            if not out[i]:
                i += 1
                continue
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_len:
                out[i:j] = False
            i = j
        return out

    def _fill_short_false(mask: np.ndarray, max_len: int) -> np.ndarray:
        out = mask.copy()
        i = 0
        n = len(out)
        while i < n:
            if out[i]:
                i += 1
                continue
            j = i
            while j < n and not out[j]:
                j += 1
            if (j - i) <= max_len:
                left = i - 1 >= 0 and out[i - 1]
                right = j < n and out[j]
                if left and right:
                    out[i:j] = True
            i = j
        return out

    voiced = _remove_short_true(voiced, min_speech_fr)
    voiced = _fill_short_false(voiced, min_sil_fr)

    segs: list[Segment] = []
    i = 0
    while i < n_fr:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n_fr and voiced[j]:
            j += 1
        s = i * hop
        e = min(len(x), j * hop + frame)
        if e - s > int(0.08 * sr):
            segs.append(Segment(s, e))
        i = j

    if not segs:
        return [Segment(0, len(x))]
    return segs


def _concat_segments(x: np.ndarray, segs: list[Segment]) -> np.ndarray:
    parts = [x[s.start:s.end] for s in segs if s.length > 0]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32, copy=False)


def _time_stretch_linear(x: np.ndarray, out_len: int) -> np.ndarray:
    """Length-match by interpolation (prototype)."""
    if out_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(x) == 0:
        return np.zeros(out_len, dtype=np.float32)
    if len(x) == out_len:
        return x.astype(np.float32, copy=False)

    src_idx = np.linspace(0.0, len(x) - 1, num=len(x), dtype=np.float64)
    dst_idx = np.linspace(0.0, len(x) - 1, num=out_len, dtype=np.float64)
    y = np.interp(dst_idx, src_idx, x.astype(np.float64, copy=False))
    return y.astype(np.float32)


def _duration_locked_track(
    source_audio: np.ndarray,
    voice_audio: np.ndarray,
    sr: int = SR,
    min_rate: float = 0.85,
    max_rate: float = 1.18,
):
    source_segs = _detect_speech_segments(
        source_audio,
        sr,
        min_speech_s=0.16,
        min_sil_s=0.16,
        thr_db_offset=6.0,
    )
    voice_segs = _detect_speech_segments(
        voice_audio,
        sr,
        min_speech_s=0.10,
        min_sil_s=0.10,
        thr_db_offset=5.5,
    )

    voice_pool = _concat_segments(voice_audio, voice_segs)
    if len(voice_pool) == 0:
        voice_pool = voice_audio

    ref_durs = np.array([s.length for s in source_segs], dtype=np.int64)
    total_ref = int(ref_durs.sum())
    if total_ref <= 0:
        return np.zeros_like(source_audio), source_segs

    # Allocate generated speech budget proportional to source speech durations.
    total_voice = max(1, len(voice_pool))
    alloc = np.maximum(1, np.round(ref_durs / total_ref * total_voice).astype(np.int64))
    diff = int(total_voice - alloc.sum())
    if diff != 0:
        order = np.argsort(-ref_durs)
        k = 0
        while diff != 0 and len(order) > 0:
            idx = int(order[k % len(order)])
            if diff > 0:
                alloc[idx] += 1
                diff -= 1
            elif alloc[idx] > 1:
                alloc[idx] -= 1
                diff += 1
            k += 1
            if k > 10 * len(order):
                break

    out = np.zeros_like(source_audio, dtype=np.float32)
    fade = int(0.012 * sr)

    # Prefer segment-to-segment mapping when voice VAD finds enough stable chunks.
    use_seg_map = len(voice_segs) >= max(2, len(source_segs) // 2)
    if use_seg_map:
        src_len = np.array([s.length for s in source_segs], dtype=np.float64)
        voc_len = np.array([s.length for s in voice_segs], dtype=np.float64)
        src_mid = (np.cumsum(src_len) - 0.5 * src_len) / max(1.0, src_len.sum())
        voc_mid = (np.cumsum(voc_len) - 0.5 * voc_len) / max(1.0, voc_len.sum())
        seg_map = np.searchsorted(voc_mid, src_mid, side="left")
        seg_map = np.clip(seg_map, 0, len(voice_segs) - 1)
    else:
        cursor = 0

    for i, seg in enumerate(source_segs):
        if use_seg_map:
            vseg = voice_segs[int(seg_map[i])]
            # Keep small context around detected voice boundaries to avoid clipped phonemes.
            pad = int(0.02 * sr)
            vs = max(0, vseg.start - pad)
            ve = min(len(voice_audio), vseg.end + pad)
            chunk = voice_audio[vs:ve]
        else:
            a_len = int(alloc[i])
            chunk = voice_pool[cursor: cursor + a_len]
            cursor += a_len

        if len(chunk) == 0:
            continue

        target_len = seg.length
        ratio = target_len / max(1, len(chunk))
        ratio = float(np.clip(ratio, min_rate, max_rate))
        stretched_len = max(1, int(round(len(chunk) * ratio)))
        y = _time_stretch_linear(chunk, stretched_len)

        # If requested target is still larger/smaller than the bounded stretch,
        # fit with gentle pad/trim to avoid robotic artifacts from extreme warps.
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        elif len(y) > target_len:
            y = y[:target_len]

        # short cosine fades to reduce clicks
        if len(y) > 2 * fade and fade > 0:
            w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float32))
            y[:fade] *= w
            y[-fade:] *= w[::-1]

        out[seg.start:seg.end] += y

    out = np.clip(out, -1.0, 1.0)
    return out, source_segs


def _remux_video(ffmpeg: str, video_in: Path, audio_wav: Path, video_out: Path) -> None:
    video_out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        ffmpeg,
        "-y",
        "-i",
        str(video_in),
        "-i",
        str(audio_wav),
        "-map",
        "0:v?",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(video_out),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description="Duration-locked voiceover for MP4")
    parser.add_argument("--input-video", required=True, help="Path to source MP4")
    parser.add_argument("--voiceover-audio", required=True, help="Path to generated/professional voice audio")
    parser.add_argument("--output-video", required=True, help="Output MP4 path")
    parser.add_argument("--work-dir", default="./outputs_duration_lock", help="Temporary/intermediate directory")
    parser.add_argument("--min-rate", type=float, default=0.85, help="Minimum local stretch ratio")
    parser.add_argument("--max-rate", type=float, default=1.18, help="Maximum local stretch ratio")
    args = parser.parse_args()

    if args.min_rate <= 0 or args.max_rate <= 0 or args.min_rate > args.max_rate:
        raise RuntimeError("Invalid rate bounds. Ensure 0 < min-rate <= max-rate.")

    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg not found. Set FFMPEG_PATH or add ffmpeg to PATH before running."
        )

    input_video = Path(args.input_video).expanduser().resolve()
    voice_audio = Path(args.voiceover_audio).expanduser().resolve()
    output_video = Path(args.output_video).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if not input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    if not voice_audio.is_file():
        raise FileNotFoundError(f"Voiceover audio not found: {voice_audio}")

    source_wav = work_dir / f"{input_video.stem}_source.wav"
    voice_wav = work_dir / f"{voice_audio.stem}_voice.wav"
    aligned_wav = work_dir / f"{input_video.stem}_duration_locked.wav"

    print("[1/5] Extracting source audio...")
    _to_wav_mono_48k(ffmpeg, input_video, source_wav)

    print("[2/5] Preparing voiceover audio...")
    _to_wav_mono_48k(ffmpeg, voice_audio, voice_wav)

    print("[3/5] Loading waveforms...")
    src, sr1 = sf.read(source_wav, dtype="float32", always_2d=True)
    voc, sr2 = sf.read(voice_wav, dtype="float32", always_2d=True)
    if sr1 != SR or sr2 != SR:
        raise RuntimeError(f"Unexpected sample rate(s): src={sr1}, voice={sr2}")

    src_m = src.mean(axis=1)
    voc_m = voc.mean(axis=1)

    print("[4/5] Building duration-locked track...")
    aligned, segs = _duration_locked_track(
        src_m,
        voc_m,
        SR,
        min_rate=args.min_rate,
        max_rate=args.max_rate,
    )
    sf.write(aligned_wav, aligned, SR)

    print("[5/5] Remuxing output MP4...")
    _remux_video(ffmpeg, input_video, aligned_wav, output_video)

    total_speech = sum(s.length for s in segs) / SR
    print("Done")
    print(f"  input_video : {input_video}")
    print(f"  output_video: {output_video}")
    print(f"  speech_segs : {len(segs)}")
    print(f"  speech_dur  : {total_speech:.2f}s")
    print(f"  aligned_wav : {aligned_wav}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
