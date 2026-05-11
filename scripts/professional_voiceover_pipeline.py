#!/usr/bin/env python3
"""
Professional voiceover pipeline for MP4.

End-to-end flow:
1) Extract source audio from MP4
2) Transcribe timestamped segments (faster-whisper)
3) Generate neural TTS per segment (edge-tts)
4) Segment-level duration lock and timeline placement
5) Remux aligned voiceover into MP4

This script is designed as a practical research pipeline for the "major novelty"
track and keeps reproducible intermediates in a work directory.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


SR = 48_000


@dataclass
class TimedText:
    start_s: float
    end_s: float
    text: str


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "Command failed"
        raise RuntimeError(msg)


def _require_module(name: str, install_hint: str):
    try:
        __import__(name)
    except Exception as e:
        raise RuntimeError(
            f"Missing Python package '{name}'. Install with: {install_hint}"
        ) from e


def _ffmpeg_cmd() -> str:
    return os.environ.get("FFMPEG_PATH", "ffmpeg")


def _to_wav_mono_48k(src: Path, out_wav: Path, allow_video: bool = True) -> None:
    ffmpeg = _ffmpeg_cmd()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-i", str(src)]
    if allow_video:
        cmd += ["-vn"]
    cmd += ["-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav)]
    _run(cmd)


def _remux_video(video_in: Path, audio_wav: Path, output_video: Path) -> None:
    ffmpeg = _ffmpeg_cmd()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    _run([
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
        str(output_video),
    ])


def _export_audio(audio_wav: Path, output_audio: Path) -> None:
    ffmpeg = _ffmpeg_cmd()
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg,
        "-y",
        "-i",
        str(audio_wav),
        str(output_audio),
    ])


def _auto_transcribe_segments(
    source_wav: Path,
    model_size: str,
    language: str | None,
    beam_size: int,
) -> list[TimedText]:
    _require_module("faster_whisper", "pip install faster-whisper")
    faster_whisper = importlib.import_module("faster_whisper")
    WhisperModel = faster_whisper.WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    seg_iter, _info = model.transcribe(
        str(source_wav),
        language=language,
        beam_size=max(1, int(beam_size)),
        best_of=max(1, int(beam_size)),
        vad_filter=True,
        condition_on_previous_text=True,
        temperature=0.0,
    )

    out: list[TimedText] = []
    for seg in seg_iter:
        t = (seg.text or "").strip()
        if t:
            out.append(TimedText(float(seg.start), float(seg.end), t))
    if not out:
        raise RuntimeError("Auto-transcription produced empty text.")
    return out


def _read_transcript_lines(path: Path) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise RuntimeError("Transcript file is empty.")
    return lines


def _redistribute_script_across_segments(
    segs: list[TimedText],
    lines: list[str],
) -> list[TimedText]:
    """Force transcript words to match segment timeline when line count differs."""
    if not segs:
        return []
    script = " ".join(ln.strip() for ln in lines if ln.strip())
    words = script.split()
    if not words:
        return list(segs)

    n = len(segs)
    m = len(words)
    durs = np.asarray([max(0.01, s.end_s - s.start_s) for s in segs], dtype=np.float64)
    total = float(durs.sum())
    if total <= 0:
        durs = np.ones(n, dtype=np.float64)
        total = float(n)

    target = durs / total * float(m)
    counts = np.floor(target).astype(np.int64)
    frac = target - counts

    if m >= n:
        # Keep at least one word for each segment where possible.
        for i in range(n):
            if counts[i] == 0:
                counts[i] = 1

    delta = int(m - int(counts.sum()))
    if delta > 0:
        order = np.argsort(-frac)
        k = 0
        while delta > 0:
            counts[int(order[k % n])] += 1
            delta -= 1
            k += 1
    elif delta < 0:
        order = np.argsort(frac)
        k = 0
        while delta < 0 and np.any(counts > 0):
            idx = int(order[k % n])
            if counts[idx] > (1 if m >= n else 0):
                counts[idx] -= 1
                delta += 1
            k += 1

    out: list[TimedText] = []
    pos = 0
    for i, s in enumerate(segs):
        c = int(max(0, counts[i]))
        chunk = words[pos: pos + c]
        pos += c
        out.append(TimedText(s.start_s, s.end_s, " ".join(chunk).strip()))

    if pos < m and out:
        tail = " ".join(words[pos:]).strip()
        if tail:
            out[-1] = TimedText(out[-1].start_s, out[-1].end_s, (out[-1].text + " " + tail).strip())
    return out


def _override_segment_texts(segs: list[TimedText], lines: list[str]) -> list[TimedText]:
    # Supports either plain lines (mapped by index) or timestamped lines:
    #   <start_s>|<end_s>|<text>
    ts_mode = any("|" in ln for ln in lines)
    if ts_mode:
        out: list[TimedText] = []
        for ln in lines:
            if "|" not in ln:
                continue
            parts = ln.split("|", 2)
            if len(parts) != 3:
                continue
            try:
                s = float(parts[0].strip())
                e = float(parts[1].strip())
            except Exception:
                continue
            txt = parts[2].strip()
            if txt and e > s:
                out.append(TimedText(s, e, txt))
        if out:
            return out

    out = list(segs)
    if len(lines) == len(out):
        for i in range(len(out)):
            out[i] = TimedText(out[i].start_s, out[i].end_s, lines[i])
        return out
    return _redistribute_script_across_segments(out, lines)


def _translate_segments(segs: list[TimedText], target_lang: str) -> list[TimedText]:
    """Translate segments text into the target language using deep-translator."""
    target_lang = (target_lang or "").strip().lower()
    if not target_lang:
        return segs
    
    _require_module("deep_translator", "pip install deep-translator")
    from deep_translator import GoogleTranslator

    print(f"[2.5/5] Translating {len(segs)} segments to '{target_lang}'...", flush=True)
    translator = GoogleTranslator(source='auto', target=target_lang)
    out = []
    for s in segs:
        text = (s.text or "").strip()
        if not text:
            translated = ""
        else:
            try:
                translated = translator.translate(text) or text
            except Exception as e:
                print(f"   Warning: translation failed for '{text[:20]}...': {e}", flush=True)
                translated = text
        out.append(TimedText(s.start_s, s.end_s, translated))
    return out


def _merge_segments(
    segs: list[TimedText],
    max_gap_s: float = 0.20,
    max_duration_s: float = 5.0,
    max_chars: int = 140,
) -> list[TimedText]:
    """Merge nearby short segments to reduce TTS requests and improve voice continuity."""
    if not segs:
        return []
    segs = sorted(segs, key=lambda s: s.start_s)
    merged: list[TimedText] = []
    cur = TimedText(segs[0].start_s, segs[0].end_s, segs[0].text.strip())

    for nxt in segs[1:]:
        gap = max(0.0, nxt.start_s - cur.end_s)
        proposed_dur = max(cur.end_s, nxt.end_s) - cur.start_s
        proposed_txt = (cur.text + " " + nxt.text).strip()
        can_merge = (
            gap <= max_gap_s
            and proposed_dur <= max_duration_s
            and len(proposed_txt) <= max_chars
        )
        if can_merge:
            cur = TimedText(cur.start_s, max(cur.end_s, nxt.end_s), proposed_txt)
        else:
            merged.append(cur)
            cur = TimedText(nxt.start_s, nxt.end_s, nxt.text.strip())
    merged.append(cur)
    return [m for m in merged if m.text]


async def _edge_tts_save(
    text: str,
    voice: str,
    out_audio: Path,
    rate: str,
    pitch: str,
    volume: str,
):
    _require_module("edge_tts", "pip install edge-tts")
    edge_tts = importlib.import_module("edge_tts")

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
    )
    await communicate.save(str(out_audio))


async def _edge_list_voices() -> list[dict]:
    _require_module("edge_tts", "pip install edge-tts")
    edge_tts = importlib.import_module("edge_tts")
    return await edge_tts.list_voices()


def _resolve_edge_voice(requested_voice: str) -> str:
    req = (requested_voice or "").strip()
    if not req:
        raise RuntimeError("Edge TTS voice is empty.")

    try:
        voices = asyncio.run(asyncio.wait_for(_edge_list_voices(), timeout=10.0))
    except Exception as e:
        print(f"[Warning] Failed to fetch Edge TTS voice list (Endpoint may be down). Trusting provided voice: '{req}'", flush=True)
        return req

    short_names = [str(v.get("ShortName", "")).strip() for v in voices]
    short_names = [v for v in short_names if v]
    if not short_names:
        raise RuntimeError("No Edge TTS voices returned by service.")

    req_low = req.lower()
    for v in short_names:
        if v.lower() == req_low:
            return v

    # Accept close matches but keep a single canonical lock for all segments.
    for v in short_names:
        if req_low in v.lower() or v.lower() in req_low:
            return v

    sample = ", ".join(short_names[:12])
    raise RuntimeError(
        f"Requested Edge voice '{req}' was not found. Available examples: {sample}"
    )


def _parse_signed_percent(value: str, default: float = 0.0) -> float:
    s = (value or "").strip()
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)%$", s)
    if not m:
        return float(default)
    try:
        return float(m.group(1))
    except Exception:
        return float(default)


def _sapi_rate_from_tts_rate(rate: str) -> int:
    # Map edge-style +/-percent to SAPI -10..10 rate domain.
    pct = _parse_signed_percent(rate, default=0.0)
    return int(np.clip(round(pct / 10.0), -10, 10))


def _sapi_volume_from_tts_volume(volume: str) -> int:
    pct = _parse_signed_percent(volume, default=0.0)
    return int(np.clip(round(100.0 + pct), 0, 100))


def _sapi_tts_save(text: str, voice: str, out_wav: Path, rate: str, volume: str) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    txt_path = out_wav.with_suffix(".txt")
    txt_path.write_text(text, encoding="utf-8")
    ps_path = out_wav.with_suffix(".sapi.ps1")

    ps_script = (
        "param(\n"
        "  [string]$VoiceName,\n"
        "  [string]$TextPath,\n"
        "  [string]$OutPath,\n"
        "  [int]$Rate,\n"
        "  [int]$Volume\n"
        ")\n"
        "Add-Type -AssemblyName System.Speech\n"
        "$txt = Get-Content -LiteralPath $TextPath -Raw -Encoding UTF8\n"
        "if ([string]::IsNullOrWhiteSpace($txt)) { $txt = ' ' }\n"
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "if ($VoiceName -and $VoiceName -ne '__default__') {\n"
        "  try { $synth.SelectVoice($VoiceName) } catch {}\n"
        "}\n"
        "$synth.Rate = $Rate\n"
        "$synth.Volume = $Volume\n"
        "$synth.SetOutputToWaveFile($OutPath)\n"
        "$synth.Speak($txt)\n"
        "$synth.Dispose()\n"
    )
    ps_path.write_text(ps_script, encoding="utf-8")

    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ps_path),
        voice or "__default__",
        str(txt_path),
        str(out_wav),
        str(_sapi_rate_from_tts_rate(rate)),
        str(_sapi_volume_from_tts_volume(volume)),
    ]
    try:
        _run(cmd)
    finally:
        for p in (txt_path, ps_path):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def _resolve_sapi_voice(requested_voice: str) -> str:
    ps_list = (
        "Add-Type -AssemblyName System.Speech; "
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_list],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    voices = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not voices:
        return "__default__"

    req = (requested_voice or "").strip()
    if req and req != "__default__":
        req_lower = req.lower()
        for v in voices:
            if v.lower() == req_lower:
                return v
        for v in voices:
            if req_lower in v.lower() or v.lower() in req_lower:
                return v
    return voices[0]


def _sapi_voice_has_audio(voice_name: str, seg_dir: Path, probe_text: str) -> bool:
    probe_raw = seg_dir / "_sapi_probe_raw.wav"
    probe_wav = seg_dir / "_sapi_probe.wav"
    text = (probe_text or "").strip() or "This is a voice check."
    try:
        _sapi_tts_save(text, voice_name, probe_raw, rate="+0%", volume="+0%")
        _to_wav_mono_48k(probe_raw, probe_wav, allow_video=False)
        a, _sr = sf.read(probe_wav, dtype="float32", always_2d=True)
        y = a.mean(axis=1).astype(np.float32, copy=False)
        if len(y) < int(0.03 * SR):
            return False
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        return peak > 1e-6
    except Exception:
        return False
    finally:
        for p in (probe_raw, probe_wav):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def _resolve_working_sapi_voice(requested_voice: str, seg_dir: Path, probe_text: str) -> str:
    preferred = _resolve_sapi_voice(requested_voice)

    ps_list = (
        "Add-Type -AssemblyName System.Speech; "
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_list],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    voices = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not voices:
        return preferred

    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    for v in voices:
        if v not in candidates:
            candidates.append(v)

    for cand in candidates:
        if _sapi_voice_has_audio(cand, seg_dir, probe_text=probe_text):
            return cand

    # Fallback to generic English probe if script-specific probe fails for all voices.
    for cand in candidates:
        if _sapi_voice_has_audio(cand, seg_dir, probe_text="This is a fallback voice check."):
            return cand
    return preferred


def _synthesize_tts_one(
    tts_engine: str,
    text: str,
    voice: str,
    out_audio: Path,
    rate: str,
    pitch: str,
    volume: str,
    retries: int,
    timeout_s: float,
    retry_delay_s: float,
) -> None:
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    if tts_engine == "sapi":
        _sapi_tts_save(text, voice, out_audio, rate=rate, volume=volume)
        return

    last_err: Exception | None = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            asyncio.run(
                asyncio.wait_for(
                    _edge_tts_save(text, voice, out_audio, rate, pitch, volume),
                    timeout=max(1.0, float(timeout_s)),
                )
            )
            return
        except Exception as e:
            last_err = e
            if attempt < max(1, int(retries)):
                time.sleep(max(0.0, float(retry_delay_s)) * attempt)
                continue
            raise RuntimeError(
                "TTS request timed out/failed after retries. "
                "Check internet connectivity or switch to a different voice. "
                f"Last error: {e}"
            ) from e


def _time_stretch_linear(x: np.ndarray, out_len: int) -> np.ndarray:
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


def _synthesize_aligned_voiceover(
    segs: list[TimedText],
    tts_engine: str,
    voice: str,
    tts_rate: str,
    tts_pitch: str,
    tts_volume: str,
    tts_retries: int,
    tts_timeout_s: float,
    tts_retry_delay_s: float,
    work_dir: Path,
    src_total_samples: int,
    lock_min_rate: float,
    lock_max_rate: float,
    edge_single_chunk: bool,
) -> Path:
    seg_dir = work_dir / "tts_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    out = np.zeros(src_total_samples, dtype=np.float32)
    fade = int(0.012 * SR)
    synthesized_segments = 0
    placed_segments = 0
    resolved_voice = voice
    synth_segs = list(segs)

    if tts_engine == "edge":
        resolved_voice = _resolve_edge_voice(voice)
        print(f"[3/5] Online Edge voice lock: {resolved_voice}", flush=True)
        before = len(synth_segs)
        if edge_single_chunk:
            synth_segs = _merge_segments(
                synth_segs,
                max_gap_s=9_999.0,
                max_duration_s=9_999.0,
                max_chars=20_000,
            )
            print(
                f"[3/5] Edge strict single-chunk mode: {before} -> {len(synth_segs)}",
                flush=True,
            )
        else:
            synth_segs = _merge_segments(
                synth_segs,
                max_gap_s=0.60,
                max_duration_s=14.0,
                max_chars=420,
            )
            if len(synth_segs) != before:
                print(f"[3/5] Edge stability merge: {before} -> {len(synth_segs)}", flush=True)

    if tts_engine == "sapi":
        probe_text = ""
        for s in synth_segs:
            t = (s.text or "").strip()
            if t:
                probe_text = t[:200]
                break
        resolved_voice = _resolve_working_sapi_voice(voice, seg_dir, probe_text=probe_text)
        print(f"[3/5] Offline SAPI voice lock: {resolved_voice}", flush=True)

    for i, seg in enumerate(synth_segs):
        txt = (seg.text or "").strip()
        if not txt:
            continue

        if tts_engine == "sapi":
            raw_wav = seg_dir / f"seg_{i:04d}_raw.wav"
            wav = seg_dir / f"seg_{i:04d}.wav"
            _synthesize_tts_one(
                tts_engine,
                txt,
                resolved_voice,
                raw_wav,
                tts_rate,
                tts_pitch,
                tts_volume,
                retries=1,
                timeout_s=tts_timeout_s,
                retry_delay_s=tts_retry_delay_s,
            )
            # Normalize SAPI output format through ffmpeg for stable decoding/amplitude.
            _to_wav_mono_48k(raw_wav, wav, allow_video=False)
        else:
            mp3 = seg_dir / f"seg_{i:04d}.mp3"
            wav = seg_dir / f"seg_{i:04d}.wav"
            _synthesize_tts_one(
                tts_engine,
                txt,
                resolved_voice,
                mp3,
                tts_rate,
                tts_pitch,
                tts_volume,
                retries=tts_retries,
                timeout_s=tts_timeout_s,
                retry_delay_s=tts_retry_delay_s,
            )
            _to_wav_mono_48k(mp3, wav, allow_video=False)

        a, sr = sf.read(wav, dtype="float32", always_2d=True)
        y = a.mean(axis=1).astype(np.float32, copy=False)
        if sr != SR:
            # Some engines (notably Windows SAPI) emit 22.05kHz by default.
            # Resample to the fixed project rate to keep timeline math consistent.
            out_len = max(1, int(round(len(y) * float(SR) / float(sr))))
            y = _time_stretch_linear(y, out_len)

        seg_peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if seg_peak <= 1e-8:
            continue

        s_raw = int(round(seg.start_s * SR))
        e_raw = int(round(seg.end_s * SR))
        s = int(np.clip(s_raw, 0, src_total_samples))
        e = int(np.clip(e_raw, 0, src_total_samples))
        if e <= s:
            # Fallback placement for pathological timestamps.
            s = int(np.clip(s, 0, max(0, src_total_samples - 1)))
            e = int(np.clip(s + len(y), s + 1, src_total_samples))
        if e <= s:
            continue

        target_len = e - s

        ratio = target_len / max(1, len(y))
        ratio = float(np.clip(ratio, lock_min_rate, lock_max_rate))
        y = _time_stretch_linear(y, max(1, int(round(len(y) * ratio))))

        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        elif len(y) > target_len:
            y = y[:target_len]

        if len(y) > 2 * fade and fade > 0:
            w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float32))
            y[:fade] *= w
            y[-fade:] *= w[::-1]

        out[s:e] += y[: max(0, e - s)]
        synthesized_segments += 1
        if e > s:
            placed_segments += 1

    if synthesized_segments == 0:
        raise RuntimeError(
            "TTS generated no voiced segments. Provide a transcript file or check ASR language/voice settings."
        )
    if placed_segments == 0:
        raise RuntimeError(
            "TTS audio was generated but could not be placed on timeline. Try providing transcript with timestamps."
        )

    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak < 1e-8:
        raise RuntimeError(
            "Generated voiceover is effectively silent. Try a different voice or switch TTS engine."
        )
    if peak < 0.20:
        out *= 0.20 / peak
    elif peak > 0.97:
        out *= 0.97 / peak

    aligned_wav = work_dir / "aligned_segment_voiceover.wav"
    sf.write(aligned_wav, out, SR)
    return aligned_wav


def main() -> int:
    ap = argparse.ArgumentParser(description="Professional voiceover media pipeline")
    in_group = ap.add_mutually_exclusive_group(required=True)
    in_group.add_argument("--input-video", default="", help="Input MP4/Video")
    in_group.add_argument("--input-audio", default="", help="Input audio file")
    out_group = ap.add_mutually_exclusive_group(required=True)
    out_group.add_argument("--output-video", default="", help="Output MP4/Video")
    out_group.add_argument("--output-audio", default="", help="Output audio file")
    ap.add_argument(
        "--voice",
        default="en-US-AriaNeural",
        help="TTS voice name (edge-tts voice or installed SAPI voice)",
    )
    ap.add_argument(
        "--tts-engine",
        default="edge",
        choices=["edge", "sapi"],
        help="TTS engine: edge (online) or sapi (offline Windows)",
    )
    ap.add_argument("--tts-rate", default="+15%", help="edge-tts rate, e.g. -5%% or +10%%")
    ap.add_argument("--tts-pitch", default="+0Hz", help="edge-tts pitch, e.g. +0Hz")
    ap.add_argument("--tts-volume", default="+0%", help="edge-tts volume, e.g. +0%%")
    ap.add_argument("--tts-retries", type=int, default=3, help="Retry count for edge-tts requests")
    ap.add_argument("--tts-timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    ap.add_argument("--tts-retry-delay", type=float, default=2.0, help="Base retry delay in seconds")
    ap.add_argument(
        "--transcript-file",
        default="",
        help="Optional transcript text file; if omitted uses auto-transcription",
    )
    ap.add_argument(
        "--language",
        default="",
        help="Optional language code for transcription, e.g. en, hi, fr",
    )
    ap.add_argument(
        "--auto-translate",
        default="",
        help="Translate transcribed/provided text to target language, e.g., 'hi' for Hindi, 'es' for Spanish",
    )
    ap.add_argument(
        "--whisper-model",
        default="small",
        help="faster-whisper model size (tiny/base/small/medium/large-v3)",
    )
    ap.add_argument(
        "--work-dir",
        default="./outputs_professional_voiceover",
        help="Directory for intermediate files",
    )
    ap.add_argument("--asr-beam-size", type=int, default=3, help="Whisper beam size (higher = more accurate, slower)")
    ap.add_argument("--merge-gap", type=float, default=0.20, help="Max silence gap (s) to merge adjacent segments")
    ap.add_argument("--merge-max-duration", type=float, default=5.0, help="Max merged segment duration (s)")
    ap.add_argument("--merge-max-chars", type=int, default=140, help="Max merged segment text length")
    ap.add_argument("--disable-merge", action="store_true", help="Disable segment merging before TTS")
    ap.add_argument("--lock-min-rate", type=float, default=0.65, help="Min duration-lock stretch ratio")
    ap.add_argument("--lock-max-rate", type=float, default=1.35, help="Max duration-lock stretch ratio")
    ap.add_argument(
        "--edge-single-chunk",
        action="store_true",
        help="For online edge-tts: synthesize in a single large chunk for max voice consistency",
    )
    args = ap.parse_args()

    if args.lock_min_rate <= 0 or args.lock_max_rate <= 0 or args.lock_min_rate > args.lock_max_rate:
        raise RuntimeError("Invalid lock rate bounds. Ensure 0 < lock-min-rate <= lock-max-rate.")
    if args.tts_retries < 1:
        raise RuntimeError("--tts-retries must be >= 1")
    if args.tts_timeout <= 0:
        raise RuntimeError("--tts-timeout must be > 0")
    if args.tts_retry_delay < 0:
        raise RuntimeError("--tts-retry-delay must be >= 0")
    if args.merge_gap < 0:
        raise RuntimeError("--merge-gap must be >= 0")
    if args.merge_max_duration <= 0:
        raise RuntimeError("--merge-max-duration must be > 0")
    if args.merge_max_chars <= 0:
        raise RuntimeError("--merge-max-chars must be > 0")

    is_video_input = bool(args.input_video)
    if is_video_input and not args.output_video:
        raise RuntimeError("For --input-video, provide --output-video")
    if (not is_video_input) and not args.output_audio:
        raise RuntimeError("For --input-audio, provide --output-audio")

    input_media = Path(args.input_video if is_video_input else args.input_audio).expanduser().resolve()
    output_media = Path(args.output_video if is_video_input else args.output_audio).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if not input_media.is_file():
        raise FileNotFoundError(f"Input media not found: {input_media}")

    source_wav = work_dir / f"{input_media.stem}_source.wav"
    transcript_txt = work_dir / f"{input_media.stem}_transcript.txt"
    aligned_wav = work_dir / f"{input_media.stem}_aligned_voiceover.wav"

    print("[1/5] Extracting source audio...", flush=True)
    _to_wav_mono_48k(input_media, source_wav, allow_video=is_video_input)

    src, sr = sf.read(source_wav, dtype="float32", always_2d=True)
    if sr != SR:
        raise RuntimeError(f"Unexpected source sample rate: {sr}")
    src_total_samples = int(src.shape[0])

    print("[2/5] Auto-transcribing source speech with timestamps...", flush=True)
    lang = args.language.strip() or None
    segs = _auto_transcribe_segments(
        source_wav,
        model_size=args.whisper_model,
        language=lang,
        beam_size=args.asr_beam_size,
    )

    if args.transcript_file:
        print("[2/5] Applying transcript override...", flush=True)
        tpath = Path(args.transcript_file).expanduser().resolve()
        if not tpath.is_file():
            raise FileNotFoundError(f"Transcript file not found: {tpath}")
        lines = _read_transcript_lines(tpath)
        segs = _override_segment_texts(segs, lines)

    if args.auto_translate:
        segs = _translate_segments(segs, target_lang=args.auto_translate)

    if not args.disable_merge:
        segs_before = len(segs)
        segs = _merge_segments(
            segs,
            max_gap_s=args.merge_gap,
            max_duration_s=args.merge_max_duration,
            max_chars=args.merge_max_chars,
        )
        print(f"[2/5] Segment merge: {segs_before} -> {len(segs)}", flush=True)

    transcript_txt.write_text(
        "\n".join(
            f"{s.start_s:.3f}|{s.end_s:.3f}|{s.text}" for s in segs
        ),
        encoding="utf-8",
    )

    print("[3/5] Synthesizing professional TTS voice...", flush=True)
    built = _synthesize_aligned_voiceover(
        segs=segs,
        tts_engine=args.tts_engine,
        voice=args.voice,
        tts_rate=args.tts_rate,
        tts_pitch=args.tts_pitch,
        tts_volume=args.tts_volume,
        tts_retries=args.tts_retries,
        tts_timeout_s=args.tts_timeout,
        tts_retry_delay_s=args.tts_retry_delay,
        work_dir=work_dir,
        src_total_samples=src_total_samples,
        lock_min_rate=args.lock_min_rate,
        lock_max_rate=args.lock_max_rate,
        edge_single_chunk=args.edge_single_chunk,
    )
    if built != aligned_wav:
        aligned_wav = built

    if is_video_input:
        print("[4/5] Running duration-locked alignment + remux...", flush=True)
        _remux_video(input_media, aligned_wav, output_media)
    else:
        print("[4/5] Running duration-locked alignment + audio export...", flush=True)
        _export_audio(aligned_wav, output_media)

    print("[5/5] Done", flush=True)
    key = "output_video" if is_video_input else "output_audio"
    print(f"  {key} : {output_media}", flush=True)
    print(f"  transcript   : {transcript_txt}", flush=True)
    print(f"  aligned_wav  : {aligned_wav}", flush=True)
    print(f"  work_dir     : {work_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
