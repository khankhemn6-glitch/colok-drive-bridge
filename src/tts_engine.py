"""Single-request Gemini 3.8 Flash TTS engine (voice Fola) with safe WAV parsing
and automatic edge-tts fallback when Gemini quota/API fails.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import requests

GEMINI_TTS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
GEMINI_TTS_VOICE = "Fola"
EDGE_TTS_VOICE = "id-ID-GadisNeural"
EDGE_TTS_RATE = "+5%"
SAMPLE_RATE = 24000


def extract_scenes(storyboard: Any) -> list[dict[str, str]]:
    """Normalize diverse storyboard.json shapes into [{narration, style, headline}]."""
    raw_scenes: list[dict[str, Any]]
    if isinstance(storyboard, list):
        raw_scenes = storyboard
    elif isinstance(storyboard, dict):
        raw_scenes = storyboard.get("scenes") or storyboard.get("segments") or []
    else:
        raise ValueError("Format storyboard.json tidak dikenali.")

    normalized: list[dict[str, str]] = []
    for idx, item in enumerate(raw_scenes):
        if not isinstance(item, dict):
            continue
        text = (
            item.get("narration")
            or item.get("text")
            or item.get("voiceover")
            or item.get("script")
            or ""
        ).strip()
        if not text:
            continue
        style = (
            item.get("speech_style")
            or item.get("style")
            or item.get("tone")
            or "clear, captivating science documentary narrator, natural Indonesian pacing"
        ).strip()
        headline = (
            item.get("headline")
            or item.get("title")
            or item.get("label")
            or f"ADEGAN {idx + 1}"
        ).strip()
        normalized.append({"narration": text, "style": style, "headline": headline})

    if not normalized:
        raise ValueError("storyboard.json tidak memiliki teks narasi adegan.")
    return normalized


def _extract_audio_b64_from_interactions(payload: dict[str, Any]) -> str | None:
    """Pull the last model_output audio block from Interactions REST JSON."""
    last_b64: str | None = None
    for step in payload.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for block in step.get("content") or []:
            if block.get("type") == "audio" and block.get("data"):
                last_b64 = block["data"]
    if not last_b64:
        # Defensive check for convenience shape
        output_audio = payload.get("output_audio") or {}
        if isinstance(output_audio, dict) and output_audio.get("data"):
            last_b64 = output_audio["data"]
    return last_b64


def _save_clean_wav(raw_bytes: bytes, out_path: Path, default_sr: int = SAMPLE_RATE) -> float:
    """Safely parse RIFF WAV via wave.open to avoid trailing static clicks.

    Also handles headerless raw 16-bit mono PCM if wave.open fails.
    Applies a short fade-out on the tail samples to eliminate pops.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            pcm_bytes = wf.readframes(n_frames)
    except wave.Error:
        n_channels = 1
        sampwidth = 2
        framerate = default_sr
        usable = len(raw_bytes) - (len(raw_bytes) % 2)
        pcm_bytes = raw_bytes[:usable]

    if sampwidth == 2 and pcm_bytes:
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)
            n_channels = 1
        # Tiny 15ms tail fade-out removes abrupt DC clicks
        fade_len = min(int(framerate * 0.015), max(1, samples.size // 4))
        if fade_len > 1:
            samples[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        pcm_out = np.clip(samples, -32768, 32767).astype("<i2").tobytes()
    else:
        pcm_out = pcm_bytes

    with wave.open(str(out_path), "wb") as wf_out:
        wf_out.setnchannels(n_channels)
        wf_out.setsampwidth(sampwidth)
        wf_out.setframerate(framerate)
        wf_out.writeframes(pcm_out)

    bytes_per_sec = max(1, n_channels * sampwidth * framerate)
    return len(pcm_out) / bytes_per_sec


def _synthesize_gemini(scenes: list[dict[str, str]], out_path: Path, api_key: str) -> float:
    content_parts = [
        {
            "type": "text",
            "text": scene["narration"],
            "annotations": [
                {
                    "type": "speech_metadata",
                    "style": scene["style"],
                }
            ],
        }
        for scene in scenes
    ]

    body = {
        "model": GEMINI_TTS_MODEL,
        "input": [
            {
                "type": "user_input",
                "content": content_parts,
            }
        ],
        "response_format": {
            "type": "audio",
            "mime_type": "audio/wav",
            "sample_rate": SAMPLE_RATE,
        },
        "generation_config": {
            "speech_config": [
                {"voice": GEMINI_TTS_VOICE},
            ]
        },
    }

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    last_error: Exception | None = None
    for attempt in range(2):  # max 1 retry
        try:
            resp = requests.post(GEMINI_TTS_URL, headers=headers, json=body, timeout=180)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = RuntimeError(f"Gemini TTS HTTP {resp.status_code}: {resp.text[:240]}")
                if attempt == 0:
                    print(f"[TTS] Transient HTTP {resp.status_code}, retrying once in 4s...")
                    time.sleep(4)
                    continue
                raise last_error
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini TTS HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            audio_b64 = _extract_audio_b64_from_interactions(data)
            if not audio_b64:
                raise RuntimeError("Gemini TTS response tidak berisi audio block.")

            raw_audio = base64.b64decode(audio_b64)
            return _save_clean_wav(raw_audio, out_path, default_sr=SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == 0 and isinstance(exc, requests.RequestException):
                print("[TTS] Network error, retrying once in 4s...")
                time.sleep(4)
                continue
            break

    raise RuntimeError(f"Gemini TTS gagal: {last_error}")


def _synthesize_edge_tts(scenes: list[dict[str, str]], out_path: Path) -> float:
    import edge_tts

    full_text = " ".join(scene["narration"] for scene in scenes)
    mp3_path = out_path.with_suffix(".edge.mp3")

    async def _run() -> None:
        comm = edge_tts.Communicate(full_text, voice=EDGE_TTS_VOICE, rate=EDGE_TTS_RATE)
        await comm.save(str(mp3_path))

    asyncio.run(_run())

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp3_path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ],
        check=True,
    )
    mp3_path.unlink(missing_ok=True)
    with wave.open(str(out_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def generate_narration(
    scenes: list[dict[str, str]],
    out_wav: Path,
    gemini_api_key: str | None = None,
) -> tuple[float, str]:
    """Generate full narration WAV in one request. Returns (duration_sec, audio_status)."""
    api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key:
        try:
            dur = _synthesize_gemini(scenes, out_wav, api_key)
            status = f"{GEMINI_TTS_MODEL}:{GEMINI_TTS_VOICE}"
            print(f"[TTS] OK -> {status} ({dur:.2f}s)")
            return dur, status
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS] Gemini TTS gagal ({exc}). Fallback ke edge-tts...")
            fallback_reason = str(exc)[:120]
    else:
        print("[TTS] GEMINI_API_KEY tidak tersedia. Menggunakan edge-tts fallback...")
        fallback_reason = "missing GEMINI_API_KEY"

    dur = _synthesize_edge_tts(scenes, out_wav)
    status = f"edge-tts:{EDGE_TTS_VOICE} (fallback: {fallback_reason})"
    print(f"[TTS] OK -> {status} ({dur:.2f}s)")
    return dur, status
