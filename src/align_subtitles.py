"""Word-level forced alignment using faster-whisper + SequenceMatcher."""

from __future__ import annotations

import difflib
import json
import re
import wave
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9]+", re.IGNORECASE)


def _norm(token: str) -> str:
    return TOKEN_CLEAN_RE.sub("", token.lower())


def _tokenize_display(text: str) -> list[str]:
    # Strip inline TTS tags like <short pause> or <sigh> from subtitles
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return [tok for tok in cleaned.split() if _norm(tok)]


def _wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _interpolate_missing(
    script_words: list[dict[str, Any]],
    audio_duration: float,
) -> None:
    """Linearly interpolate timestamps for unmatched words between anchored neighbors."""
    n = len(script_words)
    if n == 0:
        return

    anchored = [i for i, w in enumerate(script_words) if w["start"] is not None and w["end"] is not None]
    if not anchored:
        step = audio_duration / max(1, n)
        for i, w in enumerate(script_words):
            w["start"] = round(i * step, 3)
            w["end"] = round((i + 1) * step, 3)
        return

    # Before first anchor
    first = anchored[0]
    if first > 0:
        span_end = max(0.05, float(script_words[first]["start"]))
        step = span_end / (first + 1)
        for i in range(first):
            script_words[i]["start"] = round(i * step, 3)
            script_words[i]["end"] = round((i + 1) * step, 3)

    # Between anchors
    for a_idx in range(len(anchored) - 1):
        left = anchored[a_idx]
        right = anchored[a_idx + 1]
        gap = right - left - 1
        if gap <= 0:
            continue
        t0 = float(script_words[left]["end"])
        t1 = max(t0 + 0.04 * gap, float(script_words[right]["start"]))
        step = (t1 - t0) / gap
        for offset in range(1, gap + 1):
            idx = left + offset
            script_words[idx]["start"] = round(t0 + (offset - 1) * step, 3)
            script_words[idx]["end"] = round(t0 + offset * step, 3)

    # After last anchor
    last = anchored[-1]
    if last < n - 1:
        t0 = float(script_words[last]["end"])
        t1 = max(t0 + 0.08 * (n - 1 - last), audio_duration)
        count = n - 1 - last
        step = (t1 - t0) / count
        for offset in range(1, count + 1):
            idx = last + offset
            script_words[idx]["start"] = round(t0 + (offset - 1) * step, 3)
            script_words[idx]["end"] = round(min(audio_duration, t0 + offset * step), 3)

    # Enforce monotonic non-decreasing intervals
    prev_end = 0.0
    for w in script_words:
        s = max(prev_end, float(w["start"]))
        e = max(s + 0.04, float(w["end"]))
        if e > audio_duration:
            e = max(s, audio_duration)
        w["start"] = round(s, 3)
        w["end"] = round(e, 3)
        prev_end = w["end"]


def align_narration(
    wav_path: Path,
    scenes: list[dict[str, str]],
    out_json: Path,
    model_size: str = "base",
) -> dict[str, Any]:
    """Transcribe narration_raw.wav and align exact word & scene timestamps."""
    audio_duration = _wav_duration(wav_path)
    print(f"[ALIGN] Loading faster-whisper '{model_size}' (int8, cpu)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    segments, _info = model.transcribe(
        str(wav_path),
        language="id",
        word_timestamps=True,
        vad_filter=False,
    )

    whisper_words: list[dict[str, Any]] = []
    for seg in segments:
        for word in seg.words or []:
            tok = word.word.strip()
            if not tok:
                continue
            whisper_words.append(
                {
                    "text": tok,
                    "norm": _norm(tok),
                    "start": float(word.start),
                    "end": float(word.end),
                }
            )

    script_words: list[dict[str, Any]] = []
    scene_word_ranges: list[tuple[int, int]] = []
    for s_idx, scene in enumerate(scenes):
        tokens = _tokenize_display(scene["narration"])
        start_idx = len(script_words)
        for tok in tokens:
            script_words.append(
                {
                    "word": tok,
                    "norm": _norm(tok),
                    "scene_idx": s_idx,
                    "start": None,
                    "end": None,
                }
            )
        end_idx = len(script_words)
        scene_word_ranges.append((start_idx, end_idx))

    matcher = difflib.SequenceMatcher(
        None,
        [w["norm"] for w in script_words],
        [w["norm"] for w in whisper_words],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                script_words[i1 + offset]["start"] = whisper_words[j1 + offset]["start"]
                script_words[i1 + offset]["end"] = whisper_words[j1 + offset]["end"]
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for offset in range(i2 - i1):
                script_words[i1 + offset]["start"] = whisper_words[j1 + offset]["start"]
                script_words[i1 + offset]["end"] = whisper_words[j1 + offset]["end"]

    _interpolate_missing(script_words, audio_duration)

    # Exact scene boundaries at the pause midpoint between consecutive scenes
    aligned_scenes: list[dict[str, Any]] = []
    for s_idx, (w_start, w_end) in enumerate(scene_word_ranges):
        if s_idx == 0:
            s_t0 = 0.0
        else:
            prev_w_end = scene_word_ranges[s_idx - 1][1]
            if prev_w_end > 0 and w_start < len(script_words):
                prev_last_t = float(script_words[prev_w_end - 1]["end"])
                curr_first_t = float(script_words[w_start]["start"])
                s_t0 = (prev_last_t + curr_first_t) / 2.0
            else:
                s_t0 = aligned_scenes[-1]["end"]

        if s_idx == len(scene_word_ranges) - 1:
            s_t1 = audio_duration
        elif w_end > 0 and w_end < len(script_words):
            curr_last_t = float(script_words[w_end - 1]["end"])
            next_first_t = float(script_words[w_end]["start"])
            s_t1 = (curr_last_t + next_first_t) / 2.0
        else:
            s_t1 = min(audio_duration, s_t0 + 1.0)

        aligned_scenes.append(
            {
                "index": s_idx,
                "headline": scenes[s_idx]["headline"],
                "start": round(max(0.0, s_t0), 3),
                "end": round(max(s_t0 + 0.1, min(audio_duration, s_t1)), 3),
                "word_start": w_start,
                "word_end": w_end,
            }
        )

    clean_words = [
        {
            "word": w["word"],
            "scene_idx": w["scene_idx"],
            "start": w["start"],
            "end": w["end"],
        }
        for w in script_words
    ]

    result = {
        "audio_duration": round(audio_duration, 3),
        "whisper_word_count": len(whisper_words),
        "script_word_count": len(clean_words),
        "words": clean_words,
        "scenes": aligned_scenes,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[ALIGN] OK -> {len(clean_words)} script words aligned "
        f"({len(whisper_words)} Whisper words), {len(aligned_scenes)} scenes, {audio_duration:.2f}s"
    )
    return result
