"""Compositor: custom_scenes.py smart adapter + preflight quality gate + sci-fi HUD + karaoke subtitles + ambient pad."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import subprocess
import traceback
import wave
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 720
HEIGHT = 1280
FPS = 24
MIN_DURATION_TRIGGER = 60.5
TARGET_MIN_DURATION = 61.0
MAX_FILE_BYTES = 40 * 1024 * 1024
HIGHLIGHT_COLOR = (255, 232, 82)  # #FFE852
TEXT_COLOR = (255, 255, 255)
MAX_SUBTITLE_WIDTH_RATIO = 0.86

# Preflight visual richness thresholds on center ROI (y: 15%..72%)
PREFLIGHT_MIN_EDGE_DENSITY = 0.003
PREFLIGHT_MIN_COLOR_STD = 10.0
PREFLIGHT_MIN_DYNAMIC_RANGE = 25.0


class PreflightError(RuntimeError):
    """Raised when custom_scenes.py fails contract execution or visual richness check."""


def _find_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _load_custom_module(module_path: Path) -> Any:
    try:
        spec = importlib.util.spec_from_file_location("colok_custom_scenes", str(module_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Tidak bisa memuat {module_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[RENDER] FATAL gagal import custom_scenes.py:\n{tb}")
        raise PreflightError(f"Gagal import custom_scenes.py: {exc}\n{tb}") from exc


def _resolve_scene_callable(mod: Any, scene_idx: int) -> tuple[Callable[..., Any], str]:
    """Find scene renderer callable across common naming variations."""
    for name in ("render_scene", "render_frame", "draw_scene", "make_frame"):
        if hasattr(mod, name) and callable(getattr(mod, name)):
            return getattr(mod, name), name

    if hasattr(mod, "SCENE_RENDERERS"):
        renderers = getattr(mod, "SCENE_RENDERERS")
        if isinstance(renderers, dict):
            for key in (scene_idx, scene_idx + 1, str(scene_idx), str(scene_idx + 1)):
                if key in renderers and callable(renderers[key]):
                    return renderers[key], f"SCENE_RENDERERS[{key!r}]"
        elif isinstance(renderers, (list, tuple)) and renderers:
            idx = min(scene_idx, len(renderers) - 1)
            if callable(renderers[idx]):
                return renderers[idx], f"SCENE_RENDERERS[{idx}]"

    for name in (
        f"scene_{scene_idx + 1}",
        f"render_scene_{scene_idx + 1}",
        f"scene_{scene_idx}",
        f"render_scene_{scene_idx}",
    ):
        if hasattr(mod, name) and callable(getattr(mod, name)):
            return getattr(mod, name), name

    available = [n for n in dir(mod) if not n.startswith("_") and callable(getattr(mod, n))]
    raise PreflightError(
        f"Tidak ditemukan fungsi renderer untuk scene {scene_idx + 1} di custom_scenes.py. "
        f"Callable yang ada: {available[:20]}"
    )


def _call_with_smart_adapter(
    fn: Callable[..., Any],
    kwargs_pool: dict[str, Any],
    scene_idx: int,
    scene_t: float,
    scene_dur: float,
) -> Any:
    """Invoke custom scene callable using inspect-based alias matching + positional fallback."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)

    # First pass: match parameter names cleanly (respecting positional-only)
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    missing_required: list[str] = []

    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.name in kwargs_pool:
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(kwargs_pool[p.name])
            else:
                kw_args[p.name] = kwargs_pool[p.name]
        elif p.default is inspect.Parameter.empty:
            missing_required.append(p.name)

    if not missing_required:
        if has_var_kw and not pos_args:
            return fn(**{**kwargs_pool, **kw_args})
        return fn(*pos_args, **kw_args)

    # Second pass: fallback to canonical positional contracts when names differ
    positional_candidates = [
        [scene_idx, scene_t, scene_dur, WIDTH, HEIGHT, kwargs_pool["scene_data"]],
        [scene_t, scene_dur, WIDTH, HEIGHT],
        [scene_idx, kwargs_pool["frame_idx"], kwargs_pool["total_frames"], WIDTH, HEIGHT],
        [scene_idx, scene_t, scene_dur],
        [kwargs_pool["progress"], WIDTH, HEIGHT],
    ]
    last_type_err: Exception | None = None
    for cand in positional_candidates:
        if not has_var_pos and len(cand) < len([p for p in params if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]):
            continue
        try:
            call_args = cand if has_var_pos else cand[: len(params)]
            return fn(*call_args)
        except TypeError as exc:
            last_type_err = exc
            continue

    raise TypeError(
        f"Signature adapter gagal untuk {getattr(fn, '__name__', fn)}{sig} "
        f"(parameter tidak dikenal: {missing_required}; last error: {last_type_err})"
    )


def _normalize_frame_output(raw: Any, scene_idx: int) -> Image.Image:
    if isinstance(raw, Image.Image):
        img = raw.convert("RGB")
    elif isinstance(raw, np.ndarray):
        arr = raw
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.dtype != np.uint8:
            if float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr[:, :, :3], mode="RGB")
    else:
        raise TypeError(
            f"Scene {scene_idx + 1} mengembalikan tipe tidak didukung: {type(raw).__name__} "
            "(harus PIL.Image.Image atau numpy.ndarray RGB)."
        )

    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return img


def _render_scene_frame(
    mod: Any,
    scene_idx: int,
    scene_t: float,
    scene_dur: float,
    global_t: float,
    frame_idx: int,
    total_scene_frames: int,
    scene_data: dict[str, Any],
) -> Image.Image:
    progress = min(1.0, max(0.0, scene_t / max(0.001, scene_dur)))
    kwargs_pool: dict[str, Any] = {
        # Scene identifiers
        "scene_idx": scene_idx,
        "scene_index": scene_idx,
        "scene_id": scene_idx,
        "sc_idx": scene_idx,
        "idx": scene_idx,
        "scene_num": scene_idx + 1,
        # Frame counters
        "frame_idx": frame_idx,
        "frame_index": frame_idx,
        "f_idx": frame_idx,
        "frame": frame_idx,
        "total_frames": max(1, total_scene_frames),
        "num_frames": max(1, total_scene_frames),
        "n_frames": max(1, total_scene_frames),
        "frame_count": max(1, total_scene_frames),
        # Timing
        "t": scene_t,
        "local_t": scene_t,
        "scene_t": scene_t,
        "time": scene_t,
        "sec": scene_t,
        "seconds": scene_t,
        "global_t": global_t,
        "gt": global_t,
        "abs_t": global_t,
        "duration": scene_dur,
        "dur": scene_dur,
        "scene_duration": scene_dur,
        "sc_dur": scene_dur,
        "progress": progress,
        "prog": progress,
        "p": progress,
        "u": progress,
        # Canvas geometry
        "width": WIDTH,
        "W": WIDTH,
        "w": WIDTH,
        "height": HEIGHT,
        "H": HEIGHT,
        "h": HEIGHT,
        "size": (WIDTH, HEIGHT),
        "fps": FPS,
        "FPS": FPS,
        # Scene metadata
        "scene_data": scene_data,
        "scene": scene_data,
        "data": scene_data,
        "meta": scene_data,
        "metadata": scene_data,
        "info": scene_data,
        "headline": str(scene_data.get("headline") or scene_data.get("title") or ""),
        "title": str(scene_data.get("headline") or scene_data.get("title") or ""),
    }

    fn, fn_label = _resolve_scene_callable(mod, scene_idx)
    try:
        raw = _call_with_smart_adapter(fn, kwargs_pool, scene_idx, scene_t, scene_dur)
        return _normalize_frame_output(raw, scene_idx)
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[RENDER] FATAL scene {scene_idx + 1} via '{fn_label}' error:\n{tb}")
        raise PreflightError(
            f"Scene {scene_idx + 1} gagal dirender via '{fn_label}': {exc}\n{tb}"
        ) from exc


def _check_frame_visual_richness(img: Image.Image) -> dict[str, float]:
    """Compute Canny edge density & color variance on center ROI (y: 15%..72%)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    y0 = int(HEIGHT * 0.15)
    y1 = int(HEIGHT * 0.72)
    roi = arr[y0:y1, :, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    color_std = float(np.std(roi.astype(np.float32)))
    dyn_range = float(np.max(roi) - np.min(roi))
    return {
        "edge_density": edge_density,
        "color_std": color_std,
        "dyn_range": dyn_range,
    }


def run_preflight_check(
    mod: Any,
    aligned_scenes: list[dict[str, Any]],
    storyboard_scenes: list[dict[str, Any]],
) -> None:
    """Fail-fast preflight: render t = duration * 0.5 for every scene & verify visual richness."""
    print(f"[PREFLIGHT] Memeriksa {len(aligned_scenes)} adegan di t = duration * 0.5 (ROI y=15%..72%)...")
    failures: list[str] = []

    for sc in aligned_scenes:
        s_idx = int(sc["index"])
        s_start = float(sc["start"])
        s_end = float(sc["end"])
        s_dur = max(0.2, s_end - s_start)
        s_total_frames = max(1, int(round(s_dur * FPS)))
        mid_t = s_dur * 0.5
        mid_frame_idx = int(s_total_frames * 0.5)
        scene_data = (
            dict(storyboard_scenes[s_idx])
            if s_idx < len(storyboard_scenes) and isinstance(storyboard_scenes[s_idx], dict)
            else {}
        )
        scene_data.setdefault("index", s_idx)
        scene_data.setdefault("headline", str(sc.get("headline") or ""))
        scene_data.setdefault("duration", s_dur)

        # Exceptions propagate immediately with full traceback (no silent fallback)
        img = _render_scene_frame(
            mod=mod,
            scene_idx=s_idx,
            scene_t=mid_t,
            scene_dur=s_dur,
            global_t=s_start + mid_t,
            frame_idx=mid_frame_idx,
            total_scene_frames=s_total_frames,
            scene_data=scene_data,
        )
        metrics = _check_frame_visual_richness(img)
        ok = (
            metrics["edge_density"] >= PREFLIGHT_MIN_EDGE_DENSITY
            and metrics["color_std"] >= PREFLIGHT_MIN_COLOR_STD
            and metrics["dyn_range"] >= PREFLIGHT_MIN_DYNAMIC_RANGE
        )
        tag = "OK" if ok else "FAIL"
        print(
            f"[PREFLIGHT] Scene {s_idx + 1}/{len(aligned_scenes)} {tag} | "
            f"edge_density={metrics['edge_density']:.4f} | "
            f"color_std={metrics['color_std']:.2f} | "
            f"dyn_range={metrics['dyn_range']:.1f}"
        )
        if not ok:
            failures.append(
                f"Scene {s_idx + 1} terlalu polos/kosong "
                f"(edge_density={metrics['edge_density']:.4f} < {PREFLIGHT_MIN_EDGE_DENSITY}, "
                f"color_std={metrics['color_std']:.2f} < {PREFLIGHT_MIN_COLOR_STD}, "
                f"dyn_range={metrics['dyn_range']:.1f} < {PREFLIGHT_MIN_DYNAMIC_RANGE})"
            )

    if failures:
        raise PreflightError("Preflight visual quality gate gagal:\n- " + "\n- ".join(failures))
    print("[PREFLIGHT] Semua adegan lolos uji visual!")


def _render_cta_frame(t: float, total_cta: float) -> Image.Image:
    """Animated closing card @colok_story appended at the end if audio < 60.5s."""
    prog = min(1.0, max(0.0, t / max(0.1, total_cta)))
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    cx, cy = WIDTH * 0.5, HEIGHT * 0.48
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    glow = np.exp(-dist / (290.0 + 40.0 * math.sin(t * 2.5)))
    r = np.clip(8 + 20 * glow, 0, 255)
    g = np.clip(18 + 65 * glow, 0, 255)
    b = np.clip(38 + 125 * glow, 0, 255)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    # Concentric radar rings
    for i in range(3):
        rad = 120 + i * 55 + 14 * math.sin(t * 2.2 - i * 0.9)
        alpha = max(30, int(130 - i * 32))
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(82, 224, 255, alpha), width=2)

    title_font = _find_font(54, bold=True)
    sub_font = _find_font(28, bold=True)
    body_font = _find_font(24, bold=False)

    draw.text((WIDTH // 2, int(HEIGHT * 0.43)), "@colok_story", fill=HIGHLIGHT_COLOR, font=title_font, anchor="mm")
    draw.text(
        (WIDTH // 2, int(HEIGHT * 0.50)),
        "EKSPEDISI SAINS BERIKUTNYA",
        fill=(255, 255, 255, 240),
        font=sub_font,
        anchor="mm",
    )
    draw.text(
        (WIDTH // 2, int(HEIGHT * 0.56)),
        "Follow biar nggak ketinggalan fenomena baru!",
        fill=(200, 225, 255, int(180 + 70 * prog)),
        font=body_font,
        anchor="mm",
    )
    return img


def _build_subtitle_chunks(words: list[dict[str, Any]], chunk_size: int = 3) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    idx = 0
    while idx < len(words):
        scene_id = words[idx]["scene_idx"]
        slice_words: list[dict[str, Any]] = []
        while idx < len(words) and len(slice_words) < chunk_size and words[idx]["scene_idx"] == scene_id:
            slice_words.append(words[idx])
            idx += 1
        if slice_words:
            chunks.append(
                {
                    "words": slice_words,
                    "start": float(slice_words[0]["start"]),
                    "end": float(slice_words[-1]["end"]),
                }
            )
    return chunks


def _layout_subtitle(
    draw: ImageDraw.ImageDraw,
    sub_words: list[dict[str, Any]],
    max_text_w: float,
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> tuple[list[list[dict[str, Any]]], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
    """Fit 2-3 karaoke words within max_text_w by shrinking font or wrapping into 2 lines."""

    def _get_font(sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if sz not in font_cache:
            font_cache[sz] = _find_font(sz, bold=True)
        return font_cache[sz]

    def _line_width(words_line: list[dict[str, Any]], font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> float:
        sp = draw.textlength(" ", font=font)
        return sum(draw.textlength(w["word"], font=font) for w in words_line) + sp * max(0, len(words_line) - 1)

    # 1) Prefer single line with gentle font shrinking (38 -> 28)
    for sz in (38, 34, 30, 28):
        fnt = _get_font(sz)
        if _line_width(sub_words, fnt) <= max_text_w:
            return [sub_words], fnt, sz

    # 2) Wrap into 2 balanced lines if more than 1 word
    if len(sub_words) >= 2:
        best_split = 1
        best_balance = float("inf")
        for split_idx in range(1, len(sub_words)):
            len_a = sum(len(w["word"]) for w in sub_words[:split_idx])
            len_b = sum(len(w["word"]) for w in sub_words[split_idx:])
            diff = abs(len_a - len_b)
            if diff < best_balance:
                best_balance = diff
                best_split = split_idx
        lines = [sub_words[:best_split], sub_words[best_split:]]
        for sz in (34, 30, 28, 26, 24, 22, 20):
            fnt = _get_font(sz)
            if max(_line_width(ln, fnt) for ln in lines) <= max_text_w:
                return lines, fnt, sz
        return lines, _get_font(20), 20

    # 3) Single very long word fallback: shrink until it fits
    for sz in (26, 24, 22, 20, 18):
        fnt = _get_font(sz)
        if _line_width(sub_words, fnt) <= max_text_w:
            return [sub_words], fnt, sz
    return [sub_words], _get_font(18), 18


def _draw_overlays(
    img: Image.Image,
    global_t: float,
    headline: str,
    active_chunk: dict[str, Any] | None,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    sub_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    show_cta_badge: bool = False,
) -> Image.Image:
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Subtle top gradient scrim for readability
    for y in range(0, 130, 4):
        alpha = int(125 * (1.0 - y / 130.0))
        draw.rectangle([0, y, WIDTH, y + 4], fill=(4, 8, 18, alpha))

    # Single clean thin watermark top-right (hidden on CTA card so @colok_story never doubles)
    if not show_cta_badge:
        wm_font = fonts["wm"]
        draw.text((WIDTH - 27, 37), "@colok_story", fill=(0, 0, 0, 140), font=wm_font, anchor="rt")
        draw.text((WIDTH - 28, 36), "@colok_story", fill=(255, 255, 255, 190), font=wm_font, anchor="rt")

    # Dynamic scene headline (top-left, clear of watermark)
    if not show_cta_badge and headline:
        hl_text = headline.upper()[:30]
        draw.text((29, 39), hl_text, fill=(0, 0, 0, 150), font=fonts["headline"], anchor="lt")
        draw.text((28, 38), hl_text, fill=(235, 245, 255, 230), font=fonts["headline"], anchor="lt")

    # Safe lower-zone 2-3 word karaoke subtitle (max 86% screen width, auto-shrink & 2-line wrap)
    if active_chunk:
        sub_words = active_chunk["words"]
        max_pill_w = int(WIDTH * MAX_SUBTITLE_WIDTH_RATIO)
        margin_x = (WIDTH - max_pill_w) // 2
        pad_x, pad_y = 22, 14
        max_text_w = max_pill_w - pad_x * 2

        lines, font_sub, font_sz = _layout_subtitle(draw, sub_words, max_text_w, sub_font_cache)
        space_w = draw.textlength(" ", font=font_sub)

        line_widths: list[float] = []
        word_widths_per_line: list[list[float]] = []
        for ln in lines:
            ws = [draw.textlength(w["word"], font=font_sub) for w in ln]
            word_widths_per_line.append(ws)
            line_widths.append(sum(ws) + space_w * max(0, len(ln) - 1))

        widest_line = min(max_text_w, max(line_widths))
        line_h = int(font_sz * 1.28)
        total_text_h = line_h * len(lines)
        cy = int(HEIGHT * 0.74)

        pill_w = min(max_pill_w, int(widest_line + pad_x * 2))
        bx0 = max(margin_x, (WIDTH - pill_w) // 2)
        bx1 = min(WIDTH - margin_x, bx0 + pill_w)
        by0 = cy - total_text_h // 2 - pad_y
        by1 = cy + (total_text_h - total_text_h // 2) + pad_y

        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=20,
            fill=(6, 10, 22, 190),
            outline=(255, 255, 255, 36),
            width=1,
        )

        first_line_cy = by0 + pad_y + line_h // 2
        for l_idx, (ln, lw, ws) in enumerate(zip(lines, line_widths, word_widths_per_line)):
            cur_y = first_line_cy + l_idx * line_h
            cur_x = (WIDTH - lw) / 2.0
            for w, w_width in zip(ln, ws):
                is_active = float(w["start"]) <= global_t <= float(w["end"]) + 0.06
                color = HIGHLIGHT_COLOR if is_active else TEXT_COLOR
                draw.text((cur_x + 2, cur_y + 2), w["word"], fill=(0, 0, 0, 210), font=font_sub, anchor="lm")
                draw.text((cur_x, cur_y), w["word"], fill=color, font=font_sub, anchor="lm")
                cur_x += w_width + space_w

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _mix_ambient_pad(narration_wav: Path, total_duration: float, out_wav: Path) -> None:
    """Mix a soft procedural sci-fi ambient synth pad (10-12% level) beneath narration."""
    with wave.open(str(narration_wav), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError(f"Unsupported WAV sample width: {sampwidth}")

    narr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        narr = narr.reshape(-1, n_channels).mean(axis=1)

    target_samples = int(math.ceil(total_duration * sr))
    if narr.size < target_samples:
        narr = np.pad(narr, (0, target_samples - narr.size))
    else:
        narr = narr[:target_samples]

    t = np.arange(target_samples, dtype=np.float32) / float(sr)
    # Warm sci-fi minor-9th drone pad with slow breathing LFO
    freqs = (65.41, 98.00, 155.56, 196.00)  # C2, G2, Eb3, G3
    pad = np.zeros_like(t)
    for i, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2.0 * math.pi * (0.07 + 0.025 * i) * t + i * 1.3)
        pad += (0.28 if i < 2 else 0.16) * lfo * np.sin(2.0 * math.pi * f * t)

    # Gentle fade-in and fade-out
    fade_in = min(int(sr * 1.5), target_samples // 4)
    fade_out = min(int(sr * 2.5), target_samples // 4)
    if fade_in > 1:
        pad[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        pad[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    pad_peak = float(np.max(np.abs(pad))) or 1.0
    narr_rms = float(np.sqrt(np.mean(narr ** 2))) or 0.15
    # Gentle ambient synth pad calibrated around ~10-12% peak / ~16-22% RMS behind narration
    target_peak = min(0.12, max(0.08, narr_rms * 0.65))
    pad = (pad / pad_peak) * target_peak
    pad_rms = float(np.sqrt(np.mean(pad ** 2)))
    print(
        f"[RENDER] BGM ambient pad mixed | narr_rms={narr_rms:.4f} | "
        f"pad_rms={pad_rms:.4f} | pad_peak={float(np.max(np.abs(pad))):.4f}"
    )

    mixed = np.clip(narr + pad, -0.98, 0.98)
    pcm = (mixed * 32767.0).astype("<i2").tobytes()

    with wave.open(str(out_wav), "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(sr)
        wf_out.writeframes(pcm)


def _probe_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _save_preview_grid(frames: list[Image.Image], out_path: Path) -> None:
    if len(frames) < 4:
        return
    tw, th = 360, 640
    grid = Image.new("RGB", (tw * 2, th * 2), (8, 12, 22))
    for i, frame in enumerate(frames[:4]):
        tile = frame.resize((tw, th), Image.Resampling.LANCZOS)
        grid.paste(tile, ((i % 2) * tw, (i // 2) * th))
    grid.save(str(out_path))


def render_episode_video(
    custom_scenes_py: Path,
    aligned_json: Path,
    narration_wav: Path,
    out_mp4: Path,
    preview_grid_path: Path | None = None,
    storyboard_scenes: list[dict[str, Any]] | None = None,
) -> float:
    """Preflight-validate custom_scenes.py, then render full 720x1280@24fps video."""
    alignment = json.loads(aligned_json.read_text(encoding="utf-8"))
    words = alignment["words"]
    scenes = alignment["scenes"]
    audio_duration = float(alignment["audio_duration"])
    sb_scenes = storyboard_scenes or []

    mod = _load_custom_module(custom_scenes_py)
    run_preflight_check(mod, scenes, sb_scenes)

    if audio_duration < MIN_DURATION_TRIGGER:
        total_duration = TARGET_MIN_DURATION
    else:
        total_duration = audio_duration + 0.5

    cta_start = audio_duration
    cta_duration = max(0.0, total_duration - cta_start)
    total_frames = int(math.ceil(total_duration * FPS))

    print(
        f"[RENDER] Audio={audio_duration:.2f}s -> Video={total_duration:.2f}s "
        f"({total_frames} frames @ {FPS}fps, CTA tail={cta_duration:.2f}s)"
    )

    mixed_wav = out_mp4.parent / "mixed_audio.wav"
    _mix_ambient_pad(narration_wav, total_duration, mixed_wav)

    chunks = _build_subtitle_chunks(words, chunk_size=3)
    fonts = {
        "wm": _find_font(19, bold=False),
        "headline": _find_font(20, bold=True),
    }
    sub_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {
        38: _find_font(38, bold=True),
    }

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(mixed_wav),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]

    preview_indices = {
        int(total_frames * 0.12),
        int(total_frames * 0.36),
        int(total_frames * 0.62),
        int(total_frames * 0.88),
    }
    preview_frames: list[Image.Image] = []

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        chunk_ptr = 0
        scene_ptr = 0
        last_scene_ptr = -1
        scene_start_gt = 0.0
        scene_local_frame = 0
        for f_idx in range(total_frames):
            gt = f_idx / float(FPS)
            is_cta = gt >= cta_start and cta_duration > 0.25

            if is_cta:
                base = _render_cta_frame(gt - cta_start, cta_duration)
                active_chunk = None
                headline = ""
            else:
                while scene_ptr < len(scenes) - 1 and gt >= float(scenes[scene_ptr]["end"]):
                    scene_ptr += 1
                sc = scenes[scene_ptr]
                # Guarantee sequential 0..N-1 scene_idx and local t starting at 0.0 on each cut
                cur_scene_idx = scene_ptr
                sc_start = float(sc["start"])
                sc_dur = max(0.2, float(sc["end"]) - sc_start)
                if scene_ptr != last_scene_ptr:
                    scene_start_gt = gt
                    scene_local_frame = 0
                    last_scene_ptr = scene_ptr
                    print(
                        f"[RENDER] Scene switch -> scene_idx={cur_scene_idx}/{len(scenes) - 1} | "
                        f"gt={gt:.2f}s | local_t=0.00s | dur={sc_dur:.2f}s | headline='{sc.get('headline', '')}'"
                    )
                sc_t = max(0.0, gt - scene_start_gt)
                sc_total_frames = max(1, int(round(sc_dur * FPS)))
                sc_frame_idx = min(sc_total_frames - 1, scene_local_frame)
                scene_local_frame += 1
                headline = str(sc.get("headline") or "")
                sc_data = (
                    dict(sb_scenes[cur_scene_idx])
                    if cur_scene_idx < len(sb_scenes) and isinstance(sb_scenes[cur_scene_idx], dict)
                    else {}
                )
                sc_data.setdefault("index", cur_scene_idx)
                sc_data.setdefault("headline", headline)
                sc_data.setdefault("duration", sc_dur)
                base = _render_scene_frame(
                    mod=mod,
                    scene_idx=cur_scene_idx,
                    scene_t=sc_t,
                    scene_dur=sc_dur,
                    global_t=gt,
                    frame_idx=sc_frame_idx,
                    total_scene_frames=sc_total_frames,
                    scene_data=sc_data,
                )

                while chunk_ptr < len(chunks) and gt > float(chunks[chunk_ptr]["end"]) + 0.12:
                    chunk_ptr += 1
                active_chunk = None
                if chunk_ptr < len(chunks):
                    cand = chunks[chunk_ptr]
                    if float(cand["start"]) - 0.08 <= gt <= float(cand["end"]) + 0.12:
                        active_chunk = cand

            composited = _draw_overlays(
                base,
                gt,
                headline,
                active_chunk,
                fonts,
                sub_font_cache,
                show_cta_badge=is_cta,
            )
            proc.stdin.write(composited.tobytes())
            if f_idx in preview_indices:
                preview_frames.append(composited.copy())
        proc.stdin.close()
    finally:
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encode gagal (exit code {ret}).")

    if preview_grid_path and preview_frames:
        _save_preview_grid(preview_frames, preview_grid_path)

    final_dur = _probe_duration(out_mp4)
    size_bytes = out_mp4.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"[RENDER] OK -> {out_mp4.name} ({final_dur:.2f}s, {size_mb:.2f} MB)")
    if size_bytes > MAX_FILE_BYTES:
        raise RuntimeError(f"Ukuran video {size_mb:.2f} MB melebihi batas 40 MB.")
    return final_dur
