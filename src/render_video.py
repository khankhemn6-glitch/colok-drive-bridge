"""Compositor (@zerohourodds flat-vector editorial style for @colok_story):
custom_scenes.py smart adapter + OpenCV fail-fast preflight gate + dynamic meter box +
scene overlay cards + mood tint & micro camera motion + borderless ALL-CAPS subtitles + ambient tension BGM.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import re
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

BRAND_HANDLE = "@colok_story"

# @zerohourodds palette + cyan for science topics
SUB_COLOR_DEFAULT = (255, 255, 255)
SUB_COLOR_GOLD = (255, 179, 0)       # #FFB300
SUB_COLOR_RED = (239, 68, 68)        # #EF4444
METER_COLORS = {
    "amber": (245, 158, 11),         # #F59E0B
    "yellow": (245, 158, 11),
    "gold": (255, 179, 0),
    "green": (34, 197, 94),          # #22C55E
    "red": (239, 68, 68),            # #EF4444
    "cyan": (6, 182, 212),           # #06B6D4
}
PAPER_OFF_WHITE = (246, 241, 231, 248)  # #F6F1E7
CARD_DARK = (18, 22, 30, 220)
INK_DARK = (24, 24, 28, 255)
INK_MUTED = (78, 82, 92, 255)
MAX_SUBTITLE_WIDTH_RATIO = 0.84

# Preflight visual richness thresholds on center ROI (y: 15%..72%)
PREFLIGHT_MIN_EDGE_DENSITY = 0.003
PREFLIGHT_MIN_COLOR_STD = 10.0
PREFLIGHT_MIN_DYNAMIC_RANGE = 25.0


class PreflightError(RuntimeError):
    """Raised when custom_scenes.py fails contract execution or visual richness check."""


def _find_font(size: int, bold: bool = True, condensed: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if condensed:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/custom/Anton-Regular.ttf",
                "/usr/share/fonts/truetype/custom/Oswald-Bold.ttf",
                "C:/Windows/Fonts/impact.ttf",
                "C:/Windows/Fonts/arialnb.ttf",
            ]
        )
    if bold:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "C:/Windows/Fonts/segoeuib.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
            ]
        )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _parse_color(value: str | None, fallback: tuple[int, int, int] = (245, 158, 11)) -> tuple[int, int, int]:
    if not value:
        return fallback
    low = str(value).strip().lower()
    if low in METER_COLORS:
        return METER_COLORS[low]
    if low.startswith("#") and len(low) in (4, 7):
        h = low[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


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

    positional_candidates = [
        [scene_idx, scene_t, scene_dur, WIDTH, HEIGHT, kwargs_pool["scene_data"]],
        [scene_t, scene_dur, WIDTH, HEIGHT],
        [scene_idx, kwargs_pool["frame_idx"], kwargs_pool["total_frames"], WIDTH, HEIGHT],
        [scene_idx, scene_t, scene_dur],
        [kwargs_pool["progress"], WIDTH, HEIGHT],
    ]
    last_type_err: Exception | None = None
    req_count = len(
        [
            p
            for p in params
            if p.default is inspect.Parameter.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
    )
    for cand in positional_candidates:
        if not has_var_pos and len(cand) < req_count:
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
        "scene_idx": scene_idx,
        "scene_index": scene_idx,
        "scene_id": scene_idx,
        "sc_idx": scene_idx,
        "idx": scene_idx,
        "scene_num": scene_idx + 1,
        "frame_idx": frame_idx,
        "frame_index": frame_idx,
        "f_idx": frame_idx,
        "frame": frame_idx,
        "total_frames": max(1, total_scene_frames),
        "num_frames": max(1, total_scene_frames),
        "n_frames": max(1, total_scene_frames),
        "frame_count": max(1, total_scene_frames),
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
        "width": WIDTH,
        "W": WIDTH,
        "w": WIDTH,
        "height": HEIGHT,
        "H": HEIGHT,
        "h": HEIGHT,
        "size": (WIDTH, HEIGHT),
        "fps": FPS,
        "FPS": FPS,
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


def _apply_micro_camera(img: Image.Image, progress: float, scene_idx: int) -> Image.Image:
    """Gentle 1.00 -> 1.03 zoom with subtle horizontal drift so static art feels alive."""
    zoom = 1.0 + 0.03 * max(0.0, min(1.0, progress))
    crop_w = WIDTH / zoom
    crop_h = HEIGHT / zoom
    pan_dir = 1.0 if scene_idx % 2 == 0 else -1.0
    max_shift_x = max(0.0, (WIDTH - crop_w) * 0.5)
    dx = max_shift_x * pan_dir * (progress - 0.5) * 1.4
    x0 = (WIDTH - crop_w) * 0.5 + dx
    y0 = (HEIGHT - crop_h) * 0.5
    x0 = max(0.0, min(WIDTH - crop_w, x0))
    y0 = max(0.0, min(HEIGHT - crop_h, y0))
    return img.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)


def _apply_mood_tint(img: Image.Image, mood_tint: str, global_t: float, danger_vignette_mask: np.ndarray) -> Image.Image:
    if mood_tint == "danger_red":
        pulse = 0.55 + 0.45 * math.sin(global_t * 3.8)
        arr = np.asarray(img, dtype=np.float32)
        alpha = danger_vignette_mask * (0.14 + 0.14 * pulse)
        red = np.array([220.0, 34.0, 34.0], dtype=np.float32)
        blended = arr * (1.0 - alpha[..., None]) + red * alpha[..., None]
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    if mood_tint == "night_dark":
        tint = Image.new("RGBA", (WIDTH, HEIGHT), (8, 12, 26, 72))
        return Image.alpha_composite(img.convert("RGBA"), tint).convert("RGB")
    return img


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: float) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        cand = f"{cur} {word}"
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _draw_meter_box(
    draw: ImageDraw.ImageDraw,
    meter: dict[str, Any],
    scene_t: float,
    prev_val: float | None,
    fonts: dict[str, Any],
) -> None:
    """Dynamic Meter Box top-right: x 74%..95%, y 4%..11%."""
    bx0, by0 = int(WIDTH * 0.74), int(HEIGHT * 0.04)
    bx1, by1 = int(WIDTH * 0.95), int(HEIGHT * 0.112)
    accent = _parse_color(meter.get("color"), METER_COLORS["amber"])
    label = str(meter.get("label") or "STATUS").upper()[:12]

    # Parse numeric target for smooth counter transition
    raw_val = meter.get("value", "")
    suffix = str(meter.get("suffix") or meter.get("unit") or "")
    target_num: float | None = None
    if isinstance(raw_val, (int, float)):
        target_num = float(raw_val)
        if not suffix:
            suffix = "%"
    elif isinstance(raw_val, str):
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*(.*)$", raw_val)
        if m:
            target_num = float(m.group(1))
            if not suffix:
                suffix = m.group(2).strip()

    start_num = meter.get("from")
    if isinstance(start_num, (int, float)):
        start_val = float(start_num)
    elif prev_val is not None:
        start_val = prev_val
    else:
        start_val = target_num if target_num is not None else 0.0

    prog = _ease_out_cubic(scene_t / 0.95)
    if target_num is not None:
        cur_num = start_val + (target_num - start_val) * prog
        if abs(target_num - round(target_num)) < 1e-3:
            display_val = f"{int(round(cur_num))}{suffix}"
        else:
            display_val = f"{cur_num:.1f}{suffix}"
    else:
        display_val = str(raw_val)[:7]

    trend = str(meter.get("trend") or "").lower()
    if not trend and target_num is not None:
        if target_num > start_val + 0.01:
            trend = "up"
        elif target_num < start_val - 0.01:
            trend = "down"

    # Soft shadow + rounded box
    draw.rounded_rectangle([bx0 + 3, by0 + 4, bx1 + 3, by1 + 4], radius=14, fill=(0, 0, 0, 95))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=14, fill=CARD_DARK, outline=(*accent, 245), width=3)

    cx = (bx0 + bx1) // 2
    draw.text((cx, by0 + 18), label, fill=(215, 222, 232, 235), font=fonts["meter_label"], anchor="mm")

    val_font = fonts["meter_val"]
    val_w = draw.textlength(display_val, font=val_font)
    arrow_w = 18 if trend in ("up", "down") else 0
    total_w = val_w + (arrow_w + 6 if arrow_w else 0)
    vx = cx - total_w / 2.0
    vy = by0 + 57

    draw.text((vx, vy), display_val, fill=(*accent, 255), font=val_font, anchor="lm")

    if trend in ("up", "down"):
        ax = vx + val_w + 13
        if trend == "up":
            tri = [(ax, vy - 8), (ax - 8, vy + 7), (ax + 8, vy + 7)]
        else:
            tri = [(ax, vy + 8), (ax - 8, vy - 7), (ax + 8, vy - 7)]
        draw.polygon(tri, fill=(*accent, 255))


def _normalize_overlays(raw_overlay: Any) -> list[dict[str, Any]]:
    if not raw_overlay:
        return []
    if isinstance(raw_overlay, list):
        return [o for o in raw_overlay if isinstance(o, dict)]
    if isinstance(raw_overlay, dict):
        if "type" in raw_overlay:
            return [raw_overlay]
        items: list[dict[str, Any]] = []
        for k in ("opening_banner", "character_card", "fact_pill", "rule_card"):
            if isinstance(raw_overlay.get(k), dict):
                item = dict(raw_overlay[k])
                item.setdefault("type", k)
                items.append(item)
        return items
    return []


def _draw_opening_banner(draw: ImageDraw.ImageDraw, ov: dict[str, Any], scene_t: float, fonts: dict[str, Any]) -> None:
    pop = _ease_out_cubic(scene_t / 0.35)
    offset_y = int((1.0 - pop) * -28)
    alpha_mul = pop

    ribbon = str(ov.get("ribbon") or ov.get("top_label") or "").upper()
    part = str(ov.get("part") or ov.get("title") or "").upper()
    time_badge = str(ov.get("time_badge") or ov.get("subtitle") or "").upper()

    cx = int(WIDTH * 0.50)
    top_y = int(HEIGHT * 0.145) + offset_y

    if ribbon:
        rw = min(WIDTH - 120, int(draw.textlength(ribbon, font=fonts["pill"]) + 44))
        draw.rounded_rectangle(
            [cx - rw // 2, top_y, cx + rw // 2, top_y + 34],
            radius=8,
            fill=(220, 38, 38, int(248 * alpha_mul)),
        )
        draw.text((cx, top_y + 17), ribbon, fill=(255, 255, 255, int(255 * alpha_mul)), font=fonts["pill"], anchor="mm")
        top_y += 40

    if part:
        pw = min(int(WIDTH * 0.84), max(260, int(draw.textlength(part, font=fonts["banner_part"]) + 56)))
        ph = 66
        draw.rounded_rectangle(
            [cx - pw // 2 + 4, top_y + 5, cx + pw // 2 + 4, top_y + ph + 5],
            radius=12,
            fill=(0, 0, 0, int(90 * alpha_mul)),
        )
        draw.rounded_rectangle(
            [cx - pw // 2, top_y, cx + pw // 2, top_y + ph],
            radius=12,
            fill=(246, 241, 231, int(252 * alpha_mul)),
        )
        draw.text((cx, top_y + ph // 2), part, fill=(24, 24, 28, int(255 * alpha_mul)), font=fonts["banner_part"], anchor="mm")
        top_y += ph + 10

    if time_badge:
        tw = min(int(WIDTH * 0.78), int(draw.textlength(time_badge, font=fonts["pill"]) + 38))
        draw.rounded_rectangle(
            [cx - tw // 2, top_y, cx + tw // 2, top_y + 32],
            radius=16,
            fill=(20, 24, 34, int(235 * alpha_mul)),
        )
        draw.text((cx, top_y + 16), time_badge, fill=(255, 196, 54, int(255 * alpha_mul)), font=fonts["pill"], anchor="mm")


def _draw_character_card(draw: ImageDraw.ImageDraw, ov: dict[str, Any], scene_t: float, fonts: dict[str, Any]) -> None:
    pop = _ease_out_cubic(scene_t / 0.35)
    offset_x = int((1.0 - pop) * -36)
    alpha = int(250 * pop)

    title = str(ov.get("title") or ov.get("name") or "").upper()
    subtitle = str(ov.get("subtitle") or ov.get("role") or "")
    x0 = 28 + offset_x
    y0 = int(HEIGHT * 0.05)
    max_card_w = int(WIDTH * 0.66)
    tw = draw.textlength(title, font=fonts["card_title"])
    sw = draw.textlength(subtitle, font=fonts["card_sub"])
    card_w = min(max_card_w, max(210, int(max(tw, sw) + 46)))
    card_h = 78 if subtitle else 50

    draw.rounded_rectangle([x0 + 4, y0 + 5, x0 + card_w + 4, y0 + card_h + 5], radius=10, fill=(0, 0, 0, int(85 * pop)))
    draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=10, fill=(246, 241, 231, alpha))
    # Red left accent stripe
    draw.rounded_rectangle([x0, y0, x0 + 8, y0 + card_h], radius=4, fill=(239, 68, 68, int(255 * pop)))
    draw.text((x0 + 22, y0 + 26), title[:30], fill=(24, 24, 28, alpha), font=fonts["card_title"], anchor="lm")
    if subtitle:
        draw.text((x0 + 22, y0 + 54), subtitle[:42], fill=(78, 82, 92, alpha), font=fonts["card_sub"], anchor="lm")


def _draw_fact_pill(draw: ImageDraw.ImageDraw, ov: dict[str, Any], scene_t: float, has_meter: bool, fonts: dict[str, Any]) -> None:
    pop = _ease_out_cubic(scene_t / 0.35)
    offset_y = int((1.0 - pop) * -20)
    alpha = int(250 * pop)

    tag = str(ov.get("tag") or "FAKTA").upper()[:10]
    text = str(ov.get("text") or ov.get("fact") or "").strip()
    if not text:
        return

    x0 = 28
    y0 = int(HEIGHT * (0.125 if has_meter else 0.05)) + offset_y
    max_w = int(WIDTH * (0.68 if not has_meter else 0.88))

    tag_font = fonts["pill"]
    txt_font = fonts["fact_text"]
    tag_w = int(draw.textlength(tag, font=tag_font) + 26)
    max_body_w = max_w - tag_w - 28
    lines = _wrap_text(draw, text, txt_font, max_body_w)[:2]
    body_w = max((int(draw.textlength(ln, font=txt_font)) for ln in lines), default=80)
    pill_w = min(max_w, tag_w + body_w + 30)
    pill_h = 44 if len(lines) == 1 else 68

    draw.rounded_rectangle([x0 + 3, y0 + 4, x0 + pill_w + 3, y0 + pill_h + 4], radius=pill_h // 2, fill=(0, 0, 0, int(85 * pop)))
    draw.rounded_rectangle([x0, y0, x0 + pill_w, y0 + pill_h], radius=pill_h // 2, fill=(246, 241, 231, alpha))
    draw.rounded_rectangle([x0 + 6, y0 + 6, x0 + tag_w, y0 + pill_h - 6], radius=(pill_h - 12) // 2, fill=(34, 197, 94, int(255 * pop)))
    draw.text((x0 + 6 + (tag_w - 6) // 2, y0 + pill_h // 2), tag, fill=(255, 255, 255, alpha), font=tag_font, anchor="mm")

    tx = x0 + tag_w + 14
    if len(lines) == 1:
        draw.text((tx, y0 + pill_h // 2), lines[0], fill=(24, 24, 28, alpha), font=txt_font, anchor="lm")
    else:
        draw.text((tx, y0 + 23), lines[0], fill=(24, 24, 28, alpha), font=txt_font, anchor="lm")
        draw.text((tx, y0 + 47), lines[1], fill=(24, 24, 28, alpha), font=txt_font, anchor="lm")


def _draw_rule_card(draw: ImageDraw.ImageDraw, ov: dict[str, Any], scene_t: float, fonts: dict[str, Any]) -> None:
    pop = _ease_out_cubic(scene_t / 0.35)
    offset_y = int((1.0 - pop) * 24)
    alpha = int(252 * pop)

    tag = str(ov.get("tag") or "ATURAN").upper()[:16]
    headline = str(ov.get("headline") or ov.get("text") or "").upper()
    hl_word = str(ov.get("highlight_word") or "").strip().upper()
    if not headline:
        return

    card_w = int(WIDTH * 0.80)
    x0 = (WIDTH - card_w) // 2
    y0 = int(HEIGHT * 0.145) + offset_y
    font_head = fonts["rule_head"]
    lines = _wrap_text(draw, headline, font_head, card_w - 56)[:3]
    line_h = 40
    card_h = 56 + len(lines) * line_h + 20

    # Soft drop shadow + off-white card
    draw.rounded_rectangle([x0 + 6, y0 + 8, x0 + card_w + 6, y0 + card_h + 8], radius=18, fill=(0, 0, 0, int(105 * pop)))
    draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=18, fill=(246, 241, 231, alpha))

    # Small red pill tag
    tag_w = int(draw.textlength(tag, font=fonts["pill"]) + 28)
    draw.rounded_rectangle([x0 + 24, y0 + 18, x0 + 24 + tag_w, y0 + 46], radius=14, fill=(239, 68, 68, int(255 * pop)))
    draw.text((x0 + 24 + tag_w // 2, y0 + 32), tag, fill=(255, 255, 255, alpha), font=fonts["pill"], anchor="mm")

    # Headline with highlight_word rendered in red
    sp_w = draw.textlength(" ", font=font_head)
    cur_y = y0 + 76
    hl_norm = re.sub(r"[^A-Z0-9]", "", hl_word)
    for ln in lines:
        words = ln.split()
        cur_x = x0 + 28
        for w in words:
            w_norm = re.sub(r"[^A-Z0-9]", "", w)
            is_hl = bool(hl_norm) and (hl_norm in w_norm or w_norm == hl_norm)
            col = (239, 68, 68, alpha) if is_hl else (24, 24, 28, alpha)
            draw.text((cur_x, cur_y), w, fill=col, font=font_head, anchor="lm")
            cur_x += draw.textlength(w, font=font_head) + sp_w
        cur_y += line_h


def _build_subtitle_chunks(words: list[dict[str, Any]], chunk_size: int = 3) -> list[dict[str, Any]]:
    """Group 2-4 words cleanly inside each scene."""
    chunks: list[dict[str, Any]] = []
    idx = 0
    while idx < len(words):
        scene_id = words[idx]["scene_idx"]
        slice_words: list[dict[str, Any]] = []
        while idx < len(words) and len(slice_words) < chunk_size and words[idx]["scene_idx"] == scene_id:
            slice_words.append(words[idx])
            idx += 1
        # Avoid leaving a lonely 1-word orphan at the end of a scene
        if len(slice_words) == 1 and chunks and chunks[-1]["words"][0]["scene_idx"] == scene_id and len(chunks[-1]["words"]) < 4:
            chunks[-1]["words"].extend(slice_words)
            chunks[-1]["end"] = float(slice_words[-1]["end"])
            continue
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
    """Fit ALL-CAPS subtitle words within max_text_w (84% screen width)."""

    def _get_font(sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if sz not in font_cache:
            font_cache[sz] = _find_font(sz, bold=True, condensed=True)
        return font_cache[sz]

    def _line_width(words_line: list[dict[str, Any]], font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> float:
        sp = draw.textlength(" ", font=font)
        return sum(draw.textlength(w["word"].upper(), font=font) for w in words_line) + sp * max(0, len(words_line) - 1)

    for sz in (54, 48, 44, 40, 36):
        fnt = _get_font(sz)
        if _line_width(sub_words, fnt) <= max_text_w:
            return [sub_words], fnt, sz

    if len(sub_words) >= 2:
        best_split = 1
        best_balance = float("inf")
        for split_idx in range(1, len(sub_words)):
            len_a = sum(len(w["word"]) for w in sub_words[:split_idx])
            len_b = sum(len(w["word"]) for w in sub_words[split_idx:])
            if abs(len_a - len_b) < best_balance:
                best_balance = abs(len_a - len_b)
                best_split = split_idx
        lines = [sub_words[:best_split], sub_words[best_split:]]
        for sz in (46, 42, 38, 34, 30, 26):
            fnt = _get_font(sz)
            if max(_line_width(ln, fnt) for ln in lines) <= max_text_w:
                return lines, fnt, sz
        return lines, _get_font(26), 26

    for sz in (34, 30, 26, 22):
        fnt = _get_font(sz)
        if _line_width(sub_words, fnt) <= max_text_w:
            return [sub_words], fnt, sz
    return [sub_words], _get_font(22), 22


def _draw_zerohourodds_overlays(
    img: Image.Image,
    global_t: float,
    scene_t: float,
    scene_data: dict[str, Any],
    prev_meter_val: float | None,
    active_chunk: dict[str, Any] | None,
    fonts: dict[str, Any],
    sub_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    show_cta_badge: bool = False,
) -> Image.Image:
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    mood_tint = str(scene_data.get("mood_tint") or "").lower()
    meter = scene_data.get("meter") if isinstance(scene_data.get("meter"), dict) else None
    has_meter = bool(meter) and not show_cta_badge

    if not show_cta_badge:
        # Scene overlay cards (pop-in)
        for ov in _normalize_overlays(scene_data.get("overlay")):
            otype = str(ov.get("type") or "").lower()
            if otype == "opening_banner":
                _draw_opening_banner(draw, ov, scene_t, fonts)
            elif otype == "character_card":
                _draw_character_card(draw, ov, scene_t, fonts)
            elif otype == "fact_pill":
                _draw_fact_pill(draw, ov, scene_t, has_meter=has_meter, fonts=fonts)
            elif otype == "rule_card":
                _draw_rule_card(draw, ov, scene_t, fonts)

        # Dynamic meter box top-right (drawn above cards for crisp readability)
        if has_meter and meter is not None:
            _draw_meter_box(draw, meter, scene_t, prev_meter_val, fonts)

        # Single thin watermark bottom-left (avoids top-right meter & TikTok bottom caption UI)
        wm_font = fonts["wm"]
        wm_x, wm_y = 28, int(HEIGHT * 0.80)
        draw.text((wm_x + 1, wm_y + 1), BRAND_HANDLE, fill=(0, 0, 0, 145), font=wm_font, anchor="lm")
        draw.text((wm_x, wm_y), BRAND_HANDLE, fill=(255, 255, 255, 175), font=wm_font, anchor="lm")

    # Borderless ALL-CAPS condensed subtitle at y ≈ 66%..73% (ZERO background box!)
    if active_chunk:
        sub_words = active_chunk["words"]
        max_text_w = int(WIDTH * MAX_SUBTITLE_WIDTH_RATIO)
        lines, font_sub, font_sz = _layout_subtitle(draw, sub_words, max_text_w, sub_font_cache)
        space_w = draw.textlength(" ", font=font_sub)

        line_widths: list[float] = []
        word_widths_per_line: list[list[float]] = []
        for ln in lines:
            ws = [draw.textlength(w["word"].upper(), font=font_sub) for w in ln]
            word_widths_per_line.append(ws)
            line_widths.append(sum(ws) + space_w * max(0, len(ln) - 1))

        line_h = int(font_sz * 1.18)
        total_h = line_h * len(lines)
        cy = int(HEIGHT * 0.695)
        first_y = cy - total_h // 2 + line_h // 2
        active_color = SUB_COLOR_RED if mood_tint == "danger_red" else SUB_COLOR_GOLD

        for l_idx, (ln, lw, ws) in enumerate(zip(lines, line_widths, word_widths_per_line)):
            cur_y = first_y + l_idx * line_h
            cur_x = (WIDTH - lw) / 2.0
            for w, w_width in zip(ln, ws):
                txt = w["word"].upper()
                is_active = float(w["start"]) <= global_t <= float(w["end"]) + 0.06
                fill_col = (*active_color, 255) if is_active else (*SUB_COLOR_DEFAULT, 255)
                # Soft drop shadow
                draw.text((cur_x, cur_y + 4), txt, fill=(0, 0, 0, 170), font=font_sub, anchor="lm")
                # Crisp thin dark stroke outline
                draw.text(
                    (cur_x, cur_y),
                    txt,
                    fill=fill_col,
                    font=font_sub,
                    anchor="lm",
                    stroke_width=3,
                    stroke_fill=(10, 12, 16, 240),
                )
                cur_x += w_width + space_w

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _render_cta_frame(t: float, total_cta: float) -> Image.Image:
    """Clean editorial closing card @colok_story appended only if audio < 60.5s."""
    prog = _ease_out_cubic(t / max(0.1, total_cta))
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    cx, cy = WIDTH * 0.5, HEIGHT * 0.48
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    glow = np.exp(-dist / 420.0)
    r = np.clip(22 + 24 * glow, 0, 255)
    g = np.clip(20 + 18 * glow, 0, 255)
    b = np.clip(26 + 14 * glow, 0, 255)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    cw, ch = int(WIDTH * 0.78), 230
    x0, y0 = (WIDTH - cw) // 2, int(HEIGHT * 0.40)
    draw.rounded_rectangle([x0 + 6, y0 + 8, x0 + cw + 6, y0 + ch + 8], radius=18, fill=(0, 0, 0, 120))
    draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=18, fill=PAPER_OFF_WHITE)
    draw.rounded_rectangle([x0 + 28, y0 - 16, x0 + 210, y0 + 18], radius=10, fill=(239, 68, 68, 255))

    pill_font = _find_font(18, bold=True)
    title_font = _find_font(54, bold=True, condensed=True)
    body_font = _find_font(23, bold=False)

    draw.text((x0 + 119, y0 + 1), "SELANJUTNYA", fill=(255, 255, 255, 255), font=pill_font, anchor="mm")
    draw.text((WIDTH // 2, y0 + 98), BRAND_HANDLE, fill=INK_DARK, font=title_font, anchor="mm")
    draw.text(
        (WIDTH // 2, y0 + 166),
        "Follow biar nggak ketinggalan fenomena sains berikutnya",
        fill=(78, 82, 92, int(190 + 65 * prog)),
        font=body_font,
        anchor="mm",
    )
    return img


def _mix_ambient_pad(narration_wav: Path, total_duration: float, out_wav: Path) -> None:
    """Mix a subtle warm ambient drone + gentle rhythmic ticking (~10% peak) under narration."""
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
    # Warm subtle historical-tension drone pad (D2, A2, F3)
    freqs = (73.42, 110.00, 174.61)
    pad = np.zeros_like(t)
    for i, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2.0 * math.pi * (0.06 + 0.02 * i) * t + i * 1.1)
        pad += (0.34 if i < 2 else 0.14) * lfo * np.sin(2.0 * math.pi * f * t)

    # Very subtle soft ticking pulse every 1.0s
    phase = np.mod(t, 1.0)
    tick = np.exp(-phase * 58.0) * np.sin(2.0 * math.pi * 1150.0 * phase) * 0.12
    pad = pad + tick

    fade_in = min(int(sr * 1.5), target_samples // 4)
    fade_out = min(int(sr * 2.5), target_samples // 4)
    if fade_in > 1:
        pad[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        pad[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    pad_peak = float(np.max(np.abs(pad))) or 1.0
    narr_rms = float(np.sqrt(np.mean(narr ** 2))) or 0.15
    target_peak = min(0.11, max(0.075, narr_rms * 0.60))
    pad = (pad / pad_peak) * target_peak
    pad_rms = float(np.sqrt(np.mean(pad ** 2)))
    print(
        f"[RENDER] BGM ambient+tick mixed | narr_rms={narr_rms:.4f} | "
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
    grid = Image.new("RGB", (tw * 2, th * 2), (16, 18, 24))
    for i, frame in enumerate(frames[:4]):
        tile = frame.resize((tw, th), Image.Resampling.LANCZOS)
        grid.paste(tile, ((i % 2) * tw, (i // 2) * th))
    grid.save(str(out_path))


def _extract_meter_numeric(meter: Any) -> float | None:
    if not isinstance(meter, dict):
        return None
    raw = meter.get("value")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", raw)
        if m:
            return float(m.group(1))
    return None


def render_episode_video(
    custom_scenes_py: Path,
    aligned_json: Path,
    narration_wav: Path,
    out_mp4: Path,
    preview_grid_path: Path | None = None,
    storyboard_scenes: list[dict[str, Any]] | None = None,
) -> float:
    """Preflight-validate custom_scenes.py, then render @zerohourodds-styled 720x1280@24fps video."""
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
        "wm": _find_font(18, bold=False),
        "meter_label": _find_font(14, bold=True),
        "meter_val": _find_font(34, bold=True, condensed=True),
        "pill": _find_font(16, bold=True),
        "banner_part": _find_font(36, bold=True, condensed=True),
        "card_title": _find_font(22, bold=True),
        "card_sub": _find_font(15, bold=False),
        "fact_text": _find_font(18, bold=True),
        "rule_head": _find_font(28, bold=True, condensed=True),
    }
    sub_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {
        54: _find_font(54, bold=True, condensed=True),
        48: _find_font(48, bold=True, condensed=True),
    }

    # Precompute radial vignette mask once for danger_red mood tint
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = (xx - WIDTH * 0.5) / (WIDTH * 0.5)
    ny = (yy - HEIGHT * 0.5) / (HEIGHT * 0.5)
    rad = np.sqrt(nx * nx + ny * ny)
    danger_vignette_mask = np.clip((rad - 0.35) / 0.85, 0.0, 1.0) ** 1.4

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
    render_failed = False
    try:
        chunk_ptr = 0
        scene_ptr = 0
        last_scene_ptr = -1
        scene_start_gt = 0.0
        scene_local_frame = 0
        prev_meter_val: float | None = None
        last_seen_meter_val: float | None = None

        for f_idx in range(total_frames):
            gt = f_idx / float(FPS)
            is_cta = gt >= cta_start and cta_duration > 0.25

            if is_cta:
                base = _render_cta_frame(gt - cta_start, cta_duration)
                active_chunk = None
                sc_data: dict[str, Any] = {}
                sc_t = gt - cta_start
            else:
                while scene_ptr < len(scenes) - 1 and gt >= float(scenes[scene_ptr]["end"]):
                    scene_ptr += 1
                sc = scenes[scene_ptr]
                cur_scene_idx = scene_ptr
                sc_start = float(sc["start"])
                sc_dur = max(0.2, float(sc["end"]) - sc_start)
                headline = str(sc.get("headline") or "")
                sc_data = (
                    dict(sb_scenes[cur_scene_idx])
                    if cur_scene_idx < len(sb_scenes) and isinstance(sb_scenes[cur_scene_idx], dict)
                    else {}
                )
                sc_data.setdefault("index", cur_scene_idx)
                sc_data.setdefault("headline", headline)
                sc_data.setdefault("duration", sc_dur)

                if scene_ptr != last_scene_ptr:
                    scene_start_gt = gt
                    scene_local_frame = 0
                    last_scene_ptr = scene_ptr
                    prev_meter_val = last_seen_meter_val
                    cur_mv = _extract_meter_numeric(sc_data.get("meter"))
                    if cur_mv is not None:
                        last_seen_meter_val = cur_mv
                    print(
                        f"[RENDER] Scene switch -> scene_idx={cur_scene_idx}/{len(scenes) - 1} | "
                        f"gt={gt:.2f}s | local_t=0.00s | dur={sc_dur:.2f}s | "
                        f"mood='{sc_data.get('mood_tint', '')}' | meter={bool(sc_data.get('meter'))}"
                    )

                sc_t = max(0.0, gt - scene_start_gt)
                sc_progress = min(1.0, max(0.0, sc_t / sc_dur))
                sc_total_frames = max(1, int(round(sc_dur * FPS)))
                sc_frame_idx = min(sc_total_frames - 1, scene_local_frame)
                scene_local_frame += 1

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
                base = _apply_micro_camera(base, sc_progress, cur_scene_idx)
                mood_tint = str(sc_data.get("mood_tint") or "").lower()
                if mood_tint:
                    base = _apply_mood_tint(base, mood_tint, gt, danger_vignette_mask)

                while chunk_ptr < len(chunks) and gt > float(chunks[chunk_ptr]["end"]) + 0.12:
                    chunk_ptr += 1
                active_chunk = None
                if chunk_ptr < len(chunks):
                    cand = chunks[chunk_ptr]
                    if float(cand["start"]) - 0.08 <= gt <= float(cand["end"]) + 0.12:
                        active_chunk = cand

            composited = _draw_zerohourodds_overlays(
                img=base,
                global_t=gt,
                scene_t=sc_t,
                scene_data=sc_data,
                prev_meter_val=prev_meter_val,
                active_chunk=active_chunk,
                fonts=fonts,
                sub_font_cache=sub_font_cache,
                show_cta_badge=is_cta,
            )
            proc.stdin.write(composited.tobytes())
            if f_idx in preview_indices:
                preview_frames.append(composited.copy())
        proc.stdin.close()
    except Exception:
        render_failed = True
        raise
    finally:
        if not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if render_failed:
            proc.kill()
        ret = proc.wait()
        if not render_failed and ret != 0:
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
