"""Compositor: custom_scenes.py + sci-fi HUD + yellow karaoke subtitles + ambient pad."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable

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
ACCENT_CYAN = (82, 224, 255)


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
    spec = importlib.util.spec_from_file_location("colok_custom_scenes", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Tidak bisa memuat {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call_with_flexible_args(fn: Callable[..., Any], kwargs_pool: dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(**kwargs_pool)
    accepted: dict[str, Any] = {}
    for p in params:
        if p.name in kwargs_pool:
            accepted[p.name] = kwargs_pool[p.name]
    if accepted:
        return fn(**accepted)
    positional = [kwargs_pool["scene_idx"], kwargs_pool["t"], kwargs_pool["duration"], WIDTH, HEIGHT]
    return fn(*positional[: len(params)])


def _render_fallback_frame(scene_idx: int, t: float, headline: str) -> Image.Image:
    """Emergency animated sci-fi backdrop if a custom scene throws."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    cx, cy = WIDTH * 0.5, HEIGHT * 0.45
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    pulse = 0.5 + 0.5 * math.sin(t * 1.4 + scene_idx)
    r = np.clip(10 + 25 * np.exp(-dist / 420.0) * (0.7 + 0.3 * pulse), 0, 255)
    g = np.clip(22 + 55 * np.exp(-dist / 360.0), 0, 255)
    b = np.clip(48 + 110 * np.exp(-dist / 460.0), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    font = _find_font(34, bold=True)
    draw.text((WIDTH // 2, HEIGHT // 2), headline[:28], fill=(220, 240, 255), font=font, anchor="mm")
    return img


def _render_scene_frame(
    mod: Any,
    scene_idx: int,
    scene_t: float,
    scene_dur: float,
    global_t: float,
    headline: str,
) -> Image.Image:
    kwargs_pool = {
        "scene_idx": scene_idx,
        "scene_index": scene_idx,
        "idx": scene_idx,
        "t": scene_t,
        "local_t": scene_t,
        "time": scene_t,
        "global_t": global_t,
        "duration": scene_dur,
        "scene_duration": scene_dur,
        "progress": min(1.0, max(0.0, scene_t / max(0.001, scene_dur))),
        "width": WIDTH,
        "height": HEIGHT,
        "w": WIDTH,
        "h": HEIGHT,
    }
    try:
        raw: Any = None
        if hasattr(mod, "render_scene"):
            raw = _call_with_flexible_args(mod.render_scene, kwargs_pool)
        elif hasattr(mod, "render_frame"):
            raw = _call_with_flexible_args(mod.render_frame, kwargs_pool)
        elif hasattr(mod, "SCENE_RENDERERS"):
            renderers = getattr(mod, "SCENE_RENDERERS")
            fn = renderers[min(scene_idx, len(renderers) - 1)]
            raw = _call_with_flexible_args(fn, kwargs_pool)
        elif hasattr(mod, f"scene_{scene_idx + 1}"):
            raw = _call_with_flexible_args(getattr(mod, f"scene_{scene_idx + 1}"), kwargs_pool)
        elif hasattr(mod, f"render_scene_{scene_idx + 1}"):
            raw = _call_with_flexible_args(getattr(mod, f"render_scene_{scene_idx + 1}"), kwargs_pool)
        else:
            raw = _render_fallback_frame(scene_idx, global_t, headline)

        if isinstance(raw, Image.Image):
            img = raw.convert("RGB")
        elif isinstance(raw, np.ndarray):
            arr = raw
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr[:, :, :3], mode="RGB")
        else:
            img = _render_fallback_frame(scene_idx, global_t, headline)

        if img.size != (WIDTH, HEIGHT):
            img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        return img
    except Exception as exc:  # noqa: BLE001
        if scene_t < 0.05:
            print(f"[RENDER] Warning scene {scene_idx + 1} error: {exc} (using fallback)")
        return _render_fallback_frame(scene_idx, global_t, headline)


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


def _draw_overlays(
    img: Image.Image,
    scene_idx: int,
    total_scenes: int,
    global_t: float,
    total_duration: float,
    headline: str,
    active_chunk: dict[str, Any] | None,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    show_cta_badge: bool = False,
) -> Image.Image:
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Top subtle gradient scrim
    for y in range(0, 170, 4):
        alpha = int(145 * (1.0 - y / 170.0))
        draw.rectangle([0, y, WIDTH, y + 4], fill=(4, 8, 18, alpha))

    # HUD telemetry top-left
    draw.rounded_rectangle([24, 28, 250, 82], radius=12, fill=(8, 16, 32, 165), outline=(82, 224, 255, 130), width=1)
    draw.text((38, 40), f"SCN {scene_idx + 1:02d}/{total_scenes:02d}  //  T+{global_t:04.1f}s", fill=ACCENT_CYAN, font=fonts["hud"])
    bar_w = 196
    fill_w = int(bar_w * min(1.0, global_t / max(0.1, total_duration)))
    draw.rectangle([38, 66, 38 + bar_w, 72], fill=(255, 255, 255, 45))
    draw.rectangle([38, 66, 38 + fill_w, 72], fill=HIGHLIGHT_COLOR)

    # Watermark top-right
    draw.rounded_rectangle([WIDTH - 208, 28, WIDTH - 24, 72], radius=12, fill=(8, 16, 32, 165), outline=(255, 232, 82, 140), width=1)
    draw.text((WIDTH - 116, 50), "@colok_story", fill=HIGHLIGHT_COLOR, font=fonts["wm"], anchor="mm")

    # Dynamic scene headline
    if not show_cta_badge and headline:
        hl_text = headline.upper()[:34]
        draw.rounded_rectangle([24, 98, WIDTH - 24, 142], radius=10, fill=(6, 12, 26, 145))
        draw.text((40, 120), hl_text, fill=(235, 245, 255, 245), font=fonts["headline"], anchor="lm")

    # Safe lower-zone 2-3 word karaoke subtitle
    if active_chunk:
        sub_words = active_chunk["words"]
        font_sub = fonts["sub"]
        space_w = draw.textlength(" ", font=font_sub)
        widths = [draw.textlength(w["word"], font=font_sub) for w in sub_words]
        total_w = sum(widths) + space_w * max(0, len(sub_words) - 1)
        pad_x, pad_y = 28, 16
        cy = int(HEIGHT * 0.74)
        bx0 = max(20, int((WIDTH - total_w) / 2 - pad_x))
        bx1 = min(WIDTH - 20, int((WIDTH + total_w) / 2 + pad_x))
        by0, by1 = cy - 30 - pad_y, cy + 30 + pad_y
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=22, fill=(6, 10, 22, 195), outline=(255, 255, 255, 38), width=1)

        cur_x = (WIDTH - total_w) / 2
        for w, w_width in zip(sub_words, widths):
            is_active = float(w["start"]) <= global_t <= float(w["end"]) + 0.06
            color = HIGHLIGHT_COLOR if is_active else TEXT_COLOR
            # Subtle dark shadow for crisp contrast
            draw.text((cur_x + 2, cy + 2), w["word"], fill=(0, 0, 0, 210), font=font_sub, anchor="lm")
            draw.text((cur_x, cy), w["word"], fill=color, font=font_sub, anchor="lm")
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
    pad = (pad / pad_peak) * min(0.115, max(0.055, narr_rms * 0.42))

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
) -> float:
    """Render full 720x1280@24fps video and verify duration + size."""
    alignment = json.loads(aligned_json.read_text(encoding="utf-8"))
    words = alignment["words"]
    scenes = alignment["scenes"]
    audio_duration = float(alignment["audio_duration"])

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

    mod = _load_custom_module(custom_scenes_py)
    chunks = _build_subtitle_chunks(words, chunk_size=3)
    fonts = {
        "hud": _find_font(18, bold=True),
        "wm": _find_font(20, bold=True),
        "headline": _find_font(22, bold=True),
        "sub": _find_font(38, bold=True),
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
        for f_idx in range(total_frames):
            gt = f_idx / float(FPS)
            is_cta = gt >= cta_start and cta_duration > 0.25

            if is_cta:
                base = _render_cta_frame(gt - cta_start, cta_duration)
                active_chunk = None
                cur_scene_idx = len(scenes) - 1
                headline = ""
            else:
                while scene_ptr < len(scenes) - 1 and gt >= float(scenes[scene_ptr]["end"]):
                    scene_ptr += 1
                sc = scenes[scene_ptr]
                cur_scene_idx = int(sc["index"])
                sc_t = max(0.0, gt - float(sc["start"]))
                sc_dur = max(0.2, float(sc["end"]) - float(sc["start"]))
                headline = str(sc.get("headline") or "")
                base = _render_scene_frame(mod, cur_scene_idx, sc_t, sc_dur, gt, headline)

                while chunk_ptr < len(chunks) and gt > float(chunks[chunk_ptr]["end"]) + 0.12:
                    chunk_ptr += 1
                active_chunk = None
                if chunk_ptr < len(chunks):
                    cand = chunks[chunk_ptr]
                    if float(cand["start"]) - 0.08 <= gt <= float(cand["end"]) + 0.12:
                        active_chunk = cand

            composited = _draw_overlays(
                base,
                cur_scene_idx,
                len(scenes),
                gt,
                total_duration,
                headline,
                active_chunk,
                fonts,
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
