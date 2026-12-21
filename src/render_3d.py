"""Three.js 3D Toon Cel-Shaded renderer using headless Playwright Chromium (WebGL SwiftShader).

Consumes custom_scenes.js exposing:
  - window.buildScene(sceneIdx, THREE, kit, scene, camera, sceneData) -> state
  - window.updateScene(sceneIdx, t, duration, THREE, kit, scene, camera, sceneData, state)

Streams each 720x1280@24fps canvas frame straight into render_video.py's
@zerohourodds overlay compositor and FFmpeg H.264/AAC encoder.
"""

from __future__ import annotations

import argparse
import base64
import functools
import http.server
import io
import json
import math
import socketserver
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFont

from render_video import (
    FPS,
    HEIGHT,
    MAX_FILE_BYTES,
    MIN_DURATION_TRIGGER,
    PREFLIGHT_MIN_COLOR_STD,
    PREFLIGHT_MIN_DYNAMIC_RANGE,
    PREFLIGHT_MIN_EDGE_DENSITY,
    TARGET_MIN_DURATION,
    WIDTH,
    PreflightError,
    _apply_mood_tint,
    _build_subtitle_chunks,
    _check_frame_visual_richness,
    _draw_zerohourodds_overlays,
    _extract_meter_numeric,
    _find_font,
    _mix_ambient_pad,
    _probe_duration,
    _render_cta_frame,
    _save_preview_grid,
)

HARNESS_DIR = Path(__file__).resolve().parent / "three_harness"
MIN_SCENE_PIXEL_DIFF = 15.0

SWIFTSHADER_ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--enable-unsafe-swiftshader",
    "--no-sandbox",
    "--disable-dev-shm-usage",
]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _start_local_server(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _decode_data_url_rgb(data_url: str) -> Image.Image:
    if "," not in data_url:
        raise RuntimeError("Canvas toDataURL tidak mengembalikan format data URL valid.")
    b64 = data_url.split(",", 1)[1]
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return img


def _open_3d_page(playwright: Any, custom_scenes_js: Path, port: int) -> tuple[Any, Any, list[str]]:
    print("[3D] Launching headless Chromium with SwiftShader WebGL...", flush=True)
    browser = playwright.chromium.launch(headless=True, args=SWIFTSHADER_ARGS, timeout=60000)
    context = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
    page = context.new_page()
    page.set_default_timeout(45000)

    js_errors: list[str] = []
    page.on("pageerror", lambda err: js_errors.append(f"PAGEERROR: {err}"))

    def _on_console(msg: Any) -> None:
        if msg.type == "error":
            js_errors.append(f"CONSOLE.ERROR: {msg.text}")

    page.on("console", _on_console)

    url = f"http://127.0.0.1:{port}/index.html"
    print(f"[3D] Navigating to {url}...", flush=True)
    page.goto(url, wait_until="load", timeout=45000)

    # Confirm WebGL renderer & Three.js availability
    gl_info = page.evaluate("() => window.__colok3d.webglInfo()")
    print(f"[3D] WebGL active | vendor={gl_info.get('vendor')} | renderer={gl_info.get('renderer')}", flush=True)

    script_src = custom_scenes_js.read_text(encoding="utf-8")
    page.add_script_tag(content=script_src)

    if js_errors:
        raise PreflightError("JS error saat memuat custom_scenes.js:\n" + "\n".join(js_errors))

    return browser, page, js_errors


def _run_preflight_3d(
    page: Any,
    js_errors: list[str],
    scenes: list[dict[str, Any]],
    sb_scenes: list[dict[str, Any]],
) -> list[Image.Image]:
    """Fail-fast 3D preflight: render t = duration * 0.5 for ALL scenes & validate."""
    print(f"[PREFLIGHT-3D] Memeriksa {len(scenes)} adegan 3D di t = duration * 0.5...")
    failures: list[str] = []
    captured: list[Image.Image] = []
    prev_arr: np.ndarray | None = None

    page.evaluate("() => window.__colok3d.reset()")

    for s_idx in range(len(scenes)):
        sc = scenes[s_idx]
        s_dur = max(0.2, float(sc["end"]) - float(sc["start"]))
        mid_t = s_dur * 0.5
        sc_data = (
            dict(sb_scenes[s_idx])
            if s_idx < len(sb_scenes) and isinstance(sb_scenes[s_idx], dict)
            else {}
        )
        sc_data.setdefault("index", s_idx)
        sc_data.setdefault("headline", str(sc.get("headline") or ""))
        sc_data.setdefault("duration", s_dur)

        try:
            data_url = page.evaluate(
                "([idx, t, dur, data]) => window.__colok3d.buildAndRender(idx, t, dur, data)",
                [s_idx, mid_t, s_dur, sc_data],
            )
        except Exception as exc:
            tb = traceback.format_exc()
            raise PreflightError(
                f"Preflight 3D gagal mengeksekusi scene {s_idx + 1}: {exc}\n"
                f"JS errors: {js_errors}\n{tb}"
            ) from exc

        if js_errors:
            raise PreflightError(
                f"Preflight 3D mendeteksi JS error pada scene {s_idx + 1}:\n" + "\n".join(js_errors)
            )

        img = _decode_data_url_rgb(data_url)
        captured.append(img)
        metrics = _check_frame_visual_richness(img)

        cur_arr = np.asarray(img, dtype=np.float32)
        diff_str = "n/a"
        diff_ok = True
        if prev_arr is not None:
            mean_diff = float(np.mean(np.abs(cur_arr - prev_arr)))
            diff_str = f"{mean_diff:.2f}"
            if mean_diff < MIN_SCENE_PIXEL_DIFF:
                diff_ok = False
                failures.append(
                    f"Scene {s_idx + 1} terlalu mirip dengan Scene {s_idx} "
                    f"(mean_pixel_diff={mean_diff:.2f} < {MIN_SCENE_PIXEL_DIFF})"
                )
        prev_arr = cur_arr

        rich_ok = (
            metrics["edge_density"] >= PREFLIGHT_MIN_EDGE_DENSITY
            and metrics["color_std"] >= PREFLIGHT_MIN_COLOR_STD
            and metrics["dyn_range"] >= PREFLIGHT_MIN_DYNAMIC_RANGE
        )
        tag = "OK" if (rich_ok and diff_ok) else "FAIL"
        print(
            f"[PREFLIGHT-3D] Scene {s_idx + 1}/{len(scenes)} {tag} | "
            f"edge_density={metrics['edge_density']:.4f} | "
            f"color_std={metrics['color_std']:.2f} | "
            f"dyn_range={metrics['dyn_range']:.1f} | "
            f"diff_prev={diff_str}"
        )
        if not rich_ok:
            failures.append(
                f"Scene {s_idx + 1} terlalu polos/kosong "
                f"(edge_density={metrics['edge_density']:.4f}, color_std={metrics['color_std']:.2f}, "
                f"dyn_range={metrics['dyn_range']:.1f})"
            )

    if failures:
        raise PreflightError("Preflight 3D quality gate gagal:\n- " + "\n- ".join(failures))
    print("[PREFLIGHT-3D] Semua adegan 3D lolos uji kualitas & perbedaan antar adegan!")
    return captured


def _build_overlay_fonts() -> tuple[dict[str, Any], dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont]]:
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
    return fonts, sub_font_cache


def _build_danger_vignette() -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = (xx - WIDTH * 0.5) / (WIDTH * 0.5)
    ny = (yy - HEIGHT * 0.5) / (HEIGHT * 0.5)
    rad = np.sqrt(nx * nx + ny * ny)
    return np.clip((rad - 0.35) / 0.85, 0.0, 1.0) ** 1.4


def render_episode_video_3d(
    custom_scenes_js: Path,
    aligned_json: Path,
    narration_wav: Path,
    out_mp4: Path,
    preview_grid_path: Path | None = None,
    storyboard_scenes: list[dict[str, Any]] | None = None,
) -> float:
    """Preflight-validate custom_scenes.js in Chromium SwiftShader, then render full 3D video."""
    from playwright.sync_api import sync_playwright

    alignment = json.loads(aligned_json.read_text(encoding="utf-8"))
    words = alignment["words"]
    scenes = alignment["scenes"]
    audio_duration = float(alignment["audio_duration"])
    sb_scenes = storyboard_scenes or []

    if audio_duration < MIN_DURATION_TRIGGER:
        total_duration = TARGET_MIN_DURATION
    else:
        total_duration = audio_duration + 0.5

    cta_start = audio_duration
    cta_duration = max(0.0, total_duration - cta_start)
    total_frames = int(math.ceil(total_duration * FPS))

    httpd, port = _start_local_server(HARNESS_DIR)
    browser = None
    try:
        with sync_playwright() as pw:
            browser, page, js_errors = _open_3d_page(pw, custom_scenes_js, port)
            _run_preflight_3d(page, js_errors, scenes, sb_scenes)

            print(
                f"[RENDER-3D] Audio={audio_duration:.2f}s -> Video={total_duration:.2f}s "
                f"({total_frames} frames @ {FPS}fps, CTA tail={cta_duration:.2f}s)"
            )

            mixed_wav = out_mp4.parent / "mixed_audio.wav"
            _mix_ambient_pad(narration_wav, total_duration, mixed_wav)

            chunks = _build_subtitle_chunks(words, chunk_size=3)
            fonts, sub_font_cache = _build_overlay_fonts()
            danger_vignette_mask = _build_danger_vignette()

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

            # Reset harness so Scene 0 builds cleanly from t=0
            page.evaluate("() => window.__colok3d.reset()")
            t_render_start = time.time()

            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            render_failed = False
            try:
                chunk_ptr = 0
                scene_ptr = 0
                last_scene_ptr = -1
                scene_start_gt = 0.0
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
                            last_scene_ptr = scene_ptr
                            prev_meter_val = last_seen_meter_val
                            cur_mv = _extract_meter_numeric(sc_data.get("meter"))
                            if cur_mv is not None:
                                last_seen_meter_val = cur_mv
                            print(
                                f"[RENDER-3D] Scene switch -> scene_idx={cur_scene_idx}/{len(scenes) - 1} | "
                                f"gt={gt:.2f}s | local_t=0.00s | dur={sc_dur:.2f}s"
                            )

                        sc_t = max(0.0, gt - scene_start_gt)
                        data_url = page.evaluate(
                            "([idx, t, dur, data]) => window.__colok3d.renderAt(idx, t, dur, data)",
                            [cur_scene_idx, sc_t, sc_dur, sc_data],
                        )
                        if js_errors:
                            raise PreflightError("JS error saat render 3D:\n" + "\n".join(js_errors))
                        base = _decode_data_url_rgb(data_url)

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
                    if (f_idx + 1) % 240 == 0:
                        elapsed = time.time() - t_render_start
                        rate = (f_idx + 1) / max(0.001, elapsed)
                        print(f"[RENDER-3D] Progress {f_idx + 1}/{total_frames} ({rate:.2f} fps)")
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

            if browser:
                browser.close()
    finally:
        httpd.server_close()

    final_dur = _probe_duration(out_mp4)
    size_bytes = out_mp4.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"[RENDER-3D] OK -> {out_mp4.name} ({final_dur:.2f}s, {size_mb:.2f} MB)")
    if size_bytes > MAX_FILE_BYTES:
        raise RuntimeError(f"Ukuran video {size_mb:.2f} MB melebihi batas 40 MB.")
    return final_dur


def run_selftest(preview_out: Path = Path("work/preview_3d_selftest.png")) -> int:
    """Internal 2-scene Three.js + Playwright SwiftShader smoke test & timing benchmark."""
    from playwright.sync_api import sync_playwright

    smoke_js = HARNESS_DIR / "smoke_3d_scenes.js"
    if not smoke_js.exists():
        raise RuntimeError(f"Smoke test JS tidak ditemukan: {smoke_js}")

    scenes = [
        {"index": 0, "headline": "ORBIT PLANET", "start": 0.0, "end": 4.0},
        {"index": 1, "headline": "KAPAL SELAM", "start": 4.0, "end": 8.0},
    ]
    sb_scenes = [
        {
            "headline": "ORBIT PLANET",
            "meter": {"label": "GRAVITASI", "value": 38, "from": 100, "color": "cyan", "trend": "down"},
            "overlay": {"type": "opening_banner", "ribbon": "TES 3D", "part": "SCENE 1: SPACE", "time_badge": "WEBGL SWIFTSHADER"},
        },
        {
            "headline": "KAPAL SELAM",
            "mood_tint": "night_dark",
            "meter": {"label": "TEKANAN", "value": 92, "from": 38, "color": "amber", "trend": "up"},
            "overlay": {"type": "fact_pill", "tag": "FAKTA", "text": "Model 3D cel-shaded aktif di runner CPU"},
        },
    ]

    httpd, port = _start_local_server(HARNESS_DIR)
    try:
        with sync_playwright() as pw:
            browser, page, js_errors = _open_3d_page(pw, smoke_js, port)
            _run_preflight_3d(page, js_errors, scenes, sb_scenes)

            # Benchmark 24 frames (12 per scene) with full overlay composition
            fonts, sub_font_cache = _build_overlay_fonts()
            danger_mask = _build_danger_vignette()
            page.evaluate("() => window.__colok3d.reset()")

            bench_frames = 24
            preview_frames: list[Image.Image] = []
            t0 = time.time()
            for i in range(bench_frames):
                s_idx = 0 if i < 12 else 1
                local_t = (i % 12) / float(FPS)
                sc_data = sb_scenes[s_idx]
                data_url = page.evaluate(
                    "([idx, t, dur, data]) => window.__colok3d.renderAt(idx, t, dur, data)",
                    [s_idx, local_t, 4.0, sc_data],
                )
                img = _decode_data_url_rgb(data_url)
                if sc_data.get("mood_tint"):
                    img = _apply_mood_tint(img, sc_data["mood_tint"], i / float(FPS), danger_mask)
                comp = _draw_zerohourodds_overlays(
                    img=img,
                    global_t=i / float(FPS),
                    scene_t=local_t,
                    scene_data=sc_data,
                    prev_meter_val=100.0 if s_idx == 0 else 38.0,
                    active_chunk={
                        "words": [
                            {"word": "TES", "start": 0.0, "end": 0.4},
                            {"word": "RENDER", "start": 0.4, "end": 0.8},
                            {"word": "3D", "start": 0.8, "end": 1.2},
                        ]
                    },
                    fonts=fonts,
                    sub_font_cache=sub_font_cache,
                    show_cta_badge=False,
                )
                if i in (2, 9, 14, 21):
                    preview_frames.append(comp)
            elapsed = time.time() - t0
            browser.close()

            if js_errors:
                raise PreflightError("JS errors selama selftest 3D:\n" + "\n".join(js_errors))

            preview_out.parent.mkdir(parents=True, exist_ok=True)
            _save_preview_grid(preview_frames, preview_out)

            ms_per_frame = (elapsed / bench_frames) * 1000.0
            fps_rate = bench_frames / max(0.001, elapsed)
            est_70s_min = (70 * FPS * (elapsed / bench_frames)) / 60.0
            print(
                f"[SELFTEST-3D] OK | {bench_frames} frames in {elapsed:.2f}s "
                f"({ms_per_frame:.1f} ms/frame, {fps_rate:.2f} fps)"
            )
            print(f"[SELFTEST-3D] Estimasi render 70 detik (1680 frames @ 24fps): ~{est_70s_min:.1f} menit")
            print(f"[SELFTEST-3D] Preview grid tersimpan di {preview_out}")
            return 0
    finally:
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Colok 3D Toon renderer (Three.js + Playwright SwiftShader)")
    parser.add_argument("--selftest", action="store_true", help="Run 2-scene SwiftShader WebGL smoke test")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(run_selftest())
    print("Use --selftest or import render_episode_video_3d from bridge_worker.py")
    sys.exit(0)
