"""Main worker entrypoint: Google Drive outbox -> dual-mode render -> Buffer multi-channel cross-post."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from align_subtitles import align_narration
from gdrive_client import GDriveClient
from publish_buffer import (
    get_or_discover_config,
    introspect_post_metadata_schema,
    publish_video_to_all_channels,
)
from render_3d import render_episode_video_3d, run_selftest as run_3d_selftest
from render_video import render_episode_video
from tts_engine import extract_scenes, generate_narration

WORK_DIR = Path("work")
EPISODE_DIR = WORK_DIR / "episode"
LOG_PATH = Path("state/uploaded_log.json")
WIB = timezone(timedelta(hours=7))


def _is_true(val: str | bool | None) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes", "y")


def _append_log(entry: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if LOG_PATH.exists():
        try:
            records = json.loads(LOG_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []
    records.append(entry)
    LOG_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def _select_episode_folder(
    drive: GDriveClient,
    outbox_id: str,
    folder_name: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if folder_name:
        folder = drive.find_subfolder_by_name(outbox_id, folder_name)
        if not folder:
            print(f"[DRIVE] Folder '{folder_name}' tidak ditemukan di outbox/.")
            return None, []
        return folder, drive.list_files(folder["id"])

    subfolders = drive.list_subfolders(outbox_id)
    for folder in subfolders:
        files = drive.list_files(folder["id"])
        names = {f["name"] for f in files}
        if "READY.flag" in names:
            return folder, files
    return None, []


def _refresh_and_log_buffer(buffer_key: str) -> None:
    if not buffer_key:
        print("[CHECK] BUFFER_API_KEY belum diset.")
        return
    try:
        cfg = get_or_discover_config(api_key=buffer_key, force_refresh=True)
        channels = cfg.get("channels") or []
        print(f"[BUFFER] Total channels aktif: {len(channels)} (org={cfg['organizationId']})")
        for ch in channels:
            print(f"  - [{ch['service']}] {ch['name']} (id={ch['id']})")
        introspect_post_metadata_schema(buffer_key)
    except Exception as exc:  # noqa: BLE001
        print(f"[CHECK] Buffer discovery warning: {exc}")


def _smoke_check_without_drive(buffer_key: str) -> int:
    print("[CHECK] Google Drive secrets belum dipasang (GDRIVE_SA_JSON / FOLDER_ID kosong).")
    _refresh_and_log_buffer(buffer_key)
    print("[CHECK] FFmpeg binary:", shutil.which("ffmpeg") or "MISSING")
    print("[CHECK] Dry-run smoke check selesai tanpa error.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Colok Story Google Drive -> Buffer cross-post bridge worker")
    parser.add_argument("--folder-name", default="", help="Specific subfolder in outbox/")
    parser.add_argument("--dry-run", default="false", help="Set 'true' to skip Buffer publish and Drive move")
    args = parser.parse_args()

    folder_name = str(args.folder_name or "").strip()
    dry_run = _is_true(args.dry_run)
    print(f"[BRIDGE] Start | folder_name='{folder_name}' | dry_run={dry_run}")

    sa_json = (os.getenv("GDRIVE_SA_JSON") or "").strip()
    outbox_id = (os.getenv("GDRIVE_OUTBOX_FOLDER_ID") or "").strip()
    uploaded_id = (os.getenv("GDRIVE_UPLOADED_FOLDER_ID") or "").strip()
    buffer_key = (os.getenv("BUFFER_API_KEY") or "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    if not (sa_json and outbox_id and uploaded_id):
        if dry_run:
            return _smoke_check_without_drive(buffer_key)
        print("[ERROR] GDRIVE_SA_JSON, GDRIVE_OUTBOX_FOLDER_ID, atau GDRIVE_UPLOADED_FOLDER_ID belum diset.")
        return 1

    # Always refresh channel cache, introspect schema, and run 3D WebGL selftest during dry_run when outbox empty
    if dry_run:
        _refresh_and_log_buffer(buffer_key)

    drive = GDriveClient(sa_json)
    folder, files = _select_episode_folder(drive, outbox_id, folder_name)
    if not folder:
        if dry_run:
            print("[BRIDGE] Menjalankan selftest 3D Three.js + Playwright SwiftShader...")
            run_3d_selftest()
        print("[DRIVE] Tidak ada folder siap (READY.flag) di outbox/. Exit 0.")
        return 0

    ep_name = folder["name"]
    ep_id = folder["id"]
    print(f"[DRIVE] Memproses episode: {ep_name} (id={ep_id})")

    if EPISODE_DIR.exists():
        shutil.rmtree(EPISODE_DIR)
    EPISODE_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    file_map = {f["name"]: f for f in files}
    for fname in ("video.mp4", "caption.txt", "storyboard.json", "custom_scenes.js", "custom_scenes.py"):
        if fname in file_map:
            print(f"[DRIVE] Downloading {fname}...")
            drive.download_file(file_map[fname]["id"], EPISODE_DIR / fname)

    caption_path = EPISODE_DIR / "caption.txt"
    caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else f"{ep_name} #sains #colokstory"

    storyboard_path = EPISODE_DIR / "storyboard.json"
    storyboard: dict[str, Any] | list[Any] | None = None
    if storyboard_path.exists():
        try:
            storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[BRIDGE] Warning gagal parse storyboard.json: {exc}")

    video_path = EPISODE_DIR / "video.mp4"
    audio_status = "pre-rendered"
    mode = "A"
    duration_sec = 0.0

    if video_path.exists():
        print("[BRIDGE] Mode A terdeteksi (video.mp4 sudah ada) -> langsung cross-post.")
    else:
        mode = "B"
        custom_js_path = EPISODE_DIR / "custom_scenes.js"
        custom_py_path = EPISODE_DIR / "custom_scenes.py"
        has_3d = custom_js_path.exists()
        has_2d = custom_py_path.exists()
        if storyboard is None or not (has_3d or has_2d):
            msg = (
                f"Folder '{ep_name}' tidak punya video.mp4 dan tidak lengkap untuk Mode B "
                "(butuh storyboard.json + custom_scenes.js atau custom_scenes.py)."
            )
            (WORK_DIR / "ERROR.log").write_text(msg + "\n", encoding="utf-8")
            drive.upload_text(ep_id, "ERROR.log", msg + "\n")
            print(f"[ERROR] {msg}")
            return 1
        engine_label = "3D Three.js Toon" if has_3d else "2D Python"
        print(f"[BRIDGE] Mode B ({engine_label}) terdeteksi -> TTS -> Whisper Align -> Preflight -> Render FFmpeg.")
        try:
            scenes = extract_scenes(storyboard)
            sb_raw_scenes = (
                storyboard.get("scenes")
                if isinstance(storyboard, dict)
                else (storyboard if isinstance(storyboard, list) else [])
            ) or []

            narr_wav = WORK_DIR / "narration_raw.wav"
            _narr_dur, audio_status = generate_narration(scenes, narr_wav, gemini_api_key=gemini_key)

            aligned_json = WORK_DIR / "aligned_words.json"
            align_narration(narr_wav, scenes, aligned_json, model_size="base")

            video_path = WORK_DIR / "video.mp4"
            preview_grid = WORK_DIR / "preview_grid.png"
            if has_3d:
                mode = "B-3D"
                duration_sec = render_episode_video_3d(
                    custom_js_path,
                    aligned_json,
                    narr_wav,
                    video_path,
                    preview_grid,
                    storyboard_scenes=sb_raw_scenes,
                )
            else:
                mode = "B-2D"
                duration_sec = render_episode_video(
                    custom_py_path,
                    aligned_json,
                    narr_wav,
                    video_path,
                    preview_grid,
                    storyboard_scenes=sb_raw_scenes,
                )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            error_text = (
                f"Episode: {ep_name}\n"
                f"Timestamp WIB: {datetime.now(WIB).isoformat()}\n"
                f"Error: {type(exc).__name__}: {exc}\n\n"
                f"Traceback:\n{tb}\n"
            )
            (WORK_DIR / "ERROR.log").write_text(error_text, encoding="utf-8")
            print(f"[ERROR] ABORT sebelum upload ke Buffer/TikTok!\n{error_text}")
            try:
                drive.upload_text(ep_id, "ERROR.log", error_text)
            except Exception as upload_exc:  # noqa: BLE001
                print(f"[DRIVE] Warning gagal upload ERROR.log: {upload_exc}")
            print("[BRIDGE] Folder dibiarkan di outbox/ dan TIDAK di-upload ke Buffer.")
            return 1

    buffer_result = publish_video_to_all_channels(
        video_path=video_path,
        caption=caption,
        storyboard=storyboard,
        api_key=buffer_key,
        dry_run=dry_run,
    )
    buffer_result.update(
        {
            "folder_name": ep_name,
            "mode": mode,
            "audio_status": audio_status,
            "duration_sec": round(duration_sec, 2),
            "timestamp_wib": datetime.now(WIB).isoformat(),
        }
    )
    (WORK_DIR / "buffer_result.json").write_text(json.dumps(buffer_result, ensure_ascii=False, indent=2), encoding="utf-8")

    if not dry_run:
        success_count = int(buffer_result.get("success_count") or 0)
        if success_count >= 1:
            print(
                f"[DRIVE] {success_count}/{buffer_result.get('channel_count', 0)} channel berhasil -> "
                f"memindahkan '{ep_name}' dari outbox/ ke uploaded/..."
            )
            drive.move_folder(ep_id, outbox_id, uploaded_id)
            drive.upload_json(ep_id, "buffer_result.json", buffer_result)
            _append_log(buffer_result)
            print("[BRIDGE] Selesai cross-post + pindah folder + update state/uploaded_log.json.")
        else:
            _append_log(buffer_result)
            print("[ERROR] Semua channel gagal publish (0 berhasil). Folder tetap di outbox/ untuk retry.")
            return 1
    else:
        print("[BRIDGE] dry_run=true -> Drive folder TIDAK dipindah, uploaded_log.json TIDAK diubah.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
