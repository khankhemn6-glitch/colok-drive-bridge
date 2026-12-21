"""Backfill worker: scan ColokStory_Auto/uploaded/ and cross-post episodes missing
Instagram Reels and/or YouTube Shorts (NEVER re-uploading to TikTok).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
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
from render_video import render_episode_video
from tts_engine import extract_scenes, generate_narration

WORK_DIR = Path("work")
EPISODE_DIR = WORK_DIR / "backfill_episode"
LOG_PATH = Path("state/uploaded_log.json")
TARGET_BACKFILL_SERVICES = ("instagram", "youtube")
SLEEP_BETWEEN_EPISODES_SEC = 15
WIB = timezone(timedelta(hours=7))


def _is_true(val: str | bool | None) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes", "y")


def _load_log_records() -> list[dict[str, Any]]:
    if not LOG_PATH.exists():
        return []
    try:
        data = json.loads(LOG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _save_log_records(records: list[dict[str, Any]]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_published_services(record: dict[str, Any] | None) -> dict[str, str]:
    """Return {service: post_id} for all services that already have a successful post_id."""
    done: dict[str, str] = {}
    if not record:
        return done
    rbs = record.get("results_by_service") or {}
    if isinstance(rbs, dict):
        for svc, info in rbs.items():
            if isinstance(info, dict) and info.get("status") == "published" and info.get("post_id"):
                done[svc.split(":")[0].lower()] = str(info["post_id"])
    for ch in record.get("channels") or []:
        if isinstance(ch, dict) and ch.get("status") == "published" and ch.get("post_id"):
            done[str(ch.get("service") or "").lower()] = str(ch["post_id"])
    return done


def _merge_episode_result(base: dict[str, Any] | None, new_res: dict[str, Any], folder_name: str) -> dict[str, Any]:
    merged = dict(base) if base else {"folder_name": folder_name}
    merged.setdefault("results_by_service", {})
    merged.setdefault("channels", [])

    # Preserve existing successful service entries (especially TikTok!)
    rbs: dict[str, Any] = dict(merged["results_by_service"])
    for key, val in (new_res.get("results_by_service") or {}).items():
        # Never overwrite an already-published post_id with a failed retry
        prev = rbs.get(key)
        if isinstance(prev, dict) and prev.get("status") == "published" and prev.get("post_id"):
            continue
        rbs[key] = val

    merged["results_by_service"] = rbs
    merged["channels"] = list(rbs.values())
    merged["asset_id"] = new_res.get("asset_id") or merged.get("asset_id") or ""
    merged["organizationId"] = new_res.get("organizationId") or merged.get("organizationId") or ""
    merged["channel_count"] = len(merged["channels"])
    merged["success_count"] = sum(1 for c in merged["channels"] if isinstance(c, dict) and c.get("status") == "published")
    merged["failed_count"] = sum(1 for c in merged["channels"] if isinstance(c, dict) and c.get("status") == "failed")
    merged["status"] = "published" if merged["failed_count"] == 0 and merged["success_count"] > 0 else (
        "partial" if merged["success_count"] > 0 else "failed"
    )
    merged["backfill_updated_utc"] = datetime.now(timezone.utc).isoformat()
    merged["backfill_updated_wib"] = datetime.now(WIB).isoformat()
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill missing Instagram/YouTube posts from uploaded/")
    parser.add_argument("--dry-run", default="false", help="Set 'true' to preview without publishing")
    args = parser.parse_args()
    dry_run = _is_true(args.dry_run)

    print(f"[BACKFILL] Start | dry_run={dry_run} | targets={TARGET_BACKFILL_SERVICES} (TikTok SKIPPED)")

    sa_json = (os.getenv("GDRIVE_SA_JSON") or "").strip()
    uploaded_id = (os.getenv("GDRIVE_UPLOADED_FOLDER_ID") or "").strip()
    buffer_key = (os.getenv("BUFFER_API_KEY") or "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    if not (sa_json and uploaded_id and buffer_key):
        print("[ERROR] GDRIVE_SA_JSON, GDRIVE_UPLOADED_FOLDER_ID, atau BUFFER_API_KEY belum diset.")
        return 1

    # Always refresh channels & introspect live schema so newly connected IG/YT appear immediately
    cfg = get_or_discover_config(api_key=buffer_key, force_refresh=True)
    active_channels = cfg.get("channels") or []
    print(f"[BUFFER] Active channels ({len(active_channels)}):")
    for ch in active_channels:
        print(f"  - [{ch['service']}] {ch['name']} (id={ch['id']})")
    introspect_post_metadata_schema(buffer_key)

    backfill_channels = [
        ch for ch in active_channels if str(ch.get("service") or "").lower() in TARGET_BACKFILL_SERVICES
    ]
    if not backfill_channels:
        print("[BACKFILL] Tidak ada channel instagram/youtube aktif di Buffer. Exit 0.")
        return 0

    drive = GDriveClient(sa_json)
    subfolders = drive.list_subfolders(uploaded_id)
    subfolders.sort(key=lambda f: f.get("name") or "")
    print(f"[BACKFILL] Ditemukan {len(subfolders)} subfolder di ColokStory_Auto/uploaded/")

    records = _load_log_records()
    record_idx_by_folder: dict[str, int] = {}
    for idx, rec in enumerate(records):
        fn = str(rec.get("folder_name") or "")
        if fn:
            record_idx_by_folder[fn] = idx

    summary_items: list[dict[str, Any]] = []
    processed_count = 0

    for folder in subfolders:
        ep_name = str(folder.get("name") or "")
        ep_id = str(folder.get("id") or "")
        files = drive.list_files(ep_id)
        file_map = {f["name"]: f for f in files}

        # Combine repo log record with Drive buffer_result.json if present
        existing_rec = records[record_idx_by_folder[ep_name]] if ep_name in record_idx_by_folder else None
        if "buffer_result.json" in file_map:
            try:
                tmp_br = WORK_DIR / f"br_{ep_name}.json"
                drive.download_file(file_map["buffer_result.json"]["id"], tmp_br)
                drive_rec = json.loads(tmp_br.read_text(encoding="utf-8"))
                existing_rec = _merge_episode_result(existing_rec, drive_rec, ep_name)
            except Exception as exc:  # noqa: BLE001
                print(f"[BACKFILL] Warning baca buffer_result.json {ep_name}: {exc}")

        done_services = _get_published_services(existing_rec)
        missing_services = [
            str(ch["service"]).lower()
            for ch in backfill_channels
            if str(ch["service"]).lower() not in done_services
        ]

        if not missing_services:
            print(f"[BACKFILL] SKIP {ep_name} -> sudah lengkap ({list(done_services.keys())})")
            continue

        print(
            f"[BACKFILL] CANDIDATE {ep_name} | already={done_services} | missing={missing_services}"
        )

        if dry_run:
            summary_items.append(
                {"folder_name": ep_name, "missing_services": missing_services, "status": "dry_run"}
            )
            continue

        if processed_count > 0:
            print(f"[BACKFILL] Jeda {SLEEP_BETWEEN_EPISODES_SEC}s antar episode untuk hindari rate limit...")
            time.sleep(SLEEP_BETWEEN_EPISODES_SEC)
        processed_count += 1

        if EPISODE_DIR.exists():
            shutil.rmtree(EPISODE_DIR)
        EPISODE_DIR.mkdir(parents=True, exist_ok=True)
        WORK_DIR.mkdir(parents=True, exist_ok=True)

        for fname in ("video.mp4", "caption.txt", "storyboard.json", "custom_scenes.py"):
            if fname in file_map:
                print(f"[DRIVE] Downloading {ep_name}/{fname}...")
                drive.download_file(file_map[fname]["id"], EPISODE_DIR / fname)

        caption_path = EPISODE_DIR / "caption.txt"
        caption = (
            caption_path.read_text(encoding="utf-8").strip()
            if caption_path.exists()
            else f"{ep_name} #sains #colokstory"
        )
        storyboard_path = EPISODE_DIR / "storyboard.json"
        storyboard: Any = None
        if storyboard_path.exists():
            try:
                storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[BACKFILL] Warning parse storyboard.json {ep_name}: {exc}")

        existing_asset_id = str((existing_rec or {}).get("asset_id") or "")
        video_path: Path | None = EPISODE_DIR / "video.mp4" if (EPISODE_DIR / "video.mp4").exists() else None

        try:
            # Check if we can reuse existing Buffer asset_id directly before re-rendering
            from publish_buffer import check_asset_ready

            can_reuse_asset = bool(
                existing_asset_id and check_asset_ready(existing_asset_id, cfg["organizationId"], buffer_key)
            )
            if not can_reuse_asset and video_path is None:
                custom_py_path = EPISODE_DIR / "custom_scenes.py"
                if storyboard is None or not custom_py_path.exists():
                    raise RuntimeError(
                        f"{ep_name} tidak punya asset_id aktif, tidak punya video.mp4, "
                        "dan tidak lengkap untuk Mode B render (butuh storyboard.json + custom_scenes.py)."
                    )
                print(f"[BACKFILL] Asset lama tidak tersedia & video.mp4 tidak ada -> Mode B render {ep_name}...")
                scenes = extract_scenes(storyboard)
                sb_raw_scenes = (
                    storyboard.get("scenes")
                    if isinstance(storyboard, dict)
                    else (storyboard if isinstance(storyboard, list) else [])
                ) or []
                narr_wav = WORK_DIR / "narration_raw.wav"
                generate_narration(scenes, narr_wav, gemini_api_key=gemini_key)
                aligned_json = WORK_DIR / "aligned_words.json"
                align_narration(narr_wav, scenes, aligned_json, model_size="base")
                video_path = WORK_DIR / "video.mp4"
                render_episode_video(
                    custom_py_path,
                    aligned_json,
                    narr_wav,
                    video_path,
                    WORK_DIR / "preview_grid.png",
                    storyboard_scenes=sb_raw_scenes,
                )

            pub_res = publish_video_to_all_channels(
                video_path=video_path,
                caption=caption,
                storyboard=storyboard,
                api_key=buffer_key,
                dry_run=False,
                target_services=set(missing_services),
                existing_asset_id=existing_asset_id if can_reuse_asset else None,
            )

            merged = _merge_episode_result(existing_rec, pub_res, ep_name)
            if ep_name in record_idx_by_folder:
                records[record_idx_by_folder[ep_name]] = merged
            else:
                record_idx_by_folder[ep_name] = len(records)
                records.append(merged)
            _save_log_records(records)

            # Try updating buffer_result.json in Drive (gracefully warns on My Drive 403 SA quota)
            try:
                drive.upload_json(ep_id, "buffer_result.json", merged)
            except Exception as upload_exc:  # noqa: BLE001
                print(f"[DRIVE] Warning update buffer_result.json {ep_name}: {upload_exc}")

            summary_items.append(
                {
                    "folder_name": ep_name,
                    "attempted_services": missing_services,
                    "reused_asset": can_reuse_asset,
                    "results_by_service": pub_res.get("results_by_service"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[BACKFILL] ERROR pada {ep_name}: {exc}")
            summary_items.append(
                {
                    "folder_name": ep_name,
                    "attempted_services": missing_services,
                    "status": "error",
                    "error": str(exc)[:400],
                }
            )

    summary = {
        "dry_run": dry_run,
        "target_services": list(TARGET_BACKFILL_SERVICES),
        "processed_count": len(summary_items),
        "items": summary_items,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "backfill_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[BACKFILL] Selesai | processed={len(summary_items)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
