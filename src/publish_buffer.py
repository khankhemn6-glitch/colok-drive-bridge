"""Buffer GraphQL + native single-request tus video uploader for TikTok @colok_story."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BUFFER_GRAPHQL_URL = "https://api.buffer.com"
BUFFER_UPLOAD_URL = "https://uploads.buffer.com/uploads"
TARGET_HANDLE = "colok_story"
DEFAULT_CONFIG_PATH = Path("state/buffer_config.json")


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(value))
    if not cleaned:
        raise ValueError(f"ID Buffer tidak valid: {value!r}")
    return cleaned


def _graphql(api_key: str, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.post(
        BUFFER_GRAPHQL_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"query": query, "variables": variables or {}},
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Buffer GraphQL HTTP {resp.status_code}: {resp.text[:300]}")
    payload = resp.json()
    if payload.get("errors"):
        raise RuntimeError(f"Buffer GraphQL errors: {payload['errors']}")
    return payload.get("data") or {}


def get_or_discover_config(
    api_key: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, str]:
    """Load cached organizationId & TikTok channelId, discovering once if missing."""
    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if cfg.get("organizationId") and cfg.get("channelId"):
            return cfg

    token = (api_key or os.getenv("BUFFER_API_KEY") or "").strip()
    if not token:
        raise RuntimeError("BUFFER_API_KEY tidak tersedia.")

    org_data = _graphql(
        token,
        """
        query GetOrganizations {
          account {
            organizations {
              id
              name
            }
          }
        }
        """,
    )
    orgs = (org_data.get("account") or {}).get("organizations") or []
    if not orgs:
        raise RuntimeError("Tidak ada organization ditemukan di akun Buffer ini.")

    chosen_org: dict[str, Any] | None = None
    chosen_channel: dict[str, Any] | None = None

    for org in orgs:
        org_id = _safe_id(org["id"])
        ch_data = _graphql(
            token,
            f"""
            query GetChannels {{
              channels(input: {{ organizationId: "{org_id}" }}) {{
                id
                name
                displayName
                service
              }}
            }}
            """,
        )
        channels = ch_data.get("channels") or []
        tiktoks = [c for c in channels if str(c.get("service", "")).lower() == "tiktok"]
        if not tiktoks:
            continue
        exact = [
            c
            for c in tiktoks
            if TARGET_HANDLE in str(c.get("name", "")).lower()
            or TARGET_HANDLE in str(c.get("displayName", "")).lower()
        ]
        chosen_org = org
        chosen_channel = exact[0] if exact else tiktoks[0]
        break

    if not chosen_org or not chosen_channel:
        raise RuntimeError("Channel TikTok @colok_story tidak ditemukan di Buffer.")

    cfg = {
        "organizationId": str(chosen_org["id"]),
        "organizationName": str(chosen_org.get("name") or ""),
        "channelId": str(chosen_channel["id"]),
        "channelName": str(chosen_channel.get("name") or chosen_channel.get("displayName") or ""),
        "service": "tiktok",
        "discoveredAt": datetime.now(timezone.utc).isoformat(),
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[BUFFER] Discovered & cached TikTok channel '{cfg['channelName']}' (org={cfg['organizationId']})")
    return cfg


def upload_video_tus(video_path: Path, organization_id: str, api_key: str) -> tuple[str, str]:
    """Single-request tus upload to https://uploads.buffer.com/uploads."""
    file_size = video_path.stat().st_size
    metadata = f"filename {_b64(video_path.name)},organizationId {_b64(organization_id)}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Tus-Resumable": "1.0.0",
        "Content-Type": "application/offset+octet-stream",
        "Upload-Length": str(file_size),
        "Upload-Metadata": metadata,
    }
    print(f"[BUFFER] Uploading {video_path.name} ({file_size / (1024 * 1024):.2f} MB) via tus...")
    with video_path.open("rb") as fh:
        resp = requests.post(BUFFER_UPLOAD_URL, headers=headers, data=fh, timeout=300)

    if resp.status_code not in (200, 201, 204):
        raise RuntimeError(f"Buffer tus upload HTTP {resp.status_code}: {resp.text[:300]}")

    asset_id = ""
    status = "processing"
    if resp.text.strip():
        try:
            body = resp.json()
            asset_id = str(body.get("id") or body.get("assetId") or "")
            status = str(body.get("status") or status)
        except ValueError:
            pass

    if not asset_id:
        loc = resp.headers.get("Location") or ""
        if loc:
            asset_id = loc.rstrip("/").split("/")[-1]

    if not asset_id:
        raise RuntimeError("Buffer upload berhasil tetapi asset id tidak ditemukan di response.")

    print(f"[BUFFER] Upload OK -> asset_id={asset_id}, status={status}")
    return asset_id, status


def wait_for_asset_ready(
    asset_id: str,
    organization_id: str,
    api_key: str,
    timeout_sec: int = 180,
) -> str:
    """Poll Buffer assets query until status == 'ready'."""
    deadline = time.time() + timeout_sec
    safe_org = _safe_id(organization_id)
    safe_asset = _safe_id(asset_id)
    query = f"""
    query GetAssets {{
      assets(input: {{ organizationId: "{safe_org}", ids: ["{safe_asset}"] }}) {{
        edges {{
          node {{
            id
            status
          }}
        }}
      }}
    }}
    """
    while time.time() < deadline:
        data = _graphql(api_key, query)
        edges = ((data.get("assets") or {}).get("edges")) or []
        if edges:
            node = edges[0].get("node") or {}
            status = str(node.get("status") or "").lower()
            print(f"[BUFFER] Asset {asset_id} status={status}")
            if status == "ready":
                return status
            if status == "failed":
                raise RuntimeError(f"Buffer asset processing failed (id={asset_id}).")
        time.sleep(5)
    raise RuntimeError(f"Timeout menunggu Buffer asset ready (id={asset_id}).")


def publish_video_to_buffer(
    video_path: Path,
    caption: str,
    api_key: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload video and publish immediately (mode: shareNow) to TikTok @colok_story."""
    token = (api_key or os.getenv("BUFFER_API_KEY") or "").strip()
    if not token:
        raise RuntimeError("BUFFER_API_KEY tidak tersedia.")

    cfg = get_or_discover_config(api_key=token, config_path=config_path)
    if dry_run:
        print("[BUFFER] dry_run=true -> skip tus upload & createPost mutation.")
        return {
            "status": "dry_run",
            "organizationId": cfg["organizationId"],
            "channelId": cfg["channelId"],
            "channelName": cfg["channelName"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    asset_id, status = upload_video_tus(video_path, cfg["organizationId"], token)
    if status.lower() != "ready":
        wait_for_asset_ready(asset_id, cfg["organizationId"], token)

    mutation = """
    mutation CreatePost($input: CreatePostInput!) {
      createPost(input: $input) {
        ... on PostActionSuccess {
          post {
            id
            text
            status
          }
        }
        ... on MutationError {
          message
        }
      }
    }
    """
    variables = {
        "input": {
            "channelId": cfg["channelId"],
            "text": caption.strip(),
            "schedulingType": "automatic",
            "mode": "shareNow",
            "assets": [
                {
                    "video": {
                        "id": asset_id,
                        "metadata": {
                            "thumbnailOffset": 2000,
                        },
                    }
                }
            ],
        }
    }
    data = _graphql(token, mutation, variables)
    result = data.get("createPost") or {}
    if result.get("message") and not result.get("post"):
        raise RuntimeError(f"Buffer createPost error: {result['message']}")

    post = result.get("post") or {}
    post_id = str(post.get("id") or "")
    print(f"[BUFFER] PUBLISHED -> post_id={post_id}")
    return {
        "status": "published",
        "post_id": post_id,
        "asset_id": asset_id,
        "channelId": cfg["channelId"],
        "channelName": cfg["channelName"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
