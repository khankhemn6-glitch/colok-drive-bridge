"""Buffer GraphQL + native single-request tus video uploader for multi-channel cross-posting
(TikTok, Instagram Reels, YouTube Shorts) using 1 BUFFER_API_KEY and 1 reused assetId.
"""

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
DEFAULT_CONFIG_PATH = Path("state/buffer_config.json")
MAX_YOUTUBE_TITLE_LEN = 95
YOUTUBE_SCIENCE_CATEGORY_ID = "28"  # Science & Technology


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
        raise RuntimeError(f"Buffer GraphQL HTTP {resp.status_code}: {resp.text[:400]}")
    payload = resp.json()
    if payload.get("errors"):
        raise RuntimeError(f"Buffer GraphQL errors: {payload['errors']}")
    return payload.get("data") or {}


def introspect_post_metadata_schema(api_key: str) -> dict[str, Any]:
    """Read-only GraphQL introspection of Buffer post creation & platform metadata types."""
    type_names = [
        "CreatePostInput",
        "PostInputMetaData",
        "InstagramPostMetadataInput",
        "YoutubePostMetadataInput",
        "TikTokPostMetadataInput",
        "InstagramPostType",
        "PostType",
        "YoutubePrivacy",
        "YoutubePostType",
    ]
    summary: dict[str, Any] = {}
    for name in type_names:
        query = f"""
        query IntrospectType {{
          __type(name: "{name}") {{
            name
            kind
            inputFields {{
              name
              type {{
                kind
                name
                ofType {{
                  kind
                  name
                  ofType {{
                    kind
                    name
                  }}
                }}
              }}
            }}
            enumValues {{
              name
            }}
          }}
        }}
        """
        try:
            data = _graphql(api_key, query)
            tinfo = data.get("__type")
            if not tinfo:
                continue
            kind = tinfo.get("kind")
            if kind == "INPUT_OBJECT":
                fields = []
                for f in tinfo.get("inputFields") or []:
                    ft = f.get("type") or {}
                    tlabel = (
                        ft.get("name")
                        or ((ft.get("ofType") or {}).get("name"))
                        or (((ft.get("ofType") or {}).get("ofType") or {}).get("name"))
                        or ft.get("kind")
                    )
                    fields.append(f"{f['name']}: {tlabel}")
                summary[name] = fields
                print(f"[SCHEMA] {name} ({kind}): {', '.join(fields)}")
            elif kind == "ENUM":
                vals = [ev["name"] for ev in (tinfo.get("enumValues") or [])]
                summary[name] = vals
                print(f"[SCHEMA] {name} (ENUM): {', '.join(vals)}")
        except Exception as exc:  # noqa: BLE001
            print(f"[SCHEMA] Introspect {name} skipped: {exc}")
    return summary


def get_or_discover_config(
    api_key: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Load cached Buffer organizations + ALL connected channels, refreshing when needed."""
    if not force_refresh and config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if cfg.get("organizationId") and isinstance(cfg.get("channels"), list) and cfg["channels"]:
                return cfg
            print("[BUFFER] Legacy/empty buffer_config.json detected -> refreshing all channels...")
        except json.JSONDecodeError:
            print("[BUFFER] Invalid buffer_config.json -> refreshing all channels...")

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

    discovered_channels: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    primary_org = orgs[0]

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
        for ch in ch_data.get("channels") or []:
            ch_id = str(ch.get("id") or "")
            if not ch_id or ch_id in seen_ids:
                continue
            seen_ids.add(ch_id)
            discovered_channels.append(
                {
                    "id": ch_id,
                    "name": str(ch.get("name") or ch.get("displayName") or ""),
                    "displayName": str(ch.get("displayName") or ch.get("name") or ""),
                    "service": str(ch.get("service") or "").lower(),
                    "organizationId": str(org["id"]),
                }
            )

    if not discovered_channels:
        raise RuntimeError("Tidak ada channel aktif ditemukan di akun Buffer ini.")

    # Prefer the organization that owns the discovered channels
    primary_org_id = discovered_channels[0]["organizationId"]
    primary_org_name = next(
        (str(o.get("name") or "") for o in orgs if str(o.get("id")) == primary_org_id),
        str(primary_org.get("name") or ""),
    )

    cfg: dict[str, Any] = {
        "organizationId": primary_org_id,
        "organizationName": primary_org_name,
        "channels": discovered_channels,
        "discoveredAt": datetime.now(timezone.utc).isoformat(),
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = ", ".join(f"{c['service']}:{c['name']}" for c in discovered_channels)
    print(f"[BUFFER] Discovered & cached {len(discovered_channels)} channel(s): {summary}")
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
    print(f"[BUFFER] Uploading {video_path.name} ({file_size / (1024 * 1024):.2f} MB) ONCE via tus...")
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


def check_asset_ready(asset_id: str, organization_id: str, api_key: str) -> bool:
    """Quick single read-only check whether an existing Buffer asset_id is still status=ready."""
    if not asset_id:
        return False
    try:
        safe_org = _safe_id(organization_id)
        safe_asset = _safe_id(asset_id)
        query = f"""
        query CheckAsset {{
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
        data = _graphql(api_key, query)
        edges = ((data.get("assets") or {}).get("edges")) or []
        if not edges:
            return False
        status = str((edges[0].get("node") or {}).get("status") or "").lower()
        print(f"[BUFFER] Existing asset {asset_id} check -> status={status}")
        return status == "ready"
    except Exception as exc:  # noqa: BLE001
        print(f"[BUFFER] Existing asset {asset_id} check skipped: {exc}")
        return False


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


def _clean_youtube_title(raw: str, max_len: int = MAX_YOUTUBE_TITLE_LEN) -> str:
    # Remove control chars, newlines, and YouTube-disallowed angle brackets
    cleaned = re.sub(r"[\x00-\x1f\x7f<>]+", " ", raw or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return cut if len(cut) >= 20 else cleaned[:max_len].strip()


def build_youtube_title(caption: str, storyboard: dict[str, Any] | list[Any] | None = None) -> str:
    """Derive a clean <=95-char title from storyboard.topic or first sentence of caption."""
    candidate = ""
    if isinstance(storyboard, dict):
        for key in ("topic", "title", "youtube_title", "headline"):
            val = storyboard.get(key)
            if isinstance(val, str) and val.strip():
                candidate = val.strip()
                break

    if not candidate:
        first_line = next((ln.strip() for ln in (caption or "").splitlines() if ln.strip()), "")
        # Split on sentence punctuation while keeping text crisp
        first_sentence = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0] if first_line else ""
        # Strip trailing hashtags if title would become noisy
        candidate = re.sub(r"(?:\s+#\w+)+\s*$", "", first_sentence).strip() or first_line

    title = _clean_youtube_title(candidate, MAX_YOUTUBE_TITLE_LEN)
    return title or "Fakta Sains @colok_story"


def build_youtube_description(caption: str) -> str:
    text = (caption or "").strip()
    if re.search(r"#shorts\b", text, re.IGNORECASE):
        return text
    return f"{text}\n\n#Shorts".strip()


def _build_channel_create_post_input(
    channel: dict[str, str],
    asset_id: str,
    caption: str,
    storyboard: dict[str, Any] | list[Any] | None = None,
) -> dict[str, Any]:
    service = str(channel.get("service") or "").lower()
    clean_caption = (caption or "").strip()

    if service == "tiktok":
        return {
            "channelId": channel["id"],
            "text": clean_caption,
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

    if service == "instagram":
        return {
            "channelId": channel["id"],
            "text": clean_caption,
            "schedulingType": "automatic",
            "mode": "shareNow",
            "assets": [
                {
                    "video": {
                        "id": asset_id,
                    }
                }
            ],
            "metadata": {
                "instagram": {
                    "type": "reel",
                    "shouldShareToFeed": True,
                }
            },
        }

    if service == "youtube":
        yt_title = build_youtube_title(clean_caption, storyboard)
        yt_desc = build_youtube_description(clean_caption)
        return {
            "channelId": channel["id"],
            "text": yt_desc,
            "schedulingType": "automatic",
            "mode": "shareNow",
            "assets": [
                {
                    "video": {
                        "id": asset_id,
                    }
                }
            ],
            "metadata": {
                "youtube": {
                    "title": yt_title,
                    "type": "short",
                    "categoryId": YOUTUBE_SCIENCE_CATEGORY_ID,
                    "privacy": "public",
                    "madeForKids": False,
                    "notifySubscribers": True,
                }
            },
        }

    # Generic fallback for any other connected video channel
    return {
        "channelId": channel["id"],
        "text": clean_caption,
        "schedulingType": "automatic",
        "mode": "shareNow",
        "assets": [
            {
                "video": {
                    "id": asset_id,
                }
            }
        ],
    }


def publish_video_to_all_channels(
    video_path: Path | None,
    caption: str,
    storyboard: dict[str, Any] | list[Any] | None = None,
    api_key: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    dry_run: bool = False,
    target_services: set[str] | None = None,
    existing_asset_id: str | None = None,
    force_refresh_config: bool = False,
) -> dict[str, Any]:
    """Upload video once (or reuse ready asset_id) and cross-post (mode: shareNow) to target Buffer channels."""
    token = (api_key or os.getenv("BUFFER_API_KEY") or "").strip()
    if not token:
        raise RuntimeError("BUFFER_API_KEY tidak tersedia.")

    cfg = get_or_discover_config(
        api_key=token,
        config_path=config_path,
        force_refresh=(dry_run or force_refresh_config),
    )
    all_channels: list[dict[str, str]] = list(cfg.get("channels") or [])
    if target_services is not None:
        allowed = {s.lower() for s in target_services}
        channels = [c for c in all_channels if str(c.get("service") or "").lower() in allowed]
    else:
        channels = all_channels

    if not channels:
        raise RuntimeError(
            f"Tidak ada channel cocok di state/buffer_config.json (target_services={target_services})."
        )

    if dry_run:
        print(f"[BUFFER] dry_run=true -> verified {len(channels)} target channel(s); skipping tus upload & createPost.")
        results = []
        results_by_service: dict[str, Any] = {}
        for ch in channels:
            svc = ch.get("service", "unknown")
            entry = {
                "service": svc,
                "channelId": ch["id"],
                "channelName": ch.get("name") or "",
                "status": "dry_run",
            }
            if svc == "youtube":
                entry["youtube_title"] = build_youtube_title(caption, storyboard)
            results.append(entry)
            results_by_service[svc] = entry
        return {
            "status": "dry_run",
            "organizationId": cfg["organizationId"],
            "channel_count": len(channels),
            "success_count": 0,
            "failed_count": 0,
            "channels": results,
            "results_by_service": results_by_service,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    # Reuse existing ready asset_id if provided, otherwise upload video ONCE via tus
    asset_id = ""
    if existing_asset_id and check_asset_ready(existing_asset_id, cfg["organizationId"], token):
        asset_id = existing_asset_id
        print(f"[BUFFER] Reusing ready asset_id={asset_id} (skip tus re-upload).")
    else:
        if video_path is None or not video_path.exists():
            raise RuntimeError("video_path tidak ditemukan untuk upload Buffer.")
        asset_id, upload_status = upload_video_tus(video_path, cfg["organizationId"], token)
        if upload_status.lower() != "ready":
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

    channel_results: list[dict[str, Any]] = []
    results_by_service = {}
    success_count = 0
    failed_count = 0

    for ch in channels:
        svc = str(ch.get("service") or "unknown").lower()
        ch_name = str(ch.get("name") or ch.get("displayName") or ch["id"])
        entry: dict[str, Any] = {
            "service": svc,
            "channelId": ch["id"],
            "channelName": ch_name,
        }
        try:
            post_input = _build_channel_create_post_input(ch, asset_id, caption, storyboard)
            if svc == "youtube":
                entry["youtube_title"] = post_input["metadata"]["youtube"]["title"]
            data = _graphql(token, mutation, {"input": post_input})
            res = data.get("createPost") or {}
            print(f"[BUFFER] Raw response [{svc}] {ch_name}: {json.dumps(res, ensure_ascii=False)}")
            if res.get("message") and not res.get("post"):
                raise RuntimeError(str(res["message"]))
            post = res.get("post") or {}
            post_id = str(post.get("id") or "")
            if not post_id:
                raise RuntimeError(f"createPost tidak mengembalikan post.id: {res}")
            entry["status"] = "published"
            entry["post_id"] = post_id
            success_count += 1
            print(f"[BUFFER] PUBLISHED [{svc}] {ch_name} -> post_id={post_id}")
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "failed"
            entry["error"] = str(exc)[:400]
            failed_count += 1
            print(f"[BUFFER] FAILED [{svc}] {ch_name} -> {exc}")

        channel_results.append(entry)
        key = svc if svc not in results_by_service else f"{svc}:{ch_name}"
        results_by_service[key] = entry

    if success_count == len(channels):
        overall = "published"
    elif success_count > 0:
        overall = "partial"
    else:
        overall = "failed"

    return {
        "status": overall,
        "asset_id": asset_id,
        "organizationId": cfg["organizationId"],
        "channel_count": len(channels),
        "success_count": success_count,
        "failed_count": failed_count,
        "channels": channel_results,
        "results_by_service": results_by_service,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


# Backwards-compatible alias
publish_video_to_buffer = publish_video_to_all_channels
