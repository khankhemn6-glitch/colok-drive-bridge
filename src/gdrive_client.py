"""Minimal Google Drive v3 API client authenticated via Service Account JSON."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]
FOLDER_MIME = "application/vnd.google-apps.folder"


def _parse_sa_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("{"):
        return json.loads(text)
    decoded = base64.b64decode(text).decode("utf-8")
    return json.loads(decoded)


class GDriveClient:
    def __init__(self, sa_json_raw: str) -> None:
        info = _parse_sa_json(sa_json_raw)
        creds = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
        self.service = build("drive", "v3", credentials=creds, cache_discovery=False)

    def list_subfolders(self, parent_id: str) -> list[dict[str, Any]]:
        query = f"'{parent_id}' in parents and mimeType = '{FOLDER_MIME}' and trashed = false"
        res = (
            self.service.files()
            .list(
                q=query,
                fields="files(id, name, createdTime, parents)",
                orderBy="createdTime asc",
                pageSize=100,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        return res.get("files") or []

    def find_subfolder_by_name(self, parent_id: str, name: str) -> dict[str, Any] | None:
        safe_name = name.replace("'", "\\'")
        query = (
            f"'{parent_id}' in parents and mimeType = '{FOLDER_MIME}' "
            f"and name = '{safe_name}' and trashed = false"
        )
        res = (
            self.service.files()
            .list(
                q=query,
                fields="files(id, name, createdTime, parents)",
                pageSize=5,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        files = res.get("files") or []
        return files[0] if files else None

    def list_files(self, folder_id: str) -> list[dict[str, Any]]:
        query = f"'{folder_id}' in parents and trashed = false"
        res = (
            self.service.files()
            .list(
                q=query,
                fields="files(id, name, mimeType, size)",
                pageSize=100,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        return res.get("files") or []

    def download_file(self, file_id: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        request = self.service.files().get_media(fileId=file_id, supportsAllDrives=True)
        with dest.open("wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _status, done = downloader.next_chunk()
        return dest

    def upload_json(self, folder_id: str, filename: str, data: dict[str, Any]) -> str:
        tmp = Path("work") / filename
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        media = MediaFileUpload(str(tmp), mimetype="application/json", resumable=False)
        created = (
            self.service.files()
            .create(
                body={"name": filename, "parents": [folder_id]},
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            )
            .execute()
        )
        return str(created["id"])

    def move_folder(self, folder_id: str, old_parent_id: str, new_parent_id: str) -> None:
        self.service.files().update(
            fileId=folder_id,
            addParents=new_parent_id,
            removeParents=old_parent_id,
            fields="id, parents",
            supportsAllDrives=True,
        ).execute()
