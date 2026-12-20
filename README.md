# colok-drive-bridge

Worker auto-render & auto-upload otomatis dari Google Drive (`ColokStory_Auto/outbox/`) ke TikTok `@colok_story` via Buffer API, dipicu oleh Google Apps Script lewat `workflow_dispatch`.

## Arsitektur
- **Workflow:** `.github/workflows/drive_to_buffer.yml` (branch `main`, concurrency group `colok-drive-bridge`, `cancel-in-progress: false`)
- **Mode A:** `outbox/<episode>/` berisi `video.mp4` + `caption.txt` + `READY.flag` → langsung upload ke Buffer (`shareNow`).
- **Mode B:** `outbox/<episode>/` berisi `storyboard.json` + `custom_scenes.py` + `caption.txt` + `READY.flag` → `gemini-3.8-flash-tts` (`Fola`, 1 request utuh, fallback `edge-tts`) → `faster-whisper` (`base`, `id`, `int8`) → render 720x1280@24fps + HUD + karaoke kuning `#FFE852` + ambient pad → upload Buffer (`shareNow`).
- Setelah sukses (`dry_run != "true"`), folder dipindah ke `uploaded/`, `buffer_result.json` disimpan di dalamnya, dan `state/uploaded_log.json` di-commit kembali ke `main`.

## Setup 1 Langkah Google Drive (Service Account)
1. Buat Service Account di Google Cloud Console (aktifkan Google Drive API) → download file JSON key.
2. Share folder `ColokStory_Auto` (beserta subfolder `outbox/` dan `uploaded/`) ke email `client_email` dari JSON tersebut sebagai **Editor**.
3. Pasang 3 GitHub Secrets:
   - `GDRIVE_SA_JSON` (isi penuh JSON key)
   - `GDRIVE_OUTBOX_FOLDER_ID` (ID folder `outbox/` dari URL Google Drive)
   - `GDRIVE_UPLOADED_FOLDER_ID` (ID folder `uploaded/` dari URL Google Drive)

## Contoh Trigger Google Apps Script
```javascript
function triggerBridge(folderName) {
  const token = PropertiesService.getScriptProperties().getProperty('GH_PAT');
  const url = 'https://api.github.com/repos/<USERNAME>/colok-drive-bridge/actions/workflows/drive_to_buffer.yml/dispatches';
  const payload = {
    ref: 'main',
    inputs: {
      folder_name: folderName || '',
      dry_run: 'false'
    }
  };
  UrlFetchApp.fetch(url, {
    method: 'post',
    contentType: 'application/json',
    headers: {
      Authorization: 'Bearer ' + token,
      Accept: 'application/vnd.github+json'
    },
    payload: JSON.stringify(payload)
  });
}
```
