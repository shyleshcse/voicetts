# Tamil Audio Studio — Render backend

## Deploy
1. Extract this ZIP.
2. Push the **contents** of this folder to a GitHub repository (the `render.yaml` and `Dockerfile` must be at repository root).
3. In Render, choose **New → Blueprint**, connect that repository, and deploy the Blueprint.
4. Keep the service name `tamil-audio-studio-api`. The frontend is preconfigured to call `https://tamil-audio-studio-api.onrender.com`.
5. Wait until Render reports the service as Live. Test `https://tamil-audio-studio-api.onrender.com/api/health`.

The Docker image installs FFmpeg automatically. No terminal commands are needed for normal use.

## Limits and storage
- Audio: 100 MB per file (application-configured limit).
- SRT: 5 MB; TXT: 5 MB.
- Files are stored temporarily for processing, then removed after the WAV response completes. Abandoned sessions are cleaned after a 2-hour TTL when the next request arrives.
- Session metadata is held in process memory. The service uses one Uvicorn worker; do not scale to multiple instances without shared storage/session state.
- Render plan is set to Free. Free instances may sleep, have cold starts, limited CPU/RAM, and may restart during long jobs. Very long audio processing is therefore not guaranteed on Free.

## Alignment limitation
The supplied engine estimates speech segments from silence detection and Tamil text chunk lengths. It does not perform speech recognition. Separate Tamil spoken parts using commas or new lines in the TXT, in SRT cue order. Review flagged lines before export.

## Current workflow: full-recording regeneration and cloud file manager

After deploying this backend update, open Render -> tamil-audio-studio-api -> Environment and add:
- Key: `CLOUD_ADMIN_KEY`
- Value: a long random secret that you keep private

Save and redeploy. The Netlify Cloud Files page requires this key. Do not put the key in source code or share it publicly.

New endpoints:
- `POST /api/sync/replace-cue` saves a replacement recording for one cue in the active session.
- `GET /api/admin/files` lists temporary app files and sizes (requires `X-Admin-Key`).
- `DELETE /api/admin/files/{file_id}` deletes one temporary file (requires `X-Admin-Key`).
- `DELETE /api/admin/files` deletes all temporary app project folders (requires `X-Admin-Key`).

The recommended workflow is to copy the complete timing-issue summary from the frontend, regenerate the complete Tamil text and matching full audio externally, then upload both together while retaining the original SRT. Cue-level replacement is not required. Timing boundaries are estimates from silence detection and text chunk lengths, not speech recognition.
