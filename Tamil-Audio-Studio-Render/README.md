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
- Use an always-on paid Render instance for reliable processing. Free instances may sleep and have cold starts.

## Alignment limitation
The supplied engine estimates speech segments from silence detection and Tamil text chunk lengths. It does not perform speech recognition. Separate Tamil spoken parts using commas or new lines in the TXT, in SRT cue order. Review flagged lines before export.
