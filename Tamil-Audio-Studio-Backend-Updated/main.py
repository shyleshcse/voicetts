import os, re, json, shutil, tempfile, uuid, time, asyncio
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
import sync_voiceover_reference as engine
from datetime import datetime

app = FastAPI(title="Tamil Audio Studio API", version="1.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
SESSIONS = {}
REQUESTS = {}
CANCELLED_TOKENS = set()
SR = engine.SR
AUDIO_MAX = int(os.getenv("MAX_AUDIO_MB", "100")) * 1024 * 1024
TEXT_MAX = int(os.getenv("MAX_TEXT_MB", "5")) * 1024 * 1024
SRT_MAX = int(os.getenv("MAX_SRT_MB", "5")) * 1024 * 1024
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "7200"))

@app.get("/")
def root():
    return {"service": "Tamil Audio Studio API", "status": "online", "health": "/api/health"}

@app.get("/api/health")
def health():
    return {"ok": True, "service": "Tamil Audio Studio API", "ffmpeg": bool(shutil.which("ffmpeg"))}

def clean_session(sid):
    s = SESSIONS.pop(sid, None)
    if s: shutil.rmtree(s["dir"], ignore_errors=True)

def cleanup_expired():
    cutoff = time.time() - SESSION_TTL
    for sid, session in list(SESSIONS.items()):
        if session.get("created", 0) < cutoff: clean_session(sid)

async def periodic_cleanup():
    while True:
        await asyncio.sleep(600)
        cleanup_expired()
        for token, folder in list(REQUESTS.items()):
            try:
                if time.time() - folder.stat().st_mtime > SESSION_TTL:
                    shutil.rmtree(folder, ignore_errors=True)
                    REQUESTS.pop(token, None)
            except FileNotFoundError:
                REQUESTS.pop(token, None)

@app.on_event("startup")
async def start_cleanup_task():
    asyncio.create_task(periodic_cleanup())

async def save_upload(upload: UploadFile, path: Path, max_bytes: int):
    total = 0
    with path.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk: break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(413, f"{upload.filename or 'File'} exceeds the {max_bytes // 1024 // 1024} MB limit.")
            out.write(chunk)
    if total == 0: raise HTTPException(400, f"{upload.filename or 'Uploaded file'} is empty.")

def parse_srt_text(raw):
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    def ts(value):
        h, m, s = value.strip().replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            if "-->" in line:
                a, b = line.split("-->", 1)
                start, end = ts(a), ts(b)
                if end <= start: raise ValueError("SRT contains a cue with an invalid time range.")
                cues.append((start, end, " ".join(lines[i + 1:]).strip()))
                break
    if not cues: raise ValueError("Could not read any subtitle cues from the SRT file.")
    cues.sort(key=lambda x: x[0])
    for i in range(1, len(cues)):
        if cues[i][0] < cues[i - 1][0]: raise ValueError("SRT cues must be in chronological order.")
    return cues

def analyze_session(sid, speed_pct, slow_pct):
    s = SESSIONS[sid]; cues, chunks, tmp = s["cues"], s["chunks"], str(s["dir"])
    y, wav = engine.load_audio(str(s["audio"]), tmp); total = len(y) / SR
    sil = engine.detect_silences(wav)
    segs, _ = engine.segment_chunks(chunks, sil, total)
    starts = [c[0] for c in cues]
    ends = [cues[i + 1][0] if i < len(cues) - 1 else cues[i][1] for i in range(len(cues))]
    slots = [max(0.05, ends[i] - starts[i]) for i in range(len(cues))]
    eng_len = [len(re.sub(r"[^A-Za-z0-9]", "", c[2])) or 1 for c in cues]
    groups = engine.group_chunks(segs, slots, eng_len)
    prev_end, report, issues = -0.05, [], []
    for i, group in enumerate(groups):
        a, b = segs[group[0]][0], segs[group[-1]][1]
        x = engine.extract_line(y, a, b, sil); speech_duration = len(x) / SR
        original_speech_duration = speech_duration
        ss, se, slot = starts[i], ends[i], slots[i]
        place = max(ss - min(0.30, ss), prev_end + 0.05) if speech_duration > slot else max(ss, prev_end + 0.05)
        fit = max(0.25, se - place); tempo, direction, required, limit = 1.0, "", 0.0, 0
        if place + speech_duration > se + 0.001:
            tempo = speech_duration / fit; required = max(0, (tempo - 1) * 100); direction, limit = "faster", speed_pct
        elif se - (place + speech_duration) > 0.5:
            target = max(0.25, se - place - 0.08); tempo = speech_duration / target
            required = max(0, (1 / max(tempo, 0.0001) - 1) * 100); direction, limit = "slower", slow_pct
        flagged = bool(direction and required > limit + 0.05); adjusted = False
        if direction and not flagged:
            x = engine.stretch(x, tempo, tmp, engine.have_rubberband()); adjusted = True
            speech_duration = len(x) / SR
        original = " ".join(chunks[group[0]:group[-1] + 1])
        item = {"cue_number": i + 1, "start": ss, "end": se, "slot_seconds": slot,
                "speech_seconds": original_speech_duration, "original_text": original, "direction": direction,
                "required_pct": required, "required_adjustment": f"{required:.1f}% {direction}" if direction else "None",
                "limit_pct": limit, "flagged": flagged, "tempo": tempo, "place": place,
                "adjusted": adjusted, "group": group}
        report.append(item)
        if flagged:
            if direction == "faster": guidance = f"Approximate text change: shorten this line by about {min(95, required / (1 + required / 100)):.0f}% of its current spoken length. This is an estimate."
            else: guidance = f"Approximate text change: add about {required:.0f}% more spoken text to fill the available time. This is an estimate."
            issues.append({"cue_number": i + 1, "original_text": original, "slot_seconds": slot,
                           "speech_seconds": original_speech_duration, "direction": direction,
                           "required_adjustment": item["required_adjustment"], "limit_pct": limit,
                           "text_guidance": guidance, "tempo": tempo, "place": place, "group": group})
        prev_end = place + (speech_duration if not flagged else min(original_speech_duration, slot))
    s["analysis"] = {"report": report, "issues": issues, "segments": segs, "groups": groups,
                     "total_audio": total, "last_end": ends[-1]}
    return {"session_id": sid, "total_cues": len(cues), "issues": issues,
            "audio_seconds": round(total, 2), "subtitle_seconds": round(ends[-1], 2),
            "note": "Alignment is estimated from detected pauses and Tamil text chunk lengths. It does not perform speech recognition."}

@app.post("/api/sync/analyze")
async def sync_analyze(srt: UploadFile = File(...), text: UploadFile = File(...), audio: UploadFile = File(...),
                       speed_up_pct: float = Form(20), slow_down_pct: float = Form(20),
                       project_token: str = Form("")):
    cleanup_expired()
    if project_token and project_token in CANCELLED_TOKENS:
        CANCELLED_TOKENS.discard(project_token)
        raise HTTPException(409, "This upload was cancelled.")
    if not (0 <= speed_up_pct <= 100 and 0 <= slow_down_pct <= 100):
        raise HTTPException(400, "Adjustment limits must be between 0 and 100%.")
    sid = uuid.uuid4().hex; folder = Path(tempfile.mkdtemp(prefix="tamil_audio_"))
    if project_token: REQUESTS[project_token] = folder
    try:
        if project_token and project_token in CANCELLED_TOKENS:
            raise HTTPException(409, "This upload was cancelled.")
        srt_path, text_path, audio_path = folder / "captions.srt", folder / "voice.txt", folder / "voice_audio"
        await save_upload(srt, srt_path, SRT_MAX); await save_upload(text, text_path, TEXT_MAX); await save_upload(audio, audio_path, AUDIO_MAX)
        try:
            cues = parse_srt_text(srt_path.read_text(encoding="utf-8-sig"))
            chunks = engine.split_chunks(text_path.read_text(encoding="utf-8-sig"))
            if len(chunks) < len(cues):
                raise ValueError(f"The text has {len(chunks)} comma/newline parts but the SRT has {len(cues)} cues. Each cue needs at least one text part.")
        except Exception as exc: raise HTTPException(400, str(exc))
        SESSIONS[sid] = {"dir": folder, "srt": srt_path, "text": text_path, "audio": audio_path,
                         "cues": cues, "chunks": chunks, "created": time.time()}
        try:
            result = analyze_session(sid, speed_up_pct, slow_down_pct)
            if project_token: REQUESTS.pop(project_token, None)
            return result
        except Exception as exc:
            clean_session(sid); raise HTTPException(422, str(exc))
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True); SESSIONS.pop(sid, None); raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True); SESSIONS.pop(sid, None); raise HTTPException(400, str(exc))
    finally:
        if project_token: REQUESTS.pop(project_token, None)

@app.post("/api/sync/replace-cue")
async def replace_cue(session_id: str = Form(...), cue_number: int = Form(...), audio: UploadFile = File(...)):
    cleanup_expired()
    session = SESSIONS.get(session_id)
    if not session or "analysis" not in session:
        raise HTTPException(404, "This project expired or was cancelled. Please upload again.")
    if cue_number < 1 or cue_number > len(session["cues"]):
        raise HTTPException(400, "Cue number is outside this project's subtitle range.")
    folder = session["dir"]
    replacement_dir = folder / "cue_replacements"
    replacement_dir.mkdir(exist_ok=True)
    suffix = Path(audio.filename or "replacement.wav").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}:
        suffix = ".audio"
    target = replacement_dir / f"cue_{cue_number}{suffix}"
    await save_upload(audio, target, AUDIO_MAX)
    try:
        y, _ = engine.load_audio(str(target), str(folder))
        duration = len(y) / SR
        item = session["analysis"]["report"][cue_number - 1]
        slot = max(0.25, item["end"] - item["place"])
        tempo = duration / slot if duration > slot else duration / max(0.25, slot - 0.08)
        session.setdefault("cue_replacements", {})[cue_number] = str(target)
        return {"ok": True, "cue_number": cue_number, "duration_seconds": round(duration, 2),
                "slot_seconds": round(item["slot_seconds"], 2),
                "fit_status": "needs_speed_up" if duration > slot else ("may_need_slowdown" if slot - duration > 0.5 else "fits"),
                "note": "Replacement is saved for this cue only. Other cue source segments are retained."}
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read replacement audio: {exc}")

@app.post("/api/sync/render")
async def sync_render(session_id: str = Form(...), approved_issue_indexes: str = Form("[]")):
    cleanup_expired(); session = SESSIONS.get(session_id)
    if not session or "analysis" not in session: raise HTTPException(404, "This project expired or was cancelled. Please upload again.")
    try: approved = set(json.loads(approved_issue_indexes))
    except Exception: raise HTTPException(400, "Invalid approval selection.")
    issues = session["analysis"]["issues"]
    if any(not isinstance(i, int) or i < 0 or i >= len(issues) for i in approved): raise HTTPException(400, "Invalid issue approval selection.")
    folder = session["dir"]
    try:
        y, wav = engine.load_audio(str(session["audio"]), str(folder)); sil = engine.detect_silences(wav)
        report = session["analysis"]["report"]; issue_index = {issue["cue_number"]: i for i, issue in enumerate(issues)}
        max_end = session["analysis"]["last_end"]; track = np.zeros(int((max_end + 30) * SR), dtype=np.float32); previous_end = -0.05
        for item in report:
            cue, group = item["cue_number"], item["group"]
            a, b = session["analysis"]["segments"][group[0]][0], session["analysis"]["segments"][group[-1]][1]
            chunk = engine.extract_line(y, a, b, sil); place, tempo = item["place"], 1.0
            replacement_path = session.get("cue_replacements", {}).get(cue)
            if replacement_path:
                chunk, _ = engine.load_audio(replacement_path, str(folder))
                tempo = 1.0
                available = max(0.25, item["end"] - place)
                duration = len(chunk) / SR
                if duration > available: tempo = duration / available
                elif available - duration > 0.5: tempo = duration / max(0.25, available - 0.08)
            elif cue in issue_index:
                if issue_index[cue] in approved: tempo = issues[issue_index[cue]]["tempo"]
            elif item["adjusted"]: tempo = item["tempo"]
            if abs(tempo - 1) > 0.0001:
                if tempo > 3 or tempo < 0.33: raise HTTPException(422, f"Line {cue} requires an extreme time stretch. Replace or edit the voiceover.")
                chunk = engine.stretch(chunk, tempo, str(folder), engine.have_rubberband())
            if not session.get("cue_replacements"):
                place = max(place, previous_end + 0.05)
            # When cue-level replacements are present, retain the planned absolute
            # cue positions instead of shifting later cues because one replacement is long.
            start = max(0, int(place * SR)); end = start + len(chunk)
            if end > len(track): track = np.pad(track, (0, end - len(track)))
            track[start:end] += chunk; previous_end = max(previous_end, end / SR)
        output_end = max(max_end, previous_end + 0.2); output = track[:int(output_end * SR)]
        peak = float(np.max(np.abs(output))) if len(output) else 0
        if peak > 0.99: output = output / peak * 0.98
        output_path = folder / "tamil_synced.wav"; sf.write(output_path, output, SR, subtype="PCM_16")
        return FileResponse(output_path, media_type="audio/wav", filename="tamil_synced.wav",
                            background=BackgroundTask(clean_session, session_id))
    except HTTPException: raise
    except Exception as exc: raise HTTPException(500, str(exc))

@app.post("/api/cancel")
async def cancel(session_id: str = Form(""), project_token: str = Form("")):
    deleted = False
    if session_id:
        folder = SESSIONS.get(session_id, {}).get("dir")
        clean_session(session_id)
        # A missing session folder also means a prior download cleanup already removed it.
        deleted = (not Path(folder).exists()) if folder else True
    if project_token:
        CANCELLED_TOKENS.add(project_token)
        folder = REQUESTS.pop(project_token, None)
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
            deleted = not folder.exists()
    return {"ok": True, "deleted": deleted, "message": "Temporary project files deleted." if deleted else "No active project files remained to delete."}


def require_admin(x_admin_key: str = Header(default="")):
    expected = os.getenv("CLOUD_ADMIN_KEY", "")
    if not expected:
        raise HTTPException(503, "Cloud file manager is not configured. Set CLOUD_ADMIN_KEY in Render environment variables.")
    if not x_admin_key or x_admin_key != expected:
        raise HTTPException(401, "Invalid cloud admin key.")

@app.get("/api/admin/files")
def admin_list_files(x_admin_key: str = Header(default="")):
    require_admin(x_admin_key)
    root = Path(tempfile.gettempdir())
    rows, total = [], 0
    for folder in root.glob("tamil_audio_*"):
        if not folder.is_dir(): continue
        for file in folder.rglob("*"):
            if file.is_file():
                try:
                    size = file.stat().st_size; total += size
                    rel = file.relative_to(folder).as_posix()
                    ident = f"{folder.name}/{rel}"
                    rows.append({"id": ident, "name": ident, "size_bytes": size,
                                 "size_human": f"{size/1048576:.2f} MB" if size >= 1048576 else f"{size/1024:.1f} KB",
                                 "modified": datetime.fromtimestamp(file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")})
                except OSError: pass
    rows.sort(key=lambda x: x["modified"], reverse=True)
    return {"file_count": len(rows), "total_size_bytes": total,
            "total_size_human": f"{total/1048576:.2f} MB", "files": rows}

@app.delete("/api/admin/files/{file_id:path}")
def admin_delete_file(file_id: str, x_admin_key: str = Header(default="")):
    require_admin(x_admin_key)
    root = Path(tempfile.gettempdir()).resolve()
    target = (root / file_id).resolve()
    if not str(target).startswith(str(root / "tamil_audio_")) or not target.is_file():
        raise HTTPException(404, "Temporary file not found.")
    target.unlink(missing_ok=True)
    return {"ok": True, "deleted": not target.exists(), "message": "File deletion confirmed by server."}

@app.delete("/api/admin/files")
def admin_delete_all(x_admin_key: str = Header(default="")):
    require_admin(x_admin_key)
    root = Path(tempfile.gettempdir())
    removed = 0
    for folder in root.glob("tamil_audio_*"):
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    SESSIONS.clear(); REQUESTS.clear()
    return {"ok": True, "deleted_projects": removed, "message": f"Deleted {removed} temporary project folder(s); server confirmed the operation."}
