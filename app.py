import os
import sys
import json
import shutil
import subprocess
import asyncio
import re
import queue
import threading
import socket
from pathlib import Path
from datetime import datetime
from urllib.parse import quote

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from contextlib import asynccontextmanager

import time

# ── Directory setup ──────────────────────────────────────
if getattr(sys, 'frozen', False):
    _EXE_DIR = Path(sys.executable).parent.resolve()
    _BUNDLE_DIR = Path(sys._MEIPASS)
    BASE_DIR = Path.home() / "Documents" / "WhisperApp"
    FFMPEG_DIR = _BUNDLE_DIR / "ffmpeg"
else:
    _EXE_DIR = None
    _BUNDLE_DIR = Path(__file__).parent.resolve()
    BASE_DIR = Path(__file__).parent.resolve()
    FFMPEG_DIR = BASE_DIR / "ffmpeg"

TEMP_DIR = BASE_DIR / "temp"
HISTORY_DIR = BASE_DIR / "history"
MODELS_DIR = BASE_DIR / "models"
SETTINGS_FILE = BASE_DIR / "settings.json"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".opus"}
ALLOWED_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
BROWSER_VIDEO = {".mp4", ".webm", ".ogg"}
BROWSER_AUDIO = {".mp3", ".wav", ".ogg", ".m4a", ".aac", ".flac", ".opus"}

# Add local FFmpeg to PATH
if FFMPEG_DIR.exists():
    os.environ["PATH"] = str(FFMPEG_DIR) + os.pathsep + os.environ.get("PATH", "")

# Global model cache
_current_model = None
_current_model_name = None
_model_lock = threading.Lock()
_transcription_lock = asyncio.Lock()
_stop_event = threading.Event()
_last_heartbeat = time.time()
_HEARTBEAT_TIMEOUT = 120  # seconds without heartbeat before shutdown

MODEL_INFO = {
    "tiny":   {"size": "~75 МБ",  "speed": "⚡⚡⚡", "quality": "★☆☆☆", "bytes": 75_000_000},
    "base":   {"size": "~145 МБ", "speed": "⚡⚡",   "quality": "★★☆☆", "bytes": 145_000_000},
    "small":  {"size": "~466 МБ", "speed": "⚡",     "quality": "★★★☆", "bytes": 466_000_000},
    "medium": {"size": "~1.5 ГБ", "speed": "🐢",     "quality": "★★★★", "bytes": 1_500_000_000},
}


def get_settings():
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"default_model": "base"}


def save_settings(settings):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


def sanitize_dirname(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name)
    name = name.strip('. ')
    return name[:200] or 'untitled'


def get_ffmpeg_path():
    local = FFMPEG_DIR / "ffmpeg.exe"
    if local.exists():
        return str(local)
    found = shutil.which("ffmpeg")
    return found if found else "ffmpeg"


def get_ffprobe_path():
    local = FFMPEG_DIR / "ffprobe.exe"
    if local.exists():
        return str(local)
    found = shutil.which("ffprobe")
    return found if found else "ffprobe"


def get_media_duration(filepath):
    try:
        result = subprocess.run(
            [get_ffprobe_path(), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(filepath)],
            capture_output=True, text=True, timeout=30
        )
        return float(result.stdout.strip())
    except Exception:
        return None


def generate_preview(filepath, output_path):
    filepath = Path(filepath)
    ext = filepath.suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        duration = get_media_duration(filepath)
        seek_time = (duration / 2) if duration else 5
        try:
            subprocess.run([
                get_ffmpeg_path(), "-ss", str(seek_time), "-i", str(filepath),
                "-vframes", "1", "-q:v", "2", "-y", str(output_path)
            ], capture_output=True, timeout=60)
            if Path(output_path).exists() and Path(output_path).stat().st_size > 0:
                return
        except Exception:
            pass
    # Audio or fallback: create a solid color placeholder
    try:
        subprocess.run([
            get_ffmpeg_path(), "-f", "lavfi", "-i",
            "color=c=0x3a3936:s=320x180:d=0.1",
            "-frames:v", "1", "-y", str(output_path)
        ], capture_output=True, timeout=10)
    except Exception:
        Path(output_path).touch()


def is_model_downloaded(model_name):
    model_dir = MODELS_DIR / f"models--Systran--faster-whisper-{model_name}"
    snapshots = model_dir / "snapshots"
    if snapshots.exists():
        for snap in snapshots.iterdir():
            if snap.is_dir() and (snap / "model.bin").exists():
                return True
    direct_dir = MODELS_DIR / f"faster-whisper-{model_name}"
    if direct_dir.exists() and (direct_dir / "model.bin").exists():
        return True
    return False


def get_model(model_name):
    global _current_model, _current_model_name
    with _model_lock:
        if _current_model_name != model_name:
            from faster_whisper import WhisperModel
            _current_model = WhisperModel(
                model_name, device="cpu", compute_type="int8",
                download_root=str(MODELS_DIR)
            )
            _current_model_name = model_name
        return _current_model


def dir_size(path):
    total = 0
    p = Path(path)
    if p.exists():
        for f in p.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    return total


def _migrate_old_structure():
    """Migrate from old data/ directory structure to flat structure."""
    old_data_dir = BASE_DIR / "data"
    if not old_data_dir.exists():
        return
    old_history = old_data_dir / "history"
    if old_history.exists() and not HISTORY_DIR.exists():
        shutil.move(str(old_history), str(HISTORY_DIR))
    old_settings = old_data_dir / "settings.json"
    if old_settings.exists() and not SETTINGS_FILE.exists():
        shutil.move(str(old_settings), str(SETTINGS_FILE))
    try:
        old_data_dir.rmdir()
    except OSError:
        pass


def _create_desktop_shortcut():
    """Create a desktop shortcut on first run (PyInstaller only)."""
    if not getattr(sys, 'frozen', False) or not _EXE_DIR:
        return
    shortcut_path = Path.home() / "Desktop" / "WhisperApp.lnk"
    if shortcut_path.exists():
        return
    ico_path = _EXE_DIR / "icon.ico"
    icon_line = f'oLink.IconLocation = "{ico_path}"\n' if ico_path.exists() else ''
    try:
        vbs = (
            'Set oWS = WScript.CreateObject("WScript.Shell")\n'
            f'Set oLink = oWS.CreateShortcut("{shortcut_path}")\n'
            f'oLink.TargetPath = "{sys.executable}"\n'
            f'oLink.WorkingDirectory = "{_EXE_DIR}"\n'
            'oLink.Description = "WhisperApp"\n'
            f'{icon_line}'
            'oLink.Save\n'
        )
        vbs_path = TEMP_DIR / "_shortcut.vbs"
        vbs_path.write_text(vbs, encoding="utf-8")
        subprocess.run(["cscript", "//nologo", str(vbs_path)], capture_output=True, timeout=10)
        vbs_path.unlink(missing_ok=True)
    except Exception:
        pass


# ── First-run setup state ────────────────────────────────
_setup_done = threading.Event()
_setup_progress = {"status": "pending", "current": 0, "total": 0, "file": ""}


def _needs_first_run_setup():
    """Check if models need to be copied from exe directory."""
    if not getattr(sys, 'frozen', False) or not _EXE_DIR:
        return False
    src_models = _EXE_DIR / "models"
    if not src_models.exists():
        return False
    for item in src_models.iterdir():
        if item.is_dir() and not (MODELS_DIR / item.name).exists():
            return True
    return False


def _copy_models_with_progress():
    """Copy models from exe dir to user Documents, updating progress."""
    src_models = _EXE_DIR / "models"
    if not src_models.exists():
        _setup_progress["status"] = "done"
        _setup_done.set()
        return

    # Calculate total size
    total_bytes = 0
    files_to_copy = []
    for item in src_models.rglob("*"):
        if item.is_file():
            rel = item.relative_to(src_models)
            dst = MODELS_DIR / rel
            if not dst.exists():
                total_bytes += item.stat().st_size
                files_to_copy.append((item, dst))

    if not files_to_copy:
        _setup_progress["status"] = "done"
        _setup_done.set()
        return

    _setup_progress["status"] = "copying"
    _setup_progress["total"] = total_bytes
    _setup_progress["current"] = 0
    copied = 0

    for src_file, dst_file in files_to_copy:
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        _setup_progress["file"] = src_file.name
        sz = src_file.stat().st_size
        # Copy in chunks for progress reporting
        with open(src_file, "rb") as sf, open(dst_file, "wb") as df:
            while True:
                chunk = sf.read(1024 * 1024)
                if not chunk:
                    break
                df.write(chunk)
                copied += len(chunk)
                _setup_progress["current"] = copied

    _setup_progress["status"] = "done"
    _setup_done.set()


@asynccontextmanager
async def lifespan(app):
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(exist_ok=True)
    HISTORY_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    if getattr(sys, 'frozen', False):
        if _needs_first_run_setup():
            # Start copying in background thread — UI will poll /api/setup-status
            threading.Thread(target=_copy_models_with_progress, daemon=True).start()
        else:
            _setup_progress["status"] = "done"
            _setup_done.set()
        _create_desktop_shortcut()
    else:
        _setup_progress["status"] = "done"
        _setup_done.set()
        FFMPEG_DIR.mkdir(exist_ok=True)

    _migrate_old_structure()

    # Heartbeat watchdog thread
    def watchdog():
        while True:
            time.sleep(5)
            if time.time() - _last_heartbeat > _HEARTBEAT_TIMEOUT:
                print("No heartbeat from browser. Shutting down...")
                os._exit(0)
    t = threading.Thread(target=watchdog, daemon=True)
    t.start()

    yield


app = FastAPI(lifespan=lifespan)


@app.post("/api/heartbeat")
async def heartbeat():
    global _last_heartbeat
    _last_heartbeat = time.time()
    return {"ok": True}


@app.post("/api/shutdown")
async def shutdown_server():
    def _shutdown():
        time.sleep(0.5)
        os._exit(0)
    threading.Thread(target=_shutdown, daemon=True).start()
    return {"ok": True}


@app.get("/api/setup-status")
async def setup_status():
    return {
        "status": _setup_progress["status"],
        "current": _setup_progress["current"],
        "total": _setup_progress["total"],
        "file": _setup_progress["file"],
    }
    return {"ok": True}


# ── Frontend ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = _BUNDLE_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ── Upload ───────────────────────────────────────────────

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Неподдерживаемый формат: {ext}")

    safe_stem = sanitize_dirname(Path(file.filename).stem)
    temp_path = TEMP_DIR / (safe_stem + ext)
    counter = 1
    while temp_path.exists():
        temp_path = TEMP_DIR / f"{safe_stem}_{counter}{ext}"
        counter += 1

    with open(temp_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    preview_path = TEMP_DIR / f"{temp_path.stem}_preview.jpg"
    generate_preview(temp_path, preview_path)

    has_preview = preview_path.exists() and preview_path.stat().st_size > 0
    return {
        "filename": temp_path.name,
        "original_name": file.filename,
        "preview_url": f"/api/temp/{quote(preview_path.name)}" if has_preview else None,
        "is_video": ext in VIDEO_EXTENSIONS,
        "suggested_name": Path(file.filename).stem,
    }


# ── Temp files ───────────────────────────────────────────

@app.get("/api/temp/{filename:path}")
async def serve_temp_file(filename: str):
    filepath = (TEMP_DIR / filename).resolve()
    if not filepath.is_relative_to(TEMP_DIR.resolve()) or not filepath.exists():
        raise HTTPException(404)
    return FileResponse(filepath)


# ── Transcription (SSE) ─────────────────────────────────

@app.get("/api/transcribe")
async def transcribe(
    file: str = Query(...),
    name: str = Query(...),
    lang: str = Query("ru"),
    model: str = Query("base"),
):
    temp_path = (TEMP_DIR / file).resolve()
    if not temp_path.is_relative_to(TEMP_DIR.resolve()) or not temp_path.exists():
        raise HTTPException(404, "Файл не найден")

    dir_name = sanitize_dirname(name)
    history_path = HISTORY_DIR / dir_name
    counter = 1
    base_name = dir_name
    while history_path.exists():
        dir_name = f"{base_name}_{counter}"
        history_path = HISTORY_DIR / dir_name
        counter += 1
    history_path.mkdir(parents=True)

    # Copy preview
    preview_src = TEMP_DIR / f"{temp_path.stem}_preview.jpg"
    if preview_src.exists():
        shutil.copy2(preview_src, history_path / "preview.jpg")

    ext = temp_path.suffix.lower()
    meta = {
        "name": name,
        "dir_name": dir_name,
        "date": datetime.now().isoformat(),
        "language": lang,
        "model": model,
        "original_filename": temp_path.name,
        "is_video": ext in VIDEO_EXTENSIONS,
        "in_progress": True,
    }
    with open(history_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    async def generate():
        q_out = queue.Queue()
        full_text_parts = []

        def worker():
            try:
                m = get_model(model)
                segments, info = m.transcribe(
                    str(temp_path),
                    language=lang if lang != "auto" else None,
                    beam_size=5
                )
                for seg in segments:
                    if _stop_event.is_set():
                        q_out.put({"stopped": True})
                        q_out.put(None)
                        return
                    q_out.put({"text": seg.text, "start": round(seg.start, 2), "end": round(seg.end, 2)})
                q_out.put(None)
            except Exception as e:
                q_out.put({"error": str(e)})
                q_out.put(None)

        async with _transcription_lock:
            _stop_event.clear()
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while True:
                try:
                    item = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: q_out.get(timeout=1.0)
                    )
                    if item is None:
                        break
                    if "error" in item:
                        yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                        break
                    if item.get("stopped"):
                        break
                    full_text_parts.append(item["text"])
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    yield f"data: {json.dumps({'heartbeat': True})}\n\n"

            was_stopped = _stop_event.is_set()
            text_content = "".join(full_text_parts)
            with open(history_path / "text.txt", "w", encoding="utf-8") as f:
                f.write(text_content)

            # Clear in_progress flag
            meta["in_progress"] = False
            if was_stopped:
                meta["stopped"] = True
            with open(history_path / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            done_data = {"done": True, "dir_name": dir_name}
            if was_stopped:
                done_data["stopped"] = True
            yield f"data: {json.dumps(done_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── History ──────────────────────────────────────────────

@app.get("/api/history")
async def list_history():
    items = []
    if not HISTORY_DIR.exists():
        return items
    for item_dir in sorted(HISTORY_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not item_dir.is_dir():
            continue
        meta_path = item_dir / "meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        text_path = item_dir / "text.txt"
        preview_text = ""
        if text_path.exists():
            preview_text = text_path.read_text(encoding="utf-8")[:100]
        meta["dir_name"] = item_dir.name
        meta["preview_text"] = preview_text
        meta["has_preview"] = (item_dir / "preview.jpg").exists()
        meta["has_media"] = (TEMP_DIR / meta.get("original_filename", "")).exists()
        meta.setdefault("in_progress", not text_path.exists())
        items.append(meta)
    return items


@app.get("/api/history/{dir_name}/text")
async def get_history_text(dir_name: str):
    safe = sanitize_dirname(dir_name)
    history_dir = (HISTORY_DIR / safe).resolve()
    if not history_dir.is_relative_to(HISTORY_DIR.resolve()) or not history_dir.exists():
        raise HTTPException(404)
    text_path = history_dir / "text.txt"
    if not text_path.exists():
        return {"text": "", "in_progress": True}
    return {"text": text_path.read_text(encoding="utf-8"), "in_progress": False}


@app.get("/api/history/{dir_name}/preview")
async def get_history_preview(dir_name: str):
    safe = sanitize_dirname(dir_name)
    preview = (HISTORY_DIR / safe / "preview.jpg").resolve()
    if not preview.is_relative_to(HISTORY_DIR.resolve()) or not preview.exists():
        raise HTTPException(404)
    return FileResponse(preview, media_type="image/jpeg")


@app.get("/api/history/{dir_name}/meta")
async def get_history_meta(dir_name: str):
    safe = sanitize_dirname(dir_name)
    meta_path = (HISTORY_DIR / safe / "meta.json").resolve()
    if not meta_path.is_relative_to(HISTORY_DIR.resolve()) or not meta_path.exists():
        raise HTTPException(404)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["has_media"] = (TEMP_DIR / meta.get("original_filename", "")).exists()
    ext = Path(meta.get("original_filename", "")).suffix.lower()
    meta["browser_playable"] = ext in (BROWSER_VIDEO | BROWSER_AUDIO)
    meta["is_video"] = ext in VIDEO_EXTENSIONS
    text_path = HISTORY_DIR / safe / "text.txt"
    meta.setdefault("in_progress", not text_path.exists())
    return meta


@app.get("/api/history/{dir_name}/media")
async def get_history_media(dir_name: str):
    safe = sanitize_dirname(dir_name)
    meta_path = (HISTORY_DIR / safe / "meta.json").resolve()
    if not meta_path.is_relative_to(HISTORY_DIR.resolve()) or not meta_path.exists():
        raise HTTPException(404)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    media_path = (TEMP_DIR / meta["original_filename"]).resolve()
    if not media_path.is_relative_to(TEMP_DIR.resolve()) or not media_path.exists():
        raise HTTPException(404, "Исходный файл удалён")
    return FileResponse(media_path)


@app.delete("/api/history/{dir_name}")
async def delete_history(dir_name: str):
    safe = sanitize_dirname(dir_name)
    history_path = (HISTORY_DIR / safe).resolve()
    if not history_path.is_relative_to(HISTORY_DIR.resolve()) or not history_path.exists():
        raise HTTPException(404)
    shutil.rmtree(history_path)
    return {"ok": True}


@app.get("/api/download-text/{dir_name}")
async def download_text(dir_name: str):
    safe = sanitize_dirname(dir_name)
    text_path = (HISTORY_DIR / safe / "text.txt").resolve()
    if not text_path.is_relative_to(HISTORY_DIR.resolve()) or not text_path.exists():
        raise HTTPException(404)
    return FileResponse(
        text_path,
        media_type="text/plain; charset=utf-8",
        filename=f"{safe}.txt"
    )


# ── Models ───────────────────────────────────────────────

@app.get("/api/models")
async def list_models():
    settings = get_settings()
    result = []
    for name, info in MODEL_INFO.items():
        result.append({
            "name": name,
            "size": info["size"],
            "speed": info["speed"],
            "quality": info["quality"],
            "downloaded": is_model_downloaded(name),
            "is_default": settings.get("default_model") == name,
        })
    return result


@app.get("/api/models/download/{model_name}")
async def download_model_endpoint(model_name: str):
    if model_name not in MODEL_INFO:
        raise HTTPException(400, "Неизвестная модель")

    expected_bytes = MODEL_INFO[model_name]["bytes"]
    cache_dir = MODELS_DIR / f"models--Systran--faster-whisper-{model_name}"

    async def generate():
        error_msg = None
        done_event = threading.Event()

        def dl_worker():
            nonlocal error_msg
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(
                    f"Systran/faster-whisper-{model_name}",
                    cache_dir=str(MODELS_DIR),
                    allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
                )
            except Exception as e:
                error_msg = str(e)
            finally:
                done_event.set()

        thread = threading.Thread(target=dl_worker, daemon=True)
        thread.start()

        while not done_event.is_set():
            current = dir_size(cache_dir)
            pct = min(95, int(current / expected_bytes * 100)) if expected_bytes else 0
            yield f"data: {json.dumps({'progress': pct})}\n\n"
            await asyncio.sleep(2)

        if error_msg:
            yield f"data: {json.dumps({'error': error_msg})}\n\n"
        else:
            yield f"data: {json.dumps({'progress': 100, 'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.delete("/api/models/{model_name}")
async def delete_model(model_name: str):
    global _current_model, _current_model_name
    if _current_model_name == model_name:
        with _model_lock:
            _current_model = None
            _current_model_name = None

    deleted = False
    model_dir = MODELS_DIR / f"models--Systran--faster-whisper-{model_name}"
    if model_dir.exists():
        shutil.rmtree(model_dir)
        deleted = True
    direct_dir = MODELS_DIR / f"faster-whisper-{model_name}"
    if direct_dir.exists():
        shutil.rmtree(direct_dir)
        deleted = True
    if not deleted:
        raise HTTPException(404, "Модель не найдена")
    return {"ok": True}


@app.post("/api/models/default")
async def set_default_model(request: Request):
    data = await request.json()
    model_name = data.get("model")
    if not model_name or model_name not in MODEL_INFO:
        raise HTTPException(400, "Неизвестная модель")
    settings = get_settings()
    settings["default_model"] = model_name
    save_settings(settings)
    return {"ok": True}


# ── Stop transcription ───────────────────────────────────

@app.post("/api/transcribe/stop")
async def stop_transcription():
    _stop_event.set()
    return {"ok": True}


# ── Delete media from history entry ──────────────────────

@app.delete("/api/history/{dir_name}/media")
async def delete_history_media(dir_name: str):
    safe = sanitize_dirname(dir_name)
    meta_path = (HISTORY_DIR / safe / "meta.json").resolve()
    if not meta_path.is_relative_to(HISTORY_DIR.resolve()) or not meta_path.exists():
        raise HTTPException(404)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    media_path = (TEMP_DIR / meta["original_filename"]).resolve()
    if not media_path.is_relative_to(TEMP_DIR.resolve()) or not media_path.exists():
        raise HTTPException(404, "Исходный файл уже удалён")
    media_path.unlink()
    # Also delete preview from temp
    preview = TEMP_DIR / f"{Path(meta['original_filename']).stem}_preview.jpg"
    if preview.exists():
        preview.unlink(missing_ok=True)
    return {"ok": True}


# ── Settings & Cleanup ───────────────────────────────────

@app.get("/api/settings")
async def get_settings_endpoint():
    return get_settings()


@app.post("/api/clear-temp")
async def clear_temp():
    if TEMP_DIR.exists():
        for f in TEMP_DIR.iterdir():
            try:
                if f.is_file():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f)
            except OSError:
                pass
    return {"ok": True}


@app.delete("/api/temp/{filename}")
async def delete_temp_file(filename: str):
    filepath = (TEMP_DIR / filename).resolve()
    if not filepath.is_relative_to(TEMP_DIR.resolve()) or not filepath.exists():
        raise HTTPException(404)
    filepath.unlink()
    # Also delete the preview if it exists
    preview = TEMP_DIR / f"{Path(filename).stem}_preview.jpg"
    if preview.exists():
        preview.unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/open-in-player/{dir_name}")
async def open_in_player(dir_name: str):
    safe = sanitize_dirname(dir_name)
    meta_path = (HISTORY_DIR / safe / "meta.json").resolve()
    if not meta_path.is_relative_to(HISTORY_DIR.resolve()) or not meta_path.exists():
        raise HTTPException(404)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    media_path = (TEMP_DIR / meta["original_filename"]).resolve()
    if not media_path.is_relative_to(TEMP_DIR.resolve()) or not media_path.exists():
        raise HTTPException(404, "Исходный файл удалён")
    os.startfile(str(media_path))
    return {"ok": True}


# ── Main ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    import webbrowser

    # PyInstaller console=False sets stdout/stderr to None — fix for uvicorn logging
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")

    port = 8000

    def is_port_in_use(p):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(("127.0.0.1", p)) == 0

    def _open_app_window(url):
        """Open in app-mode window (Edge > Chrome > fallback browser)."""
        browsers = [
            ("msedge", ["--app=" + url, "--new-window"]),
            ("chrome", ["--app=" + url, "--new-window"]),
        ]
        for name, args in browsers:
            exe = shutil.which(name)
            if exe:
                try:
                    subprocess.Popen([exe] + args)
                    return
                except Exception:
                    pass
        webbrowser.open(url)

    if is_port_in_use(port):
        _open_app_window(f"http://localhost:{port}")
        sys.exit(0)

    def open_browser():
        import time
        time.sleep(1.5)
        _open_app_window(f"http://localhost:{port}")

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port)
