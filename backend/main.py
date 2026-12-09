import asyncio
import hashlib
import html
import io
import json
import logging
import os
import re
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import qrcode
import qrcode.image.svg
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ai_synthesizer import MODEL_NAME, get_genai_client, is_api_configured
from audio_utils import (
    convert_to_wav_16k,
    evict_audio_cache,
    load_mono_16k,
    preload_quality_model,
)
from coordinator import SESSIONS_DIR, generate_report
from coordinator_agent.agent import root_agent as coordinator_agent
from pitch_agent.agent import root_agent as pitch_agent
from voice_quality_agent.agent import root_agent as voice_quality_agent
from speech_agent.agent import preload_whisper_model, root_agent as speech_agent
from breathing_agent.agent import root_agent as breathing_agent
from performance_coach_agent.agent import root_agent as performance_coach_agent
from safety_reviewer_agent.agent import root_agent as safety_reviewer_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vocalhealth.api")

ALLOWED_MODES = {"read", "free_speech", "upload"}
ALLOWED_EXTENSIONS = {
    ".wav",
    ".webm",
    ".ogg",
    ".m4a",
    ".mp3",
    ".mp4",
    ".aac",
    ".3gp",
    ".flac",
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ANALYSIS_SECONDS = 60
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

_STARTUP_STATE: dict[str, Any] = {
    "whisper_loaded": False,
    "quality_model_loaded": False,
    "gemini_client_ready": False,
}


def _warmup_dsp() -> bool:
    import librosa
    import numpy as np
    import parselmouth

    silence = np.zeros(4096, dtype=np.float32)
    librosa.yin(silence, fmin=65, fmax=400, sr=16000, frame_length=2048, hop_length=512)
    librosa.feature.rms(y=silence, frame_length=2048, hop_length=512)
    librosa.feature.melspectrogram(y=silence, sr=16000, n_fft=1024, hop_length=256, n_mels=64)
    parselmouth.Sound(silence, sampling_frequency=16000).to_harmonicity_cc()
    return True


async def _background_warmup() -> None:
    try:
        logger.info("Warming up Voxora models (Whisper, QualityCNN, DSP, Praat) in background...")
        whisper_ok, quality_ok, _ = await asyncio.gather(
            asyncio.to_thread(preload_whisper_model),
            asyncio.to_thread(preload_quality_model),
            asyncio.to_thread(_warmup_dsp),
        )
        _STARTUP_STATE["whisper_loaded"] = bool(whisper_ok)
        _STARTUP_STATE["quality_model_loaded"] = bool(quality_ok)
        _STARTUP_STATE["gemini_client_ready"] = get_genai_client() is not None
        logger.info(
            "Voxora ready (whisper=%s, quality_cnn=%s, gemini_ready=%s)",
            _STARTUP_STATE["whisper_loaded"],
            _STARTUP_STATE["quality_model_loaded"],
            _STARTUP_STATE["gemini_client_ready"],
        )
    except Exception as exc:
        logger.warning("Background warmup encountered an error: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _STARTUP_STATE["gemini_client_ready"] = get_genai_client() is not None
    warmup_task = asyncio.create_task(_background_warmup())
    yield
    if not warmup_task.done():
        warmup_task.cancel()


app = FastAPI(
    title="Voxora API",
    version="1.1.0",
    description="Voxora multi-agent voice analysis backend powered by Google ADK & Gemini.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    agents = [
        pitch_agent,
        voice_quality_agent,
        speech_agent,
        breathing_agent,
        performance_coach_agent,
        safety_reviewer_agent,
    ]
    return {
        "status": "ok",
        "service": "Voxora Backend",
        "agents": {
            "coordinator": coordinator_agent.name,
            "specialists": [agent.name for agent in agents],
            "count": len(agents),
            "initialized": all(agent is not None for agent in agents)
            and coordinator_agent is not None,
        },
        "models": {
            "gemini_model": MODEL_NAME,
            "whisper_model": "tiny-int8",
            "whisper_loaded": _STARTUP_STATE["whisper_loaded"],
            "quality_cnn_loaded": _STARTUP_STATE["quality_model_loaded"],
        },
        "api_connectivity": {
            "gemini_api_configured": is_api_configured(),
            "gemini_client_initialized": _STARTUP_STATE["gemini_client_ready"],
        },
    }


@app.post("/api/analyze")
async def analyze_voice(
    audio: UploadFile = File(...),
    mode: str = Form("free_speech"),
    duration: float | None = Form(None),
    session_metadata: str | None = Form(None),
) -> dict[str, Any]:
    normalized_mode = (mode or "").strip().lower()
    if normalized_mode not in ALLOWED_MODES:
        raise HTTPException(
            status_code=400,
            detail="Invalid recording mode. Expected 'read', 'free_speech', or 'upload'.",
        )

    parsed_metadata: dict[str, Any] = {}
    if session_metadata:
        try:
            loaded_meta = json.loads(session_metadata)
            if isinstance(loaded_meta, dict):
                parsed_metadata = loaded_meta
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="session_metadata must be valid JSON.",
            ) from exc

    if duration is not None:
        if duration <= 0 or duration > 1800:
            raise HTTPException(
                status_code=400,
                detail="Recording duration must be between 0 and 1800 seconds.",
            )
        parsed_metadata["client_reported_duration_seconds"] = round(float(duration), 2)

    orig_name = audio.filename or "recording.webm"
    ext = Path(orig_name).suffix.lower()
    content_type = (audio.content_type or "").lower()
    allowed_mime_prefixes = ("audio/", "video/webm", "video/mp4", "application/octet-stream")
    if ext not in ALLOWED_EXTENSIONS or (
        content_type and not content_type.startswith(allowed_mime_prefixes)
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid format. Please upload a valid audio file (WAV, MP3, M4A, OGG, WebM, AAC, or FLAC).",
        )

    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Invalid format. Uploaded audio file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio upload exceeds maximum allowed size (25 MB).",
        )

    session_id = str(uuid.uuid4())
    parsed_metadata["uploaded_filename"] = orig_name
    parsed_metadata["uploaded_bytes"] = len(raw_bytes)

    temp_dir = Path(tempfile.mkdtemp(prefix="vh_"))
    raw_path = temp_dir / f"upload_{session_id}{ext}"
    wav_path = temp_dir / f"normalized_{session_id}.wav"

    try:
        raw_path.write_bytes(raw_bytes)

        try:
            analysis_audio_path = await asyncio.to_thread(
                convert_to_wav_16k, str(raw_path), str(wav_path)
            )
            samples, sr = await asyncio.to_thread(load_mono_16k, analysis_audio_path)
        except Exception as exc:
            logger.warning("Audio decoding failed for session %s: %s", session_id, exc)
            raise HTTPException(
                status_code=400,
                detail="Invalid format. Uploaded file could not be decoded as a valid audio recording.",
            ) from exc

        actual_duration = len(samples) / sr if sr else 0.0
        if actual_duration < 0.25:
            raise HTTPException(
                status_code=400,
                detail="Audio recording is too short or silent to analyze.",
            )

        if actual_duration > MAX_ANALYSIS_SECONDS:
            import soundfile as sf

            trimmed_samples = samples[: int(MAX_ANALYSIS_SECONDS * sr)]
            trimmed_wav = temp_dir / f"trimmed_{session_id}.wav"
            sf.write(str(trimmed_wav), trimmed_samples, sr, subtype="PCM_16")
            evict_audio_cache(analysis_audio_path)
            analysis_audio_path = str(trimmed_wav)
            parsed_metadata["trimmed_from_longer"] = True
            parsed_metadata["original_duration_seconds"] = round(actual_duration, 2)

        report = await asyncio.to_thread(
            generate_report,
            analysis_audio_path,
            recording_mode=normalized_mode,
            session_id=session_id,
            session_metadata=parsed_metadata,
            include_ai_summary=True,
        )
        logger.info(
            "Analysis completed session=%s mode=%s duration=%.2fs elapsed=%.3fs status=%s",
            session_id,
            normalized_mode,
            actual_duration,
            report.get("processing_time_seconds", 0),
            report.get("overall_status"),
        )
        return report

    finally:
        evict_audio_cache(str(raw_path))
        evict_audio_cache(str(wav_path))
        trimmed_candidate = temp_dir / f"trimmed_{session_id}.wav"
        evict_audio_cache(str(trimmed_candidate))
        for p in (raw_path, wav_path, trimmed_candidate):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        try:
            temp_dir.rmdir()
        except OSError:
            pass


@app.get("/api/report/{session_id}")
async def get_report(session_id: str) -> dict[str, Any]:
    if not SESSION_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")

    report_path = SESSIONS_DIR / f"{session_id}.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")

    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail="Stored report could not be read."
        ) from exc


DIST_APK_PATH = PROJECT_DIR / "dist_apk" / "Voxora.apk"
LEGACY_DIST_APK_PATH = PROJECT_DIR / "dist_apk" / "VocalHealthAI.apk"
APK_METADATA_PATH = PROJECT_DIR / "dist_apk" / "apk_metadata.json"
DOWNLOAD_PAGE_PATH = Path(__file__).resolve().parent / "download_page.html"
APK_MIME_TYPE = "application/vnd.android.package-archive"
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _resolve_apk_path() -> Path | None:
    candidates = [
        DIST_APK_PATH,
        PROJECT_DIR / "android" / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk",
        PROJECT_DIR / "frontend" / "android" / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk",
        LEGACY_DIST_APK_PATH,
        PROJECT_DIR / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk",
        PROJECT_DIR / "frontend" / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk",
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _compute_sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _SHA256_CACHE.get(key)
    if cached:
        return cached
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    hex_digest = digest.hexdigest()
    _SHA256_CACHE.clear()
    _SHA256_CACHE[key] = hex_digest
    return hex_digest


def _get_apk_metadata() -> dict[str, Any]:
    apk_path = _resolve_apk_path()
    if apk_path is None:
        return {
            "available": False,
            "filename": "Voxora.apk",
            "mime_type": APK_MIME_TYPE,
            "size_bytes": 0,
            "size_mb": "Unavailable",
            "version_name": "1.1",
            "version_code": 2,
            "sha256": None,
        }

    meta: dict[str, Any] = {}
    if APK_METADATA_PATH.is_file():
        try:
            meta = json.loads(APK_METADATA_PATH.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}

    size_bytes = apk_path.stat().st_size
    sha256 = _compute_sha256(apk_path)
    return {
        "available": True,
        "filename": "Voxora.apk",
        "mime_type": APK_MIME_TYPE,
        "size_bytes": size_bytes,
        "size_mb": f"{size_bytes / (1024 * 1024):.2f} MB",
        "version_name": str(meta.get("version_name", "1.1")),
        "version_code": int(meta.get("version_code", 2)),
        "build_type": str(meta.get("build_type", "release")),
        "built_at": meta.get("built_at"),
        "sha256": sha256,
    }


def _public_origin(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    if host.endswith(".trycloudflare.com"):
        proto = "https"
    return f"{proto}://{host}".rstrip("/")


@app.get("/api/download/info")
async def apk_download_info(request: Request) -> dict[str, Any]:
    origin = _public_origin(request)
    info = _get_apk_metadata()
    info["download_url"] = f"{origin}/Voxora.apk"
    info["page_url"] = f"{origin}/download"
    return info


@app.api_route("/Voxora.apk", methods=["GET", "HEAD"])
@app.api_route("/VocalHealthAI.apk", methods=["GET", "HEAD"])
@app.api_route("/api/download/apk", methods=["GET", "HEAD"])
async def download_apk() -> FileResponse:
    apk_path = _resolve_apk_path()
    if apk_path is None:
        raise HTTPException(
            status_code=404,
            detail="Android APK has not been built yet.",
        )
    return FileResponse(
        path=str(apk_path),
        media_type=APK_MIME_TYPE,
        filename="Voxora.apk",
        headers={
            "Content-Disposition": 'attachment; filename="Voxora.apk"',
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/download/qr.svg")
async def download_qr_svg(request: Request) -> Response:
    origin = _public_origin(request)
    target_url = f"{origin}/download"
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(target_url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
    buf = io.BytesIO()
    img.save(buf)
    return Response(
        content=buf.getvalue(),
        media_type="image/svg+xml",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/download", response_class=HTMLResponse)
@app.get("/download/", response_class=HTMLResponse)
async def download_page() -> HTMLResponse:
    if not DOWNLOAD_PAGE_PATH.is_file():
        raise HTTPException(status_code=404, detail="Download page missing.")

    info = _get_apk_metadata()
    template = DOWNLOAD_PAGE_PATH.read_text(encoding="utf-8")
    available = bool(info["available"])
    sha_short = str(info.get("sha256") or "unavailable")[:16]

    rendered = (
        template.replace("__FILENAME__", html.escape(str(info["filename"])))
        .replace("__SIZE_MB__", html.escape(str(info["size_mb"])))
        .replace("__VERSION__", html.escape(str(info["version_name"])))
        .replace("__STATUS_LABEL__", "Android Ready" if available else "APK Missing")
        .replace("__BTN_CLASS__", "" if available else "disabled")
        .replace("__SHA256_SHORT__", html.escape(sha_short))
    )
    return HTMLResponse(
        content=rendered,
        headers={"Cache-Control": "no-store"},
    )


FRONTEND_DIST = PROJECT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/favicon.ico")
    async def favicon_empty():
        return Response(status_code=204)

    @app.get("/")
    async def serve_frontend_index():
        return FileResponse(str(FRONTEND_DIST / "index.html"))
