# VocalHealth AI — Multi-Agent Mobile Application

VocalHealth AI is a lightweight, mobile-first Android application and FastAPI service that integrates the existing six Google ADK specialist agents and coordinator to analyze 30-second voice recordings in two modes (**Read & Speak** and **Speak Freely**).

> **Health Safety Notice:** VocalHealth AI is an experimental acoustic voice-analysis and wellness-support tool, not a medical diagnostic device. It cannot diagnose diseases or establish clinical health status, and low-energy audio intervals are not confirmed breathing events.

---

## Architecture Overview

### Existing AI Agents & Pipeline (Preserved & Integrated)
All six existing agents (`gemini-3.5-flash-lite`) and the existing coordinator remain intact and connected:

| Component | Module | Function |
|---|---|---|
| Pitch Analyst | `pitch_agent/agent.py` | `analyze_pitch()` — avg/min/max/range/variation pitch (Hz) |
| Voice Quality Analyst | `voice_quality_agent/agent.py` | `analyze_voice_quality()` — jitter, shimmer, HNR (dB) |
| Speech Analyst | `speech_agent/agent.py` | `analyze_speech()` — Whisper transcription, WPM, pauses |
| Breathing Analyst | `breathing_agent/agent.py` | `analyze_breathing()` — low-energy intervals (>= 0.25s) |
| Performance Coach | `performance_coach_agent/agent.py` | `create_voice_training_plan()` — safe daily speaking exercises |
| Safety Reviewer | `safety_reviewer_agent/agent.py` | `review_analysis()` — limitations, reliability & medical safety |
| Coordinator | `coordinator_agent/agent.py` & `coordinator.py` | `vocalhealth_coordinator` + `generate_report()` + `results/vocalhealth_report.json` |
| Recording Quality CNN | `models/recording_quality_model.pth` (`audio_utils.py`) | Classifies `clear`, `noisy`, `low_volume`, `background_interference` |

### Performance Optimizations
- Startup pre-initialization of `WhisperModel("tiny", device="cpu", compute_type="int8")`, `QualityCNN`, `librosa` JIT kernels, and `google-genai` client (`backend/main.py` lifespan).
- Single-decode shared 16 kHz mono float32 audio buffer (`audio_utils.load_mono_16k`), avoiding duplicate decoding/conversion.
- Direct 16 kHz mono PCM WAV capture in the mobile/web recorder (`frontend/src/audioRecorder.ts`), skipping unnecessary server-side transcoding.
- Parallel execution of Pitch, Voice Quality, Speech, Breathing, and Quality CNN analysts via `ThreadPoolExecutor`.
- Compact numeric-summary Gemini 3.5 Flash Lite synthesis (`ai_synthesizer.py`) with zero-fabrication deterministic fallback.

---

## Backend API (`backend/main.py`)

- `GET /api/health` — Returns backend status, 6-agent & coordinator initialization status, loaded model availability, and Gemini API configuration state.
- `POST /api/analyze` — Accepts multipart form-data (`audio`, `mode` = `read` | `free_speech`, `duration`, `session_metadata`), validates audio & duration, runs all 6 agents through `coordinator.py`, saves `results/vocalhealth_report.json` and `results/sessions/<session_id>.json`, and returns structured JSON.
- `GET /api/report/{session_id}` — Retrieves a completed session report by ID.

### Running the Backend

1. Ensure `.env` at the project root contains your `GOOGLE_API_KEY`.
2. Start FastAPI (bind `0.0.0.0` so Android devices on the same network can reach it):

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

## Mobile & Web Frontend (`frontend/`)

Built with **React + TypeScript + Vite** and packaged for Android with **Capacitor** (`com.vocalhealth.ai`).

### Configuring the Backend URL

Do **not** hardcode `localhost` for physical Android APK builds. Configure `frontend/.env.production` (see `frontend/.env.example`):

```env
VITE_API_BASE_URL=https://your-backend-domain.example.com
```

For local Wi-Fi testing on a physical phone, set `VITE_API_BASE_URL=http://<YOUR_PC_LAN_IP>:8000`.

### Running Web Dev Preview

```powershell
cd frontend
npm install
npm run dev
```

### Building & Publishing the Downloadable Android APK

1. Run the automated build & publish script (rebuilds frontend, syncs Capacitor, compiles APK, updates `dist_apk/VocalHealthAI.apk` and `dist_apk/apk_metadata.json`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\build_and_publish_apk.ps1 -ApiBaseUrl "https://your-backend-domain.example.com"
   ```
2. Public APK Distribution Endpoints (served by `backend/main.py`):
   - `GET /download` — Mobile-first Liquid Glass APK download page with WhatsApp share link, QR code, and Android Chrome installation guide.
   - `GET /VocalHealthAI.apk` (and `GET /api/download/apk`) — Serves `dist_apk/VocalHealthAI.apk` with MIME type `application/vnd.android.package-archive`, `Content-Disposition: attachment; filename="VocalHealthAI.apk"`, and `Cache-Control: no-store`.
   - `GET /api/download/info` — Returns current APK metadata (size, version, SHA-256).
   - `GET /api/download/qr.svg` — Returns a scannable SVG QR code for `/download`.
3. Output APK locations:
   - `dist_apk/VocalHealthAI.apk` (served publicly at `/VocalHealthAI.apk`)
   - `android/app/build/outputs/apk/debug/app-debug.apk`
   - `frontend/android/app/build/outputs/apk/debug/app-debug.apk`

---

## Running Verification Tests

```powershell
.\venv\Scripts\python.exe tests/test_api_and_pipeline.py
```
