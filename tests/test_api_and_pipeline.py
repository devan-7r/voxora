import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from backend.main import app


def make_30s_speech_wav_bytes() -> bytes:
    """Create a 30-second 16 kHz mono WAV based on the existing test_voice.wav recording."""
    src_path = PROJECT_DIR / "audio" / "test_voice.wav"
    audio, sr = sf.read(str(src_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    target_len = 16000 * 30
    repeats = int(np.ceil(target_len / len(audio)))
    full_30s = np.tile(audio, repeats)[:target_len]

    buf = io.BytesIO()
    sf.write(buf, full_30s, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_silent_wav_bytes(seconds: float = 2.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buf.getvalue()


def make_noisy_wav_bytes(seconds: float = 6.0) -> bytes:
    rng = np.random.default_rng(7)
    noise = (rng.normal(0, 0.35, int(16000 * seconds))).clip(-0.95, 0.95).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, noise, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_pitch_tone_wav_bytes(freq_hz: float, seconds: float = 6.0) -> bytes:
    t = np.linspace(0, seconds, int(16000 * seconds), endpoint=False, dtype=np.float32)
    # Harmonic-rich voiced-like tone so YIN and Praat measure clean pitch
    sig = (
        0.5 * np.sin(2 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2 * np.pi * (freq_hz * 2) * t)
        + 0.12 * np.sin(2 * np.pi * (freq_hz * 3) * t)
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def run_tests() -> None:
    wav_30s = make_30s_speech_wav_bytes()
    silent_2s = make_silent_wav_bytes(2.0)

    with TestClient(app) as client:
        # 1. Health check
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200, health_resp.text
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["agents"]["count"] == 6
        assert health["agents"]["initialized"] is True
        assert health["agents"]["coordinator"] == "vocalhealth_coordinator"
        assert health["models"]["whisper_loaded"] is True
        print("[PASS] GET /api/health:", json.dumps(health))

        # 2. Read & Speak 30-second end-to-end test
        read_resp = client.post(
            "/api/analyze",
            files={"audio": ("read_30s.wav", wav_30s, "audio/wav")},
            data={
                "mode": "read",
                "duration": "30",
                "session_metadata": json.dumps(
                    {"passage_id": "morning_walk", "passage_title": "A Calm Morning Walk"}
                ),
            },
        )
        assert read_resp.status_code == 200, read_resp.text
        read_data = read_resp.json()
        assert read_data["recording_mode"] == "read"
        assert read_data["recording_duration_seconds"] >= 29.9
        assert len(read_data["agent_execution_trace"]) == 7  # 6 specialists + coordinator
        for key in (
            "mike_report",
            "overall_summary",
            "pitch_analysis",
            "voice_quality",
            "speech_analysis",
            "breathing_analysis",
            "voice_strengths",
            "areas_to_improve",
            "personalized_feedback",
            "safety_and_reliability",
        ):
            assert key in read_data["ui_report"], f"Missing UI section {key}"
        mike = read_data["ui_report"]["mike_report"]
        assert mike.get("greeting") and mike.get("feedback_paragraph") and mike.get("improvement_tip")
        print(
            f"[PASS] POST /api/analyze (read, 30s): elapsed={read_data['processing_time_seconds']}s, "
            f"status={read_data['overall_status']}, ai={read_data.get('ai_synthesis_mode')}"
        )

        # 3. Report retrieval by session_id
        session_id = read_data["session_id"]
        get_resp = client.get(f"/api/report/{session_id}")
        assert get_resp.status_code == 200, get_resp.text
        assert get_resp.json()["session_id"] == session_id
        print(f"[PASS] GET /api/report/{session_id}")

        # 4. Speak Freely 30-second end-to-end test
        free_resp = client.post(
            "/api/analyze",
            files={"audio": ("free_30s.wav", wav_30s, "audio/wav")},
            data={"mode": "free_speech", "duration": "30"},
        )
        assert free_resp.status_code == 200, free_resp.text
        free_data = free_resp.json()
        assert free_data["recording_mode"] == "free_speech"
        print(
            f"[PASS] POST /api/analyze (free_speech, 30s): elapsed={free_data['processing_time_seconds']}s, "
            f"status={free_data['overall_status']}, ai={free_data.get('ai_synthesis_mode')}"
        )

        # 4b. Upload recording mode (MP3 file) & multi-language Read mode
        mp3_bytes = (PROJECT_DIR / "audio" / "test_voice.mp3").read_bytes()
        upload_resp = client.post(
            "/api/analyze",
            files={"audio": ("sample.mp3", mp3_bytes, "audio/mpeg")},
            data={"mode": "upload"},
        )
        assert upload_resp.status_code == 200, upload_resp.text
        upload_data = upload_resp.json()
        assert upload_data["recording_mode"] == "upload"
        assert upload_data["report_title"].startswith("Voxora")
        print(
            f"[PASS] POST /api/analyze (upload, mp3): elapsed={upload_data['processing_time_seconds']}s, "
            f"status={upload_data['overall_status']}, ai={upload_data.get('ai_synthesis_mode')}"
        )

        # 5. Edge case: silent audio (partial specialist failure handled cleanly without crashing)
        silent_resp = client.post(
            "/api/analyze",
            files={"audio": ("silent.wav", silent_2s, "audio/wav")},
            data={"mode": "free_speech", "duration": "2"},
        )
        assert silent_resp.status_code == 200, silent_resp.text
        silent_data = silent_resp.json()
        assert silent_data["overall_status"] == "failed"
        assert len(silent_data["failed_or_unavailable_sections"]) >= 1
        print(
            f"[PASS] Silent audio graceful partial failure: unavailable={silent_data['failed_or_unavailable_sections']}"
        )

        # 6. Validation errors: invalid mode, empty file, bad extension, corrupted audio, 404 report
        bad_mode = client.post(
            "/api/analyze",
            files={"audio": ("test.wav", wav_30s[:1000], "audio/wav")},
            data={"mode": "invalid_mode"},
        )
        assert bad_mode.status_code == 400

        empty_audio = client.post(
            "/api/analyze",
            files={"audio": ("empty.wav", b"", "audio/wav")},
            data={"mode": "read"},
        )
        assert empty_audio.status_code == 400

        bad_ext = client.post(
            "/api/analyze",
            files={"audio": ("bad.txt", b"hello", "text/plain")},
            data={"mode": "upload"},
        )
        assert bad_ext.status_code == 400
        assert "Invalid format" in bad_ext.json()["detail"]

        bad_img = client.post(
            "/api/analyze",
            files={"audio": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
            data={"mode": "upload"},
        )
        assert bad_img.status_code == 400
        assert "Invalid format" in bad_img.json()["detail"]

        corrupt_wav = client.post(
            "/api/analyze",
            files={"audio": ("corrupt.wav", b"not-a-wav-file", "audio/wav")},
            data={"mode": "read"},
        )
        assert corrupt_wav.status_code == 400
        assert "Invalid format" in corrupt_wav.json()["detail"]

        # 6b. Too noisy audio alert
        noisy_resp = client.post(
            "/api/analyze",
            files={"audio": ("noisy.wav", make_noisy_wav_bytes(6.0), "audio/wav")},
            data={"mode": "free_speech", "duration": "6"},
        )
        assert noisy_resp.status_code == 200, noisy_resp.text
        noisy_data = noisy_resp.json()
        assert noisy_data.get("recording_alert") is not None
        assert noisy_data["recording_alert"]["type"] == "too_noisy"
        assert "too noisy" in noisy_data["recording_alert"]["title"].lower()
        print("[PASS] Noisy audio alert verified:", noisy_data["recording_alert"]["title"])

        # 6c. Out-of-range pitch alert (higher than optimal > 270 Hz)
        high_pitch_resp = client.post(
            "/api/analyze",
            files={"audio": ("high.wav", make_pitch_tone_wav_bytes(330.0, 6.0), "audio/wav")},
            data={"mode": "free_speech", "duration": "6"},
        )
        assert high_pitch_resp.status_code == 200, high_pitch_resp.text
        high_data = high_pitch_resp.json()
        assert high_data.get("recording_alert") is not None
        assert high_data["recording_alert"]["type"] == "pitch_out_of_range"
        assert high_data["recording_alert"]["direction"] == "high"
        assert "doctor" in high_data["recording_alert"]["title"].lower()
        print("[PASS] High-pitch doctor alert verified:", high_data["recording_alert"]["title"])

        missing_report = client.get("/api/report/nonexistent_session_12345")
        assert missing_report.status_code == 404

        # 7. Android APK distribution endpoints & download page
        dl_page = client.get("/download")
        assert dl_page.status_code == 200
        assert "Download Voxora" in dl_page.text
        assert "Voxora.apk" in dl_page.text

        dl_info = client.get("/api/download/info")
        assert dl_info.status_code == 200
        info_json = dl_info.json()
        assert info_json["available"] is True
        assert info_json["filename"] == "Voxora.apk"
        assert info_json["mime_type"] == "application/vnd.android.package-archive"
        assert info_json["size_bytes"] > 500_000

        apk_head = client.head("/Voxora.apk")
        assert apk_head.status_code == 200
        assert apk_head.headers["content-type"].startswith("application/vnd.android.package-archive")
        assert 'filename="Voxora.apk"' in apk_head.headers["content-disposition"]

        apk_get = client.get("/Voxora.apk")
        assert apk_get.status_code == 200
        assert apk_get.content[:2] == b"PK"  # Valid ZIP/APK archive magic bytes

        qr_svg = client.get("/api/download/qr.svg")
        assert qr_svg.status_code == 200
        assert "image/svg+xml" in qr_svg.headers["content-type"]
        assert "<svg" in qr_svg.text
        print("[PASS] APK distribution page, MIME type, binary PK header, and QR SVG verified")
        print("[PASS] All validation and error handling tests passed")


if __name__ == "__main__":
    run_tests()
