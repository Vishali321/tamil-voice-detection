from fastapi import FastAPI, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
import base64
import uuid
import librosa
import numpy as np
import os

app = FastAPI(
    title="Tamil AI-Generated Voice Detection API",
    description="Detects whether a Tamil voice is AI-generated or Human",
    version="1.0"
)

# ---------------- API KEY ----------------
API_KEY = "nila123"
api_key_header = APIKeyHeader(name="My_Secret_api_key", auto_error=False)

def verify_api_key(api_key: str = Depends(api_key_header)):
    return api_key == API_KEY

# ---------------- REQUEST MODEL ----------------
class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

# ---------------- CORE ENDPOINT ----------------
@app.post("/api/voice-detection")
def detect_voice(
    data: VoiceRequest,
    authorized: bool = Depends(verify_api_key)
):
    # Authentication
    if not authorized:
        return {"status": "error", "message": "Invalid API key"}

    # Tamil only
    if data.language.lower() != "tamil":
        return {
            "status": "error",
            "message": "Only Tamil language is supported"
        }

    if data.audioFormat.lower() != "mp3":
        return {
            "status": "error",
            "message": "Only MP3 audio is supported"
        }

    temp_file = f"temp_{uuid.uuid4().hex}.mp3"

    try:
        # Decode Base64
        audio_bytes = base64.b64decode(data.audioBase64)
        with open(temp_file, "wb") as f:
            f.write(audio_bytes)

        # Load audio
        y, sr = librosa.load(temp_file, sr=None, mono=True)

        if len(y) < sr:
            return {
                "status": "error",
                "message": "Audio too short for analysis"
            }

        # -------- Feature Extraction --------
        # Pitch
        pitch, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7")
        )
        pitch_std = float(np.nanstd(pitch))

        # Energy
        energy = librosa.feature.rms(y=y)[0]
        energy_std = float(np.std(energy))

        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_std = float(np.std(centroid))

    except Exception:
        return {
            "status": "error",
            "message": "Failed to process audio"
        }

    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    # -------- Decision Logic --------
    ai_score = 0

    if pitch_std < 18:
        ai_score += 1
    if energy_std < 0.02:
        ai_score += 1
    if centroid_std < 600:
        ai_score += 1

    if ai_score >= 2:
        classification = "AI_GENERATED"
        confidence = round(0.75 + 0.08 * ai_score, 2)
        explanation = (
            "Tamil voice shows unnaturally stable pitch, loudness, "
            "and spectral characteristics"
        )
    else:
        classification = "HUMAN"
        confidence = round(0.75 + 0.08 * (3 - ai_score), 2)
        explanation = (
            "Tamil voice exhibits natural human variations "
            "in pitch and energy"
        )

    return {
        "status": "success",
        "language": "Tamil",
        "classification": classification,
        "confidenceScore": confidence,
        "explanation": explanation
    }





