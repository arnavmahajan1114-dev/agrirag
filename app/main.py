"""FastAPI server: JSON API + static frontend.

Run:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import base64
import binascii
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import advisor, llm, ndvi as ndvi_mod, tts

MAX_IMAGE_BYTES = 8 * 1024 * 1024
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="AgriRAG", version="1.0.0",
              description="Multilingual crop advisory: photo screening + satellite NDVI + RAG.")


class AdviseRequest(BaseModel):
    question: str = Field("", max_length=1000)
    language: str = Field("en", pattern="^(en|hi|pa)$")
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)
    image_base64: str | None = None


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    language: str = Field("en", pattern="^(en|hi|pa)$")


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_enabled": llm.enabled(), "kb_documents": len(advisor.kb.docs)}


@app.get("/api/kb")
def list_kb():
    return [{"id": d["id"], "crop": d["crop"], "title": d["title"]} for d in advisor.kb.docs]


@app.get("/api/ndvi")
def ndvi(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    return ndvi_mod.get_ndvi(lat, lon)


@app.post("/api/advise")
def advise(req: AdviseRequest):
    image_bytes = None
    if req.image_base64:
        payload = req.image_base64.split(",", 1)[-1]  # tolerate data: URLs
        try:
            image_bytes = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "image_base64 is not valid base64")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image too large (max 8 MB)")
    if not req.question.strip() and image_bytes is None:
        raise HTTPException(400, "Provide a question, a photo, or both")
    try:
        return advisor.advise(req.question, req.language, image_bytes, req.lat, req.lon)
    except ValueError as exc:  # unreadable image
        raise HTTPException(400, str(exc))


@app.post("/api/tts")
def speak(req: TTSRequest):
    """MP3 speech for the answer; used when the browser has no voice for the language (e.g. Punjabi)."""
    try:
        audio = tts.synthesize(req.text, req.language)
    except ImportError:
        raise HTTPException(503, "Text-to-speech is not installed on the server (pip install gTTS)")
    except Exception:
        raise HTTPException(502, "Text-to-speech service is unavailable right now")
    return Response(content=audio, media_type="audio/mpeg")


# Must be last so it does not shadow /api routes.
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
