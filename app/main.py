import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.audit import log_transcription
from app.enhancer import enhance
from app.transcriber import transcriber


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Transcriber is already loaded at module import; this is a no-op but
    # keeps the pattern explicit so startup failures surface early.
    _ = transcriber
    yield


app = FastAPI(title="JustSayIT Backend", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    filename = audio.filename or "audio.wav"
    start = time.monotonic()

    loop = asyncio.get_event_loop()

    raw_text, language = await loop.run_in_executor(
        None, transcriber.transcribe, audio_bytes, filename
    )

    if not raw_text:
        raise HTTPException(status_code=422, detail="No speech detected in audio")

    cleaned_text, was_enhanced = await loop.run_in_executor(
        None, enhance, raw_text, language
    )

    duration_ms = int((time.monotonic() - start) * 1000)

    log_transcription(
        audio_filename=filename,
        language=language,
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        was_enhanced=was_enhanced,
        duration_ms=duration_ms,
    )

    return JSONResponse({"text": cleaned_text, "language": language})
