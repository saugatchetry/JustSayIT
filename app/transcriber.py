import os
import tempfile
from pathlib import Path

from faster_whisper import WhisperModel

from app.config import settings


class Transcriber:
    def __init__(self) -> None:
        self._model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )

    def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, str]:
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        try:
            segments, info = self._model.transcribe(
                tmp_path,
                beam_size=5,
                language=None,  # auto-detect
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            text = " ".join(seg.text.strip() for seg in segments)
            return text.strip(), info.language
        finally:
            os.unlink(tmp_path)


# Loaded once at import time — stays GPU-resident for the lifetime of the process.
transcriber = Transcriber()
