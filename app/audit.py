import json
import logging
import os
from datetime import datetime, timezone

from app.config import settings

os.makedirs(os.path.dirname(settings.audit_log_file), exist_ok=True)

_handler = logging.FileHandler(settings.audit_log_file, encoding="utf-8")
_handler.setFormatter(logging.Formatter("%(message)s"))

_logger = logging.getLogger("justsayit.audit")
_logger.setLevel(logging.INFO)
_logger.addHandler(_handler)
_logger.propagate = False


def log_transcription(
    *,
    audio_filename: str,
    language: str,
    raw_text: str,
    cleaned_text: str,
    was_enhanced: bool,
    duration_ms: int,
) -> None:
    _logger.info(
        json.dumps(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "audio_file": audio_filename,
                "language": language,
                "was_enhanced": was_enhanced,
                "duration_ms": duration_ms,
                "raw": raw_text,
                "cleaned": cleaned_text,
            },
            ensure_ascii=False,
        )
    )
