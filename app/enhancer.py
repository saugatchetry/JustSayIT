import re

from openai import OpenAI

from app.config import settings

# ---------------------------------------------------------------------------
# Skip heuristics — if any trigger, the raw transcript is returned as-is.
# ---------------------------------------------------------------------------

_FILLER_WORDS = {
    "um", "uh", "umm", "uhh", "hmm", "er", "err", "erm",
    "like", "basically", "literally", "you know", "i mean",
    "sort of", "kind of",
}

_URL_RE = re.compile(
    r"https?://\S+|www\.\S+|\S+\.(com|org|net|io|dev|ai|co)\b",
    re.IGNORECASE,
)

# Matches common code tokens that suggest the text is a code snippet or command.
_CODE_RE = re.compile(
    r"```"
    r"|\bdef \b|\bfunction\b|\bconst \b|\bvar \b|\blet \b"
    r"|\bimport \b|\bfrom \b|\bclass \b"
    r"|=>|!=|==|>=|<=|\{|\[",
)

_MIN_WORDS = 8

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a transcription editor. "
    "Clean up the spoken transcription by:\n"
    "1. Removing filler words (um, uh, hmm, er, like, you know, basically, etc.)\n"
    "2. Fixing grammatical errors while preserving the speaker's meaning and tone\n"
    "3. Preserving all technical terms, names, numbers, URLs, and dates exactly as spoken\n"
    "4. Keeping the response in the same language as the input\n"
    "Return ONLY the cleaned text — no explanation, no commentary."
)

# ---------------------------------------------------------------------------
# LM Studio client (OpenAI-compatible)
# ---------------------------------------------------------------------------

# LM Studio does not require a real API key; any non-empty string works.
_client = OpenAI(base_url=settings.lm_studio_base_url, api_key="lm-studio")


def _should_skip(text: str) -> bool:
    if len(text.split()) < _MIN_WORDS:
        return True
    if _URL_RE.search(text):
        return True
    if _CODE_RE.search(text):
        return True
    text_lower = text.lower()
    if not any(filler in text_lower for filler in _FILLER_WORDS):
        # No fillers detected — assume text is already clean enough.
        return True
    return False


def enhance(raw_text: str, language: str) -> tuple[str, bool]:
    """Return (cleaned_text, was_enhanced).

    Falls back to raw_text if the LM Studio call fails, so the pipeline
    never blocks on LLM availability.
    """
    if not settings.llm_enhancement_enabled or _should_skip(raw_text):
        return raw_text, False

    try:
        response = _client.chat.completions.create(
            model=settings.lm_studio_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": raw_text},
            ],
            temperature=0.1,
            max_tokens=1024,
            timeout=settings.lm_studio_timeout,
            # Disable Qwen3 extended thinking — we want fast, deterministic output.
            # LM Studio passes extra_body fields through to the model runtime.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        cleaned = response.choices[0].message.content.strip()
        return cleaned, True
    except Exception:
        # LM Studio unavailable or model not loaded — degrade gracefully.
        return raw_text, False
