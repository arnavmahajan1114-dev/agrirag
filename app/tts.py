"""Server-side text-to-speech fallback (Google TTS via gTTS).

Browsers can only speak with voices installed on the user's device, and Punjabi
(pa-IN) is often missing. This endpoint returns an MP3 so Read-aloud works anywhere.
Needs internet access on the server and `pip install gTTS` (>= 2.5.3 for Punjabi).
"""
from __future__ import annotations

import io

_LANG = {"en": "en", "hi": "hi", "pa": "pa"}


def synthesize(text: str, language: str) -> bytes:
    from gtts import gTTS  # imported lazily so the rest of the app runs without it

    kwargs = {"tld": "co.in"} if language == "en" else {}  # Indian-English accent
    buf = io.BytesIO()
    gTTS(text=text, lang=_LANG.get(language, "en"), **kwargs).write_to_fp(buf)
    return buf.getvalue()
