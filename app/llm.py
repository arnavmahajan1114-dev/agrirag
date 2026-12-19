"""Optional LLM answer generation (grounded in retrieved passages).

Set ANTHROPIC_API_KEY to enable. Without it the app still works and returns a
retrieval-based answer straight from the knowledge base.
"""
from __future__ import annotations

import os

LANG_NAMES = {"en": "English", "hi": "Hindi", "pa": "Punjabi (Gurmukhi script)"}


def enabled() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def generate(question: str, language: str, passages: list[dict], diagnosis: dict | None,
             ndvi: dict | None) -> str | None:
    if not enabled() or not passages:
        return None
    context = "\n\n".join(f"[{i + 1}] {p['title']}: {p['text_en']}" for i, p in enumerate(passages))
    extra = []
    if diagnosis and diagnosis.get("label"):
        extra.append(f"Photo screening result ({diagnosis['method']}): {diagnosis['label']} "
                     f"(confidence {diagnosis.get('confidence')}). This is only a screening aid.")
    if ndvi:
        extra.append(f"Satellite NDVI: latest {ndvi['latest']} ({ndvi['status']}), trend {ndvi['trend']} "
                     f"[source: {ndvi['source']}].")
    system = (
        "You are an agricultural advisory assistant for farmers in India. Answer ONLY using the numbered "
        "context passages provided; if they do not cover the question, say so and recommend contacting the "
        "local KVK / agriculture extension officer. Be concise (under 150 words), practical, and cite passages "
        "like [1]. Never invent pesticide doses; tell the farmer to follow the product label and local "
        f"advisory. Reply in {LANG_NAMES.get(language, 'English')}."
    )
    user = f"Question: {question or '(photo only)'}\n\n" + "\n".join(extra) + f"\n\nContext:\n{context}"
    try:
        import httpx  # imported lazily so the app runs without it when no API key is set

        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                     "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"), "max_tokens": 600,
                  "system": system, "messages": [{"role": "user", "content": user}]},
            timeout=40,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", [])).strip() or None
    except Exception:
        return None
