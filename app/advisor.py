"""Orchestrates photo analysis + satellite NDVI + retrieval + answer generation."""
from __future__ import annotations

from . import llm, ndvi as ndvi_mod, vision
from .rag import KnowledgeBase

LANGS = ("en", "hi", "pa")
kb = KnowledgeBase()

T = {
    "en": {
        "photo": "Photo screening", "field": "Field health (NDVI)", "advice": "Advice",
        "nohit": "I could not find a close match in my knowledge base. Please describe the crop, leaf colour "
                 "and spots, or contact your nearest KVK / agriculture officer.",
        "disclaimer": "Decision support only. Confirm with your local KVK / agriculture officer and always "
                      "follow pesticide label instructions.",
        "status": {"good": "good", "moderate": "moderate", "poor": "poor"},
        "trend": {"rising": "rising", "stable": "stable", "falling": "falling"},
        "sim": " (simulated demo data)",
    },
    "hi": {
        "photo": "फोटो जांच", "field": "खेत की सेहत (NDVI)", "advice": "सलाह",
        "nohit": "मेरे ज्ञान-भंडार में कोई नज़दीकी जानकारी नहीं मिली। कृपया फसल, पत्ती का रंग और धब्बों का "
                 "विवरण दें, या अपने नज़दीकी KVK / कृषि अधिकारी से संपर्क करें।",
        "disclaimer": "यह केवल निर्णय-सहायता है। अपने स्थानीय KVK / कृषि अधिकारी से पुष्टि करें और दवा के लेबल "
                      "की हिदायतें अवश्य मानें।",
        "status": {"good": "अच्छी", "moderate": "मध्यम", "poor": "कमजोर"},
        "trend": {"rising": "बढ़ रही", "stable": "स्थिर", "falling": "घट रही"},
        "sim": " (नकली डेमो डेटा)",
    },
    "pa": {
        "photo": "ਫੋਟੋ ਜਾਂਚ", "field": "ਖੇਤ ਦੀ ਸਿਹਤ (NDVI)", "advice": "ਸਲਾਹ",
        "nohit": "ਮੇਰੇ ਗਿਆਨ-ਭੰਡਾਰ ਵਿੱਚ ਕੋਈ ਨਜ਼ਦੀਕੀ ਜਾਣਕਾਰੀ ਨਹੀਂ ਮਿਲੀ। ਕਿਰਪਾ ਕਰਕੇ ਫਸਲ, ਪੱਤੇ ਦਾ ਰੰਗ ਅਤੇ ਧੱਬਿਆਂ "
                 "ਦਾ ਵੇਰਵਾ ਦਿਓ, ਜਾਂ ਆਪਣੇ ਨੇੜਲੇ KVK / ਖੇਤੀਬਾੜੀ ਅਧਿਕਾਰੀ ਨਾਲ ਸੰਪਰਕ ਕਰੋ।",
        "disclaimer": "ਇਹ ਸਿਰਫ਼ ਫ਼ੈਸਲਾ-ਸਹਾਇਤਾ ਹੈ। ਆਪਣੇ ਸਥਾਨਕ KVK / ਖੇਤੀਬਾੜੀ ਅਧਿਕਾਰੀ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ ਅਤੇ ਦਵਾਈ ਦੇ ਲੇਬਲ "
                      "ਦੀਆਂ ਹਦਾਇਤਾਂ ਜ਼ਰੂਰ ਮੰਨੋ।",
        "status": {"good": "ਚੰਗੀ", "moderate": "ਦਰਮਿਆਨੀ", "poor": "ਕਮਜ਼ੋਰ"},
        "trend": {"rising": "ਵਧ ਰਹੀ", "stable": "ਸਥਿਰ", "falling": "ਘਟ ਰਹੀ"},
        "sim": " (ਨਕਲੀ ਡੈਮੋ ਡਾਟਾ)",
    },
}


def _ndvi_line(nd: dict, lang: str) -> str:
    t = T[lang]
    line = f"{t['field']}: NDVI {nd['latest']:.2f} – {t['status'][nd['status']]}, {t['trend'][nd['trend']]}"
    return line + (t["sim"] if nd["source"] == "simulated-demo" else "")


def _text_for(doc: dict, lang: str) -> str:
    return doc.get(f"text_{lang}") or doc["text_en"]


def advise(question: str = "", language: str = "en", image_bytes: bytes | None = None,
           lat: float | None = None, lon: float | None = None) -> dict:
    lang = language if language in LANGS else "en"
    question = (question or "").strip()
    diagnosis = vision.analyze_leaf_bytes(image_bytes) if image_bytes else None

    ndvi = ndvi_mod.get_ndvi(lat, lon) if lat is not None and lon is not None else None

    query = " ".join(filter(None, [question, diagnosis["query_hint"] if diagnosis else ""]))
    if ndvi and ndvi["status"] == "poor" or (ndvi and ndvi["trend"] == "falling"):
        query += " ndvi field health stress low falling"
    hits = kb.search(query, k=3)
    passages = [h.doc for h in hits]

    t = T[lang]
    answer = llm.generate(question, lang, passages, diagnosis, ndvi)
    answer_source = "llm+rag" if answer else "knowledge-base"
    if not answer:
        parts = []
        if diagnosis and diagnosis.get("label"):
            parts.append(f"{t['photo']}: {diagnosis['label']}")
        if ndvi:
            parts.append(_ndvi_line(ndvi, lang))
        parts.append(f"{t['advice']}: {_text_for(passages[0], lang)}" if passages else t["nohit"])
        answer = "\n\n".join(parts)

    return {
        "language": lang,
        "answer": answer,
        "answer_source": answer_source,
        "disclaimer": t["disclaimer"],
        "diagnosis": diagnosis,
        "ndvi": ndvi,
        "sources": [{"id": h.doc["id"], "title": h.doc["title"], "score": round(h.score, 3),
                     "source": h.doc["source"]} for h in hits],
    }
