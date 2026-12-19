"""Core-logic tests (no web framework needed)."""
import io

import numpy as np
from PIL import Image

from app import advisor, ndvi, vision
from app.rag import KnowledgeBase


def _img_bytes(rgb, size=(120, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_kb_loads_all_languages():
    kb = KnowledgeBase()
    assert len(kb.docs) >= 10
    for d in kb.docs:
        assert d["text_en"] and d["text_hi"] and d["text_pa"]


def test_retrieval_english():
    kb = KnowledgeBase()
    assert kb.search("yellow stripes with powder on wheat leaves")[0].doc["id"] == "wheat-yellow-rust"
    assert kb.search("diamond shaped spots on paddy leaves")[0].doc["id"] == "rice-blast"
    assert kb.search("leaves curling upwards cotton whitefly")[0].doc["id"] == "cotton-leaf-curl"


def test_retrieval_hindi_and_punjabi():
    kb = KnowledgeBase()
    assert kb.search("धान की पत्तियों पर हीरे जैसे धब्बे")[0].doc["crop"] == "rice"
    assert kb.search("ਕਪਾਹ ਦੇ ਪੱਤੇ ਮੁੜ ਰਹੇ ਹਨ ਚਿੱਟੀ ਮੱਖੀ")[0].doc["crop"] == "cotton"


def test_vision_green_vs_yellow():
    green = vision.analyze_leaf_bytes(_img_bytes((40, 160, 50)))
    yellow = vision.analyze_leaf_bytes(_img_bytes((220, 200, 40)))
    assert "healthy" in green["label"].lower()
    assert "yellow" in yellow["label"].lower()
    assert yellow["fractions"]["yellow"] > 0.8


def test_vision_rejects_garbage():
    try:
        vision.analyze_leaf_bytes(b"not an image")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_ndvi_deterministic_and_bounded():
    a, b = ndvi.get_ndvi(30.74, 76.65), ndvi.get_ndvi(30.74, 76.65)
    assert a["series"] == b["series"]
    assert all(0 <= p["ndvi"] <= 1 for p in a["series"])
    assert a["status"] in {"good", "moderate", "poor"} and a["trend"] in {"rising", "stable", "falling"}


def test_advisor_end_to_end_all_languages():
    for lang in ("en", "hi", "pa"):
        out = advisor.advise("my wheat has yellow stripes", lang, _img_bytes((220, 200, 40)), 30.74, 76.65)
        assert out["answer"] and out["sources"] and out["ndvi"]["source"] == "simulated-demo"
        assert out["disclaimer"]


def test_advisor_no_match_message():
    out = advisor.advise("zzzz qqqq", "en")
    assert "KVK" in out["answer"]
