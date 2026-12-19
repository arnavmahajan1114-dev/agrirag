import base64
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def _b64():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 200, 40)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_advise_text_only():
    r = client.post("/api/advise", json={"question": "rice leaves diamond spots", "language": "en"})
    assert r.status_code == 200 and r.json()["sources"][0]["id"] == "rice-blast"


def test_advise_with_image_and_location():
    r = client.post("/api/advise", json={"question": "", "language": "hi", "image_base64": _b64(),
                                         "lat": 30.9, "lon": 76.6})
    assert r.status_code == 200 and r.json()["ndvi"] is not None


def test_validation_errors():
    assert client.post("/api/advise", json={"question": ""}).status_code == 400
    assert client.post("/api/advise", json={"question": "x", "image_base64": "@@@"}).status_code == 400
    assert client.post("/api/advise", json={"question": "x", "language": "fr"}).status_code == 422
    assert client.get("/api/ndvi", params={"lat": 200, "lon": 0}).status_code == 422


def test_frontend_served():
    assert client.get("/").status_code == 200
