"""Field-health (NDVI) time series.

* If Google Earth Engine is installed and `GEE_PROJECT` is set, real Sentinel-2
  NDVI is fetched for a 50 m buffer around the point.
* Otherwise a clearly-labelled **simulated** series is generated so the full
  pipeline can be demonstrated offline. Never present simulated data as real.
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np


def _classify(series: list[dict]) -> dict:
    vals = np.array([p["ndvi"] for p in series], dtype=float)
    latest = float(vals[-1])
    tail = vals[-4:]
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 2 else 0.0
    status = "poor" if latest < 0.30 else "moderate" if latest < 0.50 else "good"
    trend = "falling" if slope < -0.02 else "rising" if slope > 0.02 else "stable"
    return {"latest": round(latest, 3), "status": status, "trend": trend, "slope": round(slope, 4)}


def _simulated(lat: float, lon: float, points: int = 12) -> list[dict]:
    seed = (int(abs(lat) * 1000) * 100003 + int(abs(lon) * 1000)) % (2**32)
    rng = np.random.default_rng(seed)
    end = dt.date.today()
    base = rng.uniform(0.35, 0.55)
    amp = rng.uniform(0.15, 0.30)
    stress = rng.random() < 0.4  # some fields show recent decline
    out = []
    for i in range(points):
        d = end - dt.timedelta(days=7 * (points - 1 - i))
        v = base + amp * np.sin(np.pi * i / (points - 1)) + rng.normal(0, 0.02)
        if stress and i >= points - 4:
            v -= 0.06 * (i - (points - 5))
        out.append({"date": d.isoformat(), "ndvi": round(float(np.clip(v, 0.05, 0.9)), 3)})
    return out


def _gee(lat: float, lon: float, days: int = 90) -> list[dict] | None:
    project = os.environ.get("GEE_PROJECT")
    if not project:
        return None
    try:
        import ee  # noqa: WPS433

        ee.Initialize(project=project)
        pt = ee.Geometry.Point([lon, lat])
        end = dt.date.today()
        start = end - dt.timedelta(days=days)
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(pt)
               .filterDate(start.isoformat(), end.isoformat())
               .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

        def to_feature(img):
            nd = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
            val = nd.reduceRegion(ee.Reducer.mean(), pt.buffer(50), 10).get("ndvi")
            return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "ndvi": val})

        feats = col.map(to_feature).filter(ee.Filter.notNull(["ndvi"])).getInfo()["features"]
        series = sorted(({"date": f["properties"]["date"], "ndvi": round(f["properties"]["ndvi"], 3)}
                         for f in feats), key=lambda p: p["date"])
        return series if len(series) >= 3 else None
    except Exception:
        return None


def get_ndvi(lat: float, lon: float) -> dict:
    series = _gee(lat, lon)
    source = "sentinel-2 (Google Earth Engine)"
    if series is None:
        series, source = _simulated(lat, lon), "simulated-demo"
    return {"source": source, "lat": lat, "lon": lon, "series": series, **_classify(series)}
