# 🌾 AgriRAG – Multilingual Crop Advisory with Photo, Voice and Satellite Data

A final-year AI/ML project: a farmer asks a question by voice or text (English, Hindi or Punjabi), optionally uploads a leaf photo and shares a field location. The system combines

1. **Leaf-photo screening** – CNN (EfficientNet-B0, optional) or a colour-based heuristic fallback
2. **Satellite field health** – Sentinel-2 NDVI time series (Google Earth Engine, optional; simulated demo data otherwise)
3. **Retrieval-Augmented Generation** – answers grounded in a curated agronomy knowledge base; an LLM (optional) writes the final answer in the farmer's language

and returns advice with the sources it used.

> ⚠️ Decision support only. Not a substitute for a local KVK / agriculture officer. Pesticide doses must always follow the product label.

## Architecture

```
Browser (voice, photo, GPS) ──JSON──► FastAPI /api/advise
                                         ├─ vision.py   photo → label (+ query hint)
                                         ├─ ndvi.py     lat/lon → NDVI series, status, trend
                                         ├─ rag.py      question + hint → top-k passages (TF-IDF char n-grams)
                                         └─ llm.py      grounded answer (optional) ── else KB text in chosen language
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000
```

Run the tests: `pytest -q`

### Optional features
| Feature | How |
|---|---|
| LLM-written answers | `export ANTHROPIC_API_KEY=...` (optional `ANTHROPIC_MODEL`) |
| Real NDVI | `pip install earthengine-api`, `earthengine authenticate`, `export GEE_PROJECT=<your-project>` |
| CNN disease model | download a dataset (PlantVillage / PlantDoc), then `python train/train_classifier.py --data data/plant_images` |
| Docker | `docker build -t agrirag . && docker run -p 8000:8000 agrirag` |

Without any of these the app still runs fully offline: retrieval answers, heuristic photo screening and clearly-labelled simulated NDVI.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, whether LLM is enabled |
| GET | `/api/kb` | list knowledge-base entries |
| GET | `/api/ndvi?lat=&lon=` | NDVI series for a point |
| POST | `/api/advise` | `{question, language: en/hi/pa, lat, lon, image_base64}` → answer, diagnosis, ndvi, sources |

Interactive docs at `/docs`.

## Evaluation plan (for your report)
1. **Vision**: accuracy/F1 on PlantVillage (lab) vs PlantDoc (field) – report the generalisation gap; add Grad-CAM.
2. **Retrieval**: build ~100 labelled questions per language; report Recall@1/3 and MRR for TF-IDF vs a multilingual dense embedding model (e.g. multilingual-e5).
3. **Answer quality**: with vs without RAG – faithfulness (claims supported by passages) and hallucination rate, scored by human raters.
4. **Multimodal ablation**: text-only vs text+photo vs text+photo+NDVI.
5. **Latency/size**: end-to-end seconds on a laptop CPU.

## Known limitations (be upfront about these in your viva)
- The shipped knowledge base is a small, hand-written summary (10 entries). Replace/extend `data/knowledge_base.json` with real PAU / ICAR / state-university advisories and cite them.
- The colour heuristic is a screening aid, not a classifier. Use the CNN for real results.
- NDVI is **simulated** unless Google Earth Engine is configured.
- Voice input uses the browser's Web Speech API (Chrome / Edge / Android Chrome); quality for Punjabi varies.

## Roadmap ideas
Dense retrieval, Whisper for offline speech-to-text, soil-moisture and weather APIs, crop-stage detection, WhatsApp bot front-end, on-device quantised model.

## License
MIT
