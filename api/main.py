"""
api/main.py
===========
FastAPI Production Microservice for Grievance AI Inference.
Provides endpoints for Category Classification, NLI Urgency Prediction, and Intelligent Priority Scoring.
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ComplaintRequest,
    CategoryPrediction,
    UrgencyPrediction,
    PriorityPrediction,
    FullPredictionResponse,
    OverrideRequest,
    BatchComplaintRequest,
    BatchPredictionResponse
)
from api.inference import GrievanceInferenceEngine
from api.web_api import router as web_router, init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

engine: GrievanceInferenceEngine = None
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    log.info("Starting up FastAPI Grievance AI & Web Service...")
    init_db()
    engine = GrievanceInferenceEngine(preload_nli=False)
    yield
    log.info("Shutting down FastAPI Grievance AI service...")


app = FastAPI(
    title="AI Government Grievance Classification and Priority Prediction System",
    description="Full-stack research-oriented NLP system combining hybrid category classification, zero-shot NLI urgency inference, transparent multi-factor priority scoring, and relational grievance management.",
    version="1.2.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Mount Relational Web Portal API (/api/auth, /api/complaints, /api/admin)
app.include_router(web_router)


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "HEALTHY",
        "service": "Grievance AI Prediction API",
        "version": "1.1.0",
        "engine_ready": engine is not None,
        "device": getattr(engine, "device", "unknown") if engine else "none",
        "cached_queries": len(getattr(engine, "_cache", {})) if engine else 0
    }


@app.post("/predict/category", response_model=CategoryPrediction, tags=["Prediction"])
async def predict_category(req: ComplaintRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    try:
        return await asyncio.to_thread(engine.predict_category, req.complaint_text, language=req.language)
    except Exception as e:
        log.error("Error predicting category: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/urgency", response_model=UrgencyPrediction, tags=["Prediction"])
async def predict_urgency(req: ComplaintRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    try:
        return await asyncio.to_thread(engine.predict_urgency, req.complaint_text, language=req.language)
    except Exception as e:
        log.error("Error predicting urgency: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/full", response_model=FullPredictionResponse, tags=["Prediction"])
async def predict_full(req: ComplaintRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    try:
        return await asyncio.to_thread(engine.predict_full, req.complaint_text, location=req.location, language=req.language)
    except Exception as e:
        log.error("Error running full inference: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(req: BatchComplaintRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    t0 = time.time()
    try:
        items = [c.model_dump() for c in req.complaints]
        preds = await asyncio.to_thread(engine.predict_full_batch, items)
        dt_ms = (time.time() - t0) * 1000.0
        return {
            "total_processed": len(preds),
            "predictions": preds,
            "processing_time_ms": round(dt_ms, 2)
        }
    except Exception as e:
        log.error("Error running batch inference: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/override/priority", tags=["Administration"])
def apply_override(req: OverrideRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    try:
        log.info("Administrative override recorded for complaint %s by %s: %s -> %s",
                 req.complaint_id, req.officer_name, req.original_priority, req.new_priority)
        return {
            "status": "OVERRIDE_RECORDED",
            "complaint_id": req.complaint_id,
            "previous_priority": req.original_priority,
            "assigned_priority": req.new_priority,
            "officer_name": req.officer_name,
            "justification": req.justification,
            "audit_trail_recorded": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# SPA Static Frontend Mount (Serves Built React Application)
# ---------------------------------------------------------------------------
if (FRONTEND_DIST / "index.html").exists():
    log.info("Mounting built React frontend from %s", FRONTEND_DIST)
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        # Serve exact file if exists (e.g. vite.svg, favicon)
        target = FRONTEND_DIST / full_path
        if target.is_file():
            return FileResponse(target)
        # Fallback to SPA index.html for client-side routing
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)

