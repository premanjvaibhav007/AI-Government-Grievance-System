"""
api/inference.py
================
Unified inference engine for the FastAPI grievance management service.
Loads ML models once on startup into memory.
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import torch

from ml.urgency.nli_urgency import NLIUrgencyPredictor
from ml.urgency.priority_scoring import PriorityScoringEngine

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "ml" / "saved_models"
DATA_DIR  = ROOT / "data" / "processed"


class GrievanceInferenceEngine:
    def __init__(self, preload_nli: bool = False):
        log.info("Initializing Grievance Inference Engine...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Thread locks for thread-safe lazy model loading
        self._lock = threading.Lock()
        self._nli_en: Optional[NLIUrgencyPredictor] = None
        self._nli_bn: Optional[NLIUrgencyPredictor] = None

        # Prediction cache (in-memory LRU)
        self._cache: Dict[str, Dict] = {}
        self._cache_max_size = 500

        # Load label maps
        self.nyc_category_map = self._load_json(DATA_DIR / "nyc311" / "category_label_map.json")
        self.bangla_category_map = self._load_json(DATA_DIR / "banglapsg" / "category_label_map.json")

        # Load traditional models (fast, lightweight joblib loads in ~5ms)
        self.nyc_lr_tfidf = self._load_joblib(MODEL_DIR / "nyc311__category__LR__tfidf.joblib")
        self.nyc_lr_model = self._load_joblib(MODEL_DIR / "nyc311__category__LR__model.joblib")

        self.bangla_lr_tfidf = self._load_joblib(MODEL_DIR / "banglapsg__category__LR__tfidf.joblib")
        self.bangla_lr_model = self._load_joblib(MODEL_DIR / "banglapsg__category__LR__model.joblib")

        # Initialize priority scoring engine (instant rule engine)
        self.priority_engine = PriorityScoringEngine()

        if preload_nli:
            self._get_nli("en")
            self._get_nli("bn")

        log.info("Grievance Inference Engine successfully initialized on %s (lazy NLI loading active)", self.device)

    def _get_nli(self, language: str) -> NLIUrgencyPredictor:
        """Thread-safe on-demand loader for NLI models to conserve GPU VRAM."""
        is_bangla = language.lower() in ["bn", "bangla"]
        with self._lock:
            if is_bangla:
                if self._nli_bn is None:
                    log.info("Lazy-loading Bangla NLI Urgency Model (XLM-RoBERTa) onto %s...", self.device)
                    self._nli_bn = NLIUrgencyPredictor(
                        model_name="symanto/xlm-roberta-base-snli-mnli-anli-xnli",
                        language="bn",
                        device=self.device
                    )
                return self._nli_bn
            else:
                if self._nli_en is None:
                    log.info("Lazy-loading English NLI Urgency Model (DeBERTa-v3) onto %s...", self.device)
                    self._nli_en = NLIUrgencyPredictor(
                        model_name="cross-encoder/nli-deberta-v3-small",
                        language="en",
                        device=self.device
                    )
                return self._nli_en

    def _load_json(self, path: Path) -> Dict:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _load_joblib(self, path: Path):
        if path.exists():
            return joblib.load(path)
        log.warning("Model file not found: %s", path)
        return None

    def predict_category(self, text: str, language: str = "en") -> Dict:
        is_bangla = language.lower() in ["bn", "bangla"]
        tfidf = self.bangla_lr_tfidf if is_bangla else self.nyc_lr_tfidf
        model = self.bangla_lr_model if is_bangla else self.nyc_lr_model
        lmap  = self.bangla_category_map if is_bangla else self.nyc_category_map
        model_name = "TF-IDF + LR (BanglaPSG)" if is_bangla else "TF-IDF + LR (NYC 311)"

        if not tfidf or not model:
            return {"predicted_category": "General Grievance", "confidence": 0.5, "model_name": "Fallback"}

        X = tfidf.transform([text])
        probs = model.predict_proba(X)[0]
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])

        pred_label = lmap.get(str(pred_idx), f"Category_{pred_idx}")

        all_probs = {}
        for idx, p in enumerate(probs):
            lbl = lmap.get(str(idx), f"Class_{idx}")
            all_probs[lbl] = round(float(p), 4)

        return {
            "predicted_category": pred_label,
            "confidence": round(conf, 4),
            "model_name": model_name,
            "all_probabilities": all_probs
        }

    def predict_urgency(self, text: str, language: str = "en") -> Dict:
        nli = self._get_nli(language)
        return nli.predict_single(text)

    def predict_full(self, text: str, location: Optional[str] = None, language: str = "en") -> Dict:
        cache_key = f"{language}::{location or ''}::{text.strip().lower()}"
        if cache_key in self._cache:
            res = dict(self._cache[cache_key])
            res["cached"] = True
            return res

        # 1. Category
        cat_res = self.predict_category(text, language=language)

        # 2. Urgency
        urg_res = self.predict_urgency(text, language=language)

        # 3. Priority
        prio_res = self.priority_engine.compute_priority(
            predicted_urgency=urg_res["predicted_urgency"],
            location=location,
            urgency_confidence=urg_res["confidence"],
            needs_human_review=urg_res["needs_human_review"]
        )

        output = {
            "complaint_text": text,
            "location": location or "Unspecified",
            "language": language,
            "category": cat_res,
            "urgency": urg_res,
            "priority": prio_res,
            "model_version": "v1.1.0-optimized",
            "cached": False,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }

        # Cache management
        if len(self._cache) >= self._cache_max_size:
            # Drop oldest key
            first_key = next(iter(self._cache))
            del self._cache[first_key]
        self._cache[cache_key] = output

        return output

    def predict_full_batch(self, items: List[Dict]) -> List[Dict]:
        """
        Efficient batch processing for batch complaints triage.
        items: list of dicts with keys: complaint_text, location (optional), language (optional)
        """
        results = []
        for item in items:
            t = item.get("complaint_text", "")
            loc = item.get("location")
            lang = item.get("language", "en")
            results.append(self.predict_full(t, location=loc, language=lang))
        return results

