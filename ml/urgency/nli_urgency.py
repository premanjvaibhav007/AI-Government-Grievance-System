"""
ml/urgency/nli_urgency.py
=========================
Natural Language Inference (NLI) Based Zero-Shot Urgency Prediction Engine.

Adapts the entailment-based urgency prediction methodology:
  Given complaint text T and candidate hypotheses {H_high, H_med, H_low},
  the NLI model evaluates the premise-hypothesis pairs (T, H_i) and extracts
  the ENTAILMENT logit / probability.

Features:
- Structured hypothesis templates for civic emergencies and municipal services.
- Softmax normalization over entailment scores across candidates.
- Threshold-based uncertainty detection (flagging ambiguous cases for human administrative review).
- Multilingual support:
    * English (NYC 311): cross-encoder/nli-deberta-v3-small or facebook/bart-large-mnli
    * Bangla (BanglaPSG): symanto/xlm-roberta-base-snli-mnli-anli-xnli or joeddav/xlm-roberta-large-xnli
- Returns: predicted_urgency, entailment_scores, confidence, selected_hypothesis, needs_human_review.
"""

import json
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

log = logging.getLogger(__name__)

# Canonical Hypothesis Sets
ENGLISH_HYPOTHESES = {
    "High": [
        "This complaint describes an immediate threat to public safety or human life.",
        "This complaint reports a dangerous emergency requiring urgent rapid response.",
        "This complaint describes a severe hazard that could cause immediate harm or property damage."
    ],
    "Medium": [
        "This complaint describes a serious infrastructure problem requiring prompt attention.",
        "This complaint reports a significant public service disruption that affects the community.",
        "This complaint requires scheduled maintenance to prevent worsening conditions."
    ],
    "Low": [
        "This complaint describes a routine public service issue that can be handled through normal scheduling.",
        "This complaint describes a minor cosmetic or convenience issue with no immediate safety risk.",
        "This complaint reports a low-priority informational matter."
    ]
}

# Bangla Hypotheses for BanglaPSG
BANGLA_HYPOTHESES = {
    "High": [
        "এই অভিযোগটি জননিরাপত্তার জন্য একটি তাৎক্ষণিক হুমকি বা জরুরি অবস্থা বর্ণনা করে।",
        "এই সমস্যাটি অত্যন্ত বিপজ্জনক এবং তাৎক্ষণিক পদক্ষেপ প্রয়োজন।"
    ],
    "Medium": [
        "এই অভিযোগটি একটি গুরুতর সমস্যা বর্ণনা করে যা দ্রুত সমাধান করা দরকার।",
        "এই সমস্যাটি জনসাধারণের স্বাভাবিক জীবনযাত্রাকে ব্যাহত করছে।"
    ],
    "Low": [
        "এই অভিযোগটি একটি সাধারণ বা দৈনন্দিন সমস্যা যা স্বাভাবিক সময়সূচিতে সমাধান করা যায়।",
        "এই সমস্যাটিতে কোন তাৎক্ষণিক বিপদ বা ঝুঁকি নেই।"
    ]
}


class NLIUrgencyPredictor:
    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        language: str = "en",
        uncertainty_margin: float = 0.15,
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.language = language.lower()
        self.uncertainty_margin = uncertainty_margin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        log.info("Initializing NLI Urgency Predictor: %s on %s (lang=%s)", model_name, self.device, self.language)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Identify entailment index in model config
        id2label = getattr(self.model.config, "id2label", {})
        label2id = {str(v).lower(): k for k, v in id2label.items()}

        if "entailment" in label2id:
            self.entailment_idx = label2id["entailment"]
        elif 1 in id2label and "entail" in str(id2label[1]).lower():
            self.entailment_idx = 1
        elif 2 in id2label and "entail" in str(id2label[2]).lower():
            self.entailment_idx = 2
        else:
            # Fallback for standard 3-class NLI: [contradiction, neutral, entailment] or [contradiction, entailment]
            self.entailment_idx = self.model.config.num_labels - 1

        self.hypotheses = BANGLA_HYPOTHESES if self.language in ["bn", "bangla"] else ENGLISH_HYPOTHESES
        log.info("NLI Entailment Logit Index: %d", self.entailment_idx)

    def predict_single(self, text: str) -> Dict:
        """
        Evaluate candidate hypotheses against a single complaint text.
        Computes entailment scores and returns urgency prediction.
        """
        candidate_labels = ["High", "Medium", "Low"]
        flat_pairs = []
        pair_metadata = []

        for label in candidate_labels:
            for hyp in self.hypotheses[label]:
                flat_pairs.append((text, hyp))
                pair_metadata.append({"label": label, "hypothesis": hyp})

        # Batch encode
        features = self.tokenizer(
            [p[0] for p in flat_pairs],
            [p[1] for p in flat_pairs],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**features)
            logits = outputs.logits

            if self.model.config.num_labels == 1:
                # Regression cross-encoder
                scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            else:
                probs = F.softmax(logits, dim=-1)
                scores = probs[:, self.entailment_idx].cpu().numpy()

        # Aggregate max entailment score per urgency class
        class_scores = {"High": 0.0, "Medium": 0.0, "Low": 0.0}
        best_hypothesis = {}

        for meta, score in zip(pair_metadata, scores):
            lbl = meta["label"]
            if score > class_scores[lbl]:
                class_scores[lbl] = float(score)
                best_hypothesis[lbl] = meta["hypothesis"]

        # Normalize entailment scores across High, Medium, Low using softmax
        raw_vals = np.array([class_scores["High"], class_scores["Medium"], class_scores["Low"]])
        exp_vals = np.exp(raw_vals - np.max(raw_vals))
        norm_probs = exp_vals / np.sum(exp_vals)

        normalized_scores = {
            "High": float(norm_probs[0]),
            "Medium": float(norm_probs[1]),
            "Low": float(norm_probs[2])
        }

        # Predict top class
        predicted_urgency = max(normalized_scores, key=normalized_scores.get)
        confidence = normalized_scores[predicted_urgency]

        # Uncertainty detection: if gap between top 2 is small, flag for human review
        sorted_scores = sorted(normalized_scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]
        needs_human_review = bool(margin < self.uncertainty_margin or confidence < 0.40)

        return {
            "predicted_urgency": predicted_urgency,
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
            "needs_human_review": needs_human_review,
            "entailment_scores": {k: round(v, 4) for k, v in normalized_scores.items()},
            "raw_scores": {k: round(v, 4) for k, v in class_scores.items()},
            "selected_hypothesis": best_hypothesis.get(predicted_urgency, ""),
            "rationale": f"NLI entailed '{best_hypothesis.get(predicted_urgency, '')}' with confidence {confidence:.2f}"
        }

    def predict_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict]:
        """
        True vectorized batch inference over multiple complaint texts simultaneously.
        Batches premise-hypothesis pairs through GPU tensor operations for high throughput.
        """
        if not texts:
            return []

        candidate_labels = ["High", "Medium", "Low"]
        results = []

        # Process in chunks of complaint texts
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            all_pairs = []
            pair_indices = []  # tracks (text_idx_in_chunk, label, hypothesis)

            for t_idx, text in enumerate(chunk):
                for label in candidate_labels:
                    for hyp in self.hypotheses[label]:
                        all_pairs.append((text, hyp))
                        pair_indices.append((t_idx, label, hyp))

            # Batch encode all pairs together
            features = self.tokenizer(
                [p[0] for p in all_pairs],
                [p[1] for p in all_pairs],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**features)
                logits = outputs.logits

                if self.model.config.num_labels == 1:
                    scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                else:
                    probs = F.softmax(logits, dim=-1)
                    scores = probs[:, self.entailment_idx].cpu().numpy()

            # Aggregate scores per text in this batch
            for t_idx, text in enumerate(chunk):
                class_scores = {"High": 0.0, "Medium": 0.0, "Low": 0.0}
                best_hyp = {}

                for (pair_t_idx, lbl, hyp), score in zip(pair_indices, scores):
                    if pair_t_idx == t_idx:
                        if score > class_scores[lbl]:
                            class_scores[lbl] = float(score)
                            best_hyp[lbl] = hyp

                # Softmax normalization
                raw_vals = np.array([class_scores["High"], class_scores["Medium"], class_scores["Low"]])
                exp_vals = np.exp(raw_vals - np.max(raw_vals))
                norm_probs = exp_vals / np.sum(exp_vals)

                normalized_scores = {
                    "High": float(norm_probs[0]),
                    "Medium": float(norm_probs[1]),
                    "Low": float(norm_probs[2])
                }

                predicted_urgency = max(normalized_scores, key=normalized_scores.get)
                confidence = normalized_scores[predicted_urgency]

                sorted_scores = sorted(normalized_scores.values(), reverse=True)
                margin = sorted_scores[0] - sorted_scores[1]
                needs_human_review = bool(margin < self.uncertainty_margin or confidence < 0.40)

                results.append({
                    "predicted_urgency": predicted_urgency,
                    "confidence": round(confidence, 4),
                    "margin": round(margin, 4),
                    "needs_human_review": needs_human_review,
                    "entailment_scores": {k: round(v, 4) for k, v in normalized_scores.items()},
                    "raw_scores": {k: round(v, 4) for k, v in class_scores.items()},
                    "selected_hypothesis": best_hyp.get(predicted_urgency, ""),
                    "rationale": f"NLI entailed '{best_hyp.get(predicted_urgency, '')}' with confidence {confidence:.2f}"
                })

        return results

