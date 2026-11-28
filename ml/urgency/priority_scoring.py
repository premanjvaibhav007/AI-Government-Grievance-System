"""
ml/urgency/priority_scoring.py
==============================
Intelligent Priority Scoring Engine.

Separates:
  1. Category (What is the grievance about?)
  2. Urgency/Severity (How serious or time-sensitive is the issue?)
  3. Priority Level (Administrative routing ranking: P1, P2, P3)

Priority Formulation (adapted from reference repository methodology):
  priority_score = (0.70 * urgency_score) + (0.30 * location_density_score)

Where:
  Urgency Scores:
    - High Urgency   = 3.0
    - Medium Urgency = 2.0
    - Low Urgency    = 1.0

  Location Density Scores (NYC Boroughs / Grievance Zones):
    - High Density / Critical Zone (e.g., Manhattan, Dense Urban Hubs) = 3.0
    - Medium Density (e.g., Brooklyn, Queens, Bronx)                   = 2.0
    - Low Density / Suburban (e.g., Staten Island, Rural/Low Density)   = 1.0

  Priority Thresholds:
    - P1 (Immediate Emergency / Critical Attention): score >= 2.5
    - P2 (Expedited Operational Routing):            1.5 <= score < 2.5
    - P3 (Standard Routine Schedule):                score < 1.5

Administrative Override Support:
- Full traceability: records original model scores, overriding officer, timestamp, and justification reason.
- Clear disclaimer: AI-generated priority scores are operational triage recommendations, not legally binding determinations.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Default Operational Weights
URGENCY_WEIGHT = 0.70
DENSITY_WEIGHT = 0.30

URGENCY_SCORES = {
    "HIGH": 3.0,
    "MEDIUM": 2.0,
    "LOW": 1.0
}

# Population & Service Request Density Mapping
LOCATION_DENSITY_SCORES = {
    "MANHATTAN": 3.0,
    "BROOKLYN": 2.0,
    "QUEENS": 2.0,
    "BRONX": 2.0,
    "STATEN ISLAND": 1.0,
    "DHAKA": 3.0,
    "CHITTAGONG": 2.5,
    "SYLHET": 2.0,
    "RAJSHAHI": 2.0,
    "KHULNA": 2.0,
    "BARISAL": 1.5,
    "RANGPUR": 1.5,
    "MYMENSINGH": 1.5,
    "UNSPECIFIED": 1.5
}


class PriorityScoringEngine:
    def __init__(
        self,
        urgency_weight: float = URGENCY_WEIGHT,
        density_weight: float = DENSITY_WEIGHT,
        p1_threshold: float = 2.5,
        p2_threshold: float = 1.5
    ):
        self.urgency_weight = urgency_weight
        self.density_weight = density_weight
        self.p1_threshold = p1_threshold
        self.p2_threshold = p2_threshold

    def compute_priority(
        self,
        predicted_urgency: str,
        location: Optional[str] = None,
        urgency_confidence: float = 1.0,
        needs_human_review: bool = False
    ) -> Dict:
        """
        Calculate composite priority score and assign P1, P2, or P3.
        """
        u_key = str(predicted_urgency).strip().upper()
        u_score = URGENCY_SCORES.get(u_key, 2.0)

        loc_key = str(location).strip().upper() if location else "UNSPECIFIED"
        loc_score = LOCATION_DENSITY_SCORES.get(loc_key, 1.5)

        # Composite priority formula
        raw_score = (self.urgency_weight * u_score) + (self.density_weight * loc_score)
        priority_score = round(raw_score, 3)

        if priority_score >= self.p1_threshold:
            priority_level = "P1"
            handling = "Immediate Review (Dispatch within 2-4 hours)"
            target_sla_hours = 4
        elif priority_score >= self.p2_threshold:
            priority_level = "P2"
            handling = "Expedited Review (Inspection within 24-48 hours)"
            target_sla_hours = 48
        else:
            priority_level = "P3"
            handling = "Normal Queue (Standard resolution schedule)"
            target_sla_hours = 120

        # Auto-recommend administrative verification if NLI was uncertain
        review_required = bool(needs_human_review or urgency_confidence < 0.45 or (priority_level == "P1" and urgency_confidence < 0.60))

        return {
            "priority_level": priority_level,
            "priority_score": priority_score,
            "components": {
                "urgency_factor": {
                    "level": predicted_urgency,
                    "score": u_score,
                    "weight": self.urgency_weight,
                    "contribution": round(self.urgency_weight * u_score, 3)
                },
                "location_density_factor": {
                    "location": location or "Unspecified",
                    "score": loc_score,
                    "weight": self.density_weight,
                    "contribution": round(self.density_weight * loc_score, 3)
                }
            },
            "sla": {
                "handling_guidance": handling,
                "target_sla_hours": target_sla_hours
            },
            "governance": {
                "needs_human_review": review_required,
                "review_reason": "Low NLI urgency confidence" if urgency_confidence < 0.45 else ("P1 requires officer confirmation" if priority_level == "P1" else "None"),
                "is_administrative_override": False,
                "disclaimer": "AI triage recommendation for prioritization only; not a legally binding administrative determination."
            },
            # Top-level convenience aliases
            "handling_guidance": handling,
            "target_sla_hours": target_sla_hours,
            "needs_human_review": review_required,
            "disclaimer": "AI triage recommendation for prioritization only; not a legally binding administrative determination."
        }

    def apply_human_override(
        self,
        original_prediction: Dict,
        new_priority_level: str,
        officer_name: str,
        justification: str
    ) -> Dict:
        """
        Record a legally compliant officer override of the AI-predicted priority.
        """
        valid_levels = ["P1", "P2", "P3"]
        if new_priority_level.upper() not in valid_levels:
            raise ValueError(f"Invalid priority level {new_priority_level}. Must be one of {valid_levels}")

        overridden = original_prediction.copy()
        overridden["priority_level"] = new_priority_level.upper()
        overridden["governance"]["is_administrative_override"] = True
        overridden["governance"]["override_details"] = {
            "officer_name": officer_name,
            "previous_level": original_prediction["priority_level"],
            "new_level": new_priority_level.upper(),
            "justification": justification,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        return overridden


def run_priority_simulation():
    engine = PriorityScoringEngine()
    test_cases = [
        {"desc": "Exploded water main flooding basement", "urgency": "High", "loc": "Manhattan", "conf": 0.92, "uncertain": False},
        {"desc": "Broken streetlight on quiet suburban lane", "urgency": "Low", "loc": "Staten Island", "conf": 0.88, "uncertain": False},
        {"desc": "Exposed live electrical cable near school", "urgency": "High", "loc": "Bronx", "conf": 0.78, "uncertain": False},
        {"desc": "Pothole on secondary road", "urgency": "Medium", "loc": "Queens", "conf": 0.65, "uncertain": False},
        {"desc": "Suspicious odor near apartment", "urgency": "Medium", "loc": "Brooklyn", "conf": 0.41, "uncertain": True},
    ]

    print("\n" + "=" * 65)
    print("INTELLIGENT PRIORITY SCORING SIMULATION")
    print("=" * 65)

    results = []
    for case in test_cases:
        res = engine.compute_priority(
            case["urgency"],
            location=case["loc"],
            urgency_confidence=case["conf"],
            needs_human_review=case["uncertain"]
        )
        print(f"\nComplaint: '{case['desc']}'")
        print(f"  Location: {case['loc']} | Urgency: {case['urgency']} (conf: {case['conf']})")
        print(f"  -> Score: {res['priority_score']:.2f} => Priority: {res['priority_level']}")
        print(f"  Handling: {res['sla']['handling_guidance']}")
        print(f"  Review Required: {res['governance']['needs_human_review']} ({res['governance']['review_reason']})")
        results.append({"case": case, "result": res})

    out_path = Path("results/priority/priority_simulation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Simulation saved to {out_path}")


if __name__ == "__main__":
    run_priority_simulation()

