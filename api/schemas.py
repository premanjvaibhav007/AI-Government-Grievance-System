"""
api/schemas.py
==============
Pydantic schemas for the Grievance Classification and Priority Prediction API.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ComplaintRequest(BaseModel):
    complaint_text: str = Field(..., description="Citizens complaint narrative / grievance text")
    location: Optional[str] = Field("Unspecified", description="Borough or City/Zone name for spatial density scoring")
    language: Optional[str] = Field("en", description="'en' for NYC 311 English, 'bn' for Bangla")


class CategoryPrediction(BaseModel):
    predicted_category: str
    confidence: float
    model_name: str
    all_probabilities: Optional[Dict[str, float]] = None


class UrgencyPrediction(BaseModel):
    predicted_urgency: str
    confidence: float
    entailment_scores: Dict[str, float]
    selected_hypothesis: str
    needs_human_review: bool
    rationale: str


class SlaInfo(BaseModel):
    handling_guidance: str
    target_sla_hours: int


class GovernanceInfo(BaseModel):
    needs_human_review: bool
    review_reason: Optional[str] = None
    is_administrative_override: bool = False
    disclaimer: str


class PriorityPrediction(BaseModel):
    priority_level: str
    priority_score: float
    components: Dict
    sla: Optional[SlaInfo] = None
    governance: Optional[GovernanceInfo] = None
    # Flat convenience aliases
    handling_guidance: Optional[str] = None
    target_sla_hours: Optional[int] = None
    needs_human_review: Optional[bool] = None
    disclaimer: Optional[str] = None


class FullPredictionResponse(BaseModel):
    complaint_text: str
    location: str
    language: str
    category: CategoryPrediction
    urgency: UrgencyPrediction
    priority: PriorityPrediction
    model_version: str
    cached: Optional[bool] = False
    timestamp: str


class OverrideRequest(BaseModel):
    complaint_id: str
    original_priority: str
    new_priority: str
    officer_name: str
    justification: str


class BatchComplaintRequest(BaseModel):
    complaints: List[ComplaintRequest] = Field(..., description="List of complaints for batch classification")


class BatchPredictionResponse(BaseModel):
    total_processed: int
    predictions: List[FullPredictionResponse]
    processing_time_ms: float

