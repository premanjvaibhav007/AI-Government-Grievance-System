# Comparative Methodology Analysis & Architecture Adaptation Report

## Research Project
**AI-Based Government Grievance Classification and Intelligent Priority Prediction System**

---

### 1. Executive Summary & Comparative Matrix

This document provides a systematic analysis comparing the reference repository (`civic-complaint-priority-management-system`) against our extended, research-grade implementation. The reference system demonstrated a basic proof-of-concept pipeline using sentence embeddings, a lightweight logistic regression classifier, and an LLM-based zero-shot prompt. Our implementation adapts and elevates this methodology into a rigorous, reproducible, multilingual ML/NLP system with formal NLI cross-encoders, multi-kernel CNNs, fine-tuned transformer architectures, hybrid ensembles, transparent multi-factor priority scoring, and a production full-stack application.

| Dimension | Reference Repository Implementation | Our Research Implementation | Scientific Justification |
|---|---|---|---|
| **Text Preprocessing** | Basic string lowercasing; short descriptors (average 2.2 words) used in isolation; no handling of sparse tokens. | Unicode NFC normalization; zero-width striping; composite text synthesis (`complaint_type + ": " + descriptor`); strict preservation of negation/hazard cues. | Short complaint descriptors (e.g. "pothole") lack semantic context. Composite synthesis creates rich, discriminative representations without data leakage. |
| **Category Classification** | Scikit-learn Logistic Regression trained on frozen 384-dim `all-MiniLM-L6-v2` embeddings (14 NYC agencies). | Comprehensive multi-paradigm benchmark: (1) TF-IDF + Logistic Regression, (2) TF-IDF + Linear SVM (calibrated), (3) 1D-CNN (multi-kernel: 3, 4, 5), (4) DistilBERT & Bangla-BERT fine-tuning, (5) Hybrid soft ensemble & confidence fallback. | Establishes statistical baselines; empirically tests whether deep contextual fine-tuning outperforms lexical n-gram baselines across distinct languages. |
| **Urgency / Severity Prediction** | Ad-hoc single-prompt call to Groq LLM API (`llama-3.1-8b-instant`) returning unstructured strings without entailment scoring. | Zero-shot Cross-Encoder Natural Language Inference (NLI): hypothesis templates evaluated via premise-hypothesis entailment logits normalized across High, Medium, and Low candidates. | Eliminates closed API dependencies; provides deterministic, mathematically bounded entailment scores and transparent hypothesis tracking. |
| **Candidate Hypotheses Formulation** | No hypothesis templates; prompt asked LLM: *"Rate priority as P1, P2, or P3"*. Conflated priority and urgency into a single prompt. | Structured civic hypotheses: (1) Immediate threat to life/safety, (2) Serious infrastructure disruption, (3) Routine public service issue. Language-specific templates for English and Bangla. | Grounded in formal NLI (Multi-NLI/XNLI) framework where entailment directly corresponds to semantic semantic alignment. |
| **Urgency Ground Truth & Validation** | Conflated urgency with category frequency and resolution time; no ground truth validation. | Strict bifurcation: (1) BanglaPSG serves as **Gold Standard** human-annotated severity ground truth, (2) NYC 311 serves as an operational proxy baseline. Separately evaluated and reported. | Prevents research falsification. Acknowledges that proxy labels cannot substitute for genuine expert annotations. |
| **Priority Scoring Calculation** | Heuristic formula: `0.70 * severity + 0.30 * density` using hardcoded borough numbers. | Weighted multi-factor composite engine: `Priority = (0.70 * Urgency) + (0.30 * Spatial Density)`. Dynamic SLA mapping (P1: 4h, P2: 48h, P3: 120h), confidence thresholding, and administrative override audit trail. | Decouples semantic severity from operational routing. Enforces human-in-the-loop review whenever NLI margin &lt; 0.15 or confidence &lt; 45%. |
| **Evaluation Methodology** | No cross-validation, no macro-F1, no test split isolation, no confusion matrices. | Stratified 70/15/15 train/val/test splits; evaluation strictly on untouched test sets; full reporting of Macro-F1, Weighted-F1, Macro-Precision, Macro-Recall, and confusion matrix heatmaps. | Eliminates test leakage; adheres strictly to NLP research benchmark standards. |
| **Software Architecture** | Flask backend with direct SQLite calls; monolithic static HTML frontend. | Modern decoupled 3-tier enterprise architecture: Python FastAPI ML microservice + Java Spring Boot (Spring Security, JWT, JPA) + MySQL 8.0 + React.js SPA. | Scalable, auditable enterprise government IT architecture with strict separation of AI inference, business logic, and presentation. |

---

### 2. Adaptation Details: NLI-Based Urgency Engine

#### 2.1 The Reference Method
In the reference repository, `priority_classifier.py` relied on an external Groq API key:
```python
# Reference repo snippet:
completion = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": f"Classify priority: {complaint}"}]
)
```
This approach suffered from three critical flaws:
1. Non-reproducible outputs due to LLM sampling temperature and API changes.
2. Failure to compute formal entailment probabilities across competing hypotheses.
3. Total failure on non-English / low-resource municipal grievance languages.

#### 2.2 Our Adapted Zero-Shot Cross-Encoder NLI Engine
We reformulated urgency prediction as a true **Natural Language Inference** task.
Given premise complaint text $T$ and hypothesis set $H = \{H_{\text{High}}, H_{\text{Medium}}, H_{\text{Low}}\}$, we evaluate:
$$\mathcal{E}_i = \text{softmax}_{k \in \{\text{High, Med, Low}\}} \left[ \max_{h \in H_k} \text{Logit}_{\text{entailment}}(T, h) \right]$$

1. **High Urgency Candidate Hypothesis:**
   - English: *"This complaint describes an immediate threat to public safety or human life."*
   - Bangla: *"এই অভিযোগটি জননিরাপত্তার জন্য একটি তাৎক্ষণিক হুমকি বা জরুরি অবস্থা বর্ণনা করে।"*
2. **Medium Urgency Candidate Hypothesis:**
   - English: *"This complaint describes a serious infrastructure problem requiring prompt attention."*
   - Bangla: *"এই অভিযোগটি একটি গুরুতর সমস্যা বর্ণনা করে যা দ্রুত সমাধান করা দরকার।"*
3. **Low Urgency Candidate Hypothesis:**
   - English: *"This complaint describes a routine public service issue that can be handled through normal scheduling."*
   - Bangla: *"এই অভিযোগটি একটি সাধারণ বা দৈনন্দিন সমস্যা যা স্বাভাবিক সময়সূচিতে সমাধান করা যায়।"*

---

### 3. Priority Scoring & Administrative Governance

Our priority engine adopts the core weighting established in municipal operations:
$$\text{Score}_{\text{composite}} = (0.70 \times S_{\text{urgency}}) + (0.30 \times S_{\text{density}})$$
Where:
- $S_{\text{urgency}} \in \{3.0 (\text{High}), 2.0 (\text{Medium}), 1.0 (\text{Low})\}$
- $S_{\text{density}} \in \{3.0 (\text{Dense Metro}), 2.0 (\text{Urban Core}), 1.0 (\text{Suburban/Rural})\}$

**Operational Triage Thresholds:**
- **P1 (Immediate Review / Rapid Dispatch):** $\text{Score} \ge 2.5$ &rarr; Target SLA: 4 Hours.
- **P2 (Expedited Operational Routing):** $1.5 \le \text{Score} < 2.5$ &rarr; Target SLA: 48 Hours.
- **P3 (Standard Routine Queue):** $\text{Score} < 1.5$ &rarr; Target SLA: 120 Hours.

**Human Override Audit Trail:**
In accordance with ethical AI governance standards, AI predictions are explicitly classified as advisory triage scores. Municipal officers are empowered to override priority rankings with mandatory written justification, recorded immutably in `complaint_status_history`.

