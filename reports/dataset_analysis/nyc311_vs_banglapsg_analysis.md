# Dataset Analysis & Comparative Experimental Rationale: NYC 311 vs. BanglaPSG

## Research Project
**AI-Based Government Grievance Classification and Intelligent Priority Prediction System**

---

### 1. Introduction & Research Dataset Overview

A central methodological requirement of this research is the rigorous handling of two distinct civic grievance corpora:
1. **Primary Dataset:** NYC 311 Municipal Service Requests (English, United States)
2. **Supplementary Dataset:** BanglaPSG Public Service Grievance Dataset (Bangla, Bangladesh)

These two datasets originate from fundamentally different socio-linguistic contexts, municipal administrative structures, and annotation paradigms. Under no circumstances are the datasets merged or conflated.

---

### 2. Empirical Dataset Profile & Characteristics

| Dimension | NYC 311 Service Requests | BanglaPSG Grievance Dataset |
|---|---|---|
| **Data Source** | NYC Open Data SODA API (`erm2-nwe9`) | Mendeley Data Repository (w6c4zx5t2s/1) |
| **Language** | English (en) | Bangla (bn) |
| **Total Downloaded / Inspected** | 20,000 raw API records (12,078 in curated study set) | 6,105 raw records (6,046 after deduplication) |
| **Target Task 1 (Category)** | 14 Municipal Complaint Types (Illegal Parking, Heat/Hot Water, Noise, Plumbing, etc.) | 6 Public Service Sectors (Road & Transport, Food, Waste, Electricity, Healthcare, Water) |
| **Target Task 2 (Urgency/Severity)** | **Proxy Labels** (derived from operational urgency conventions) | **Gold Standard** (human-annotated Low, Medium, High severity) |
| **Text Characteristics** | Short administrative strings, composite text synthesis required (`type + descriptor`) | Rich narrative citizen complaints in natural Bengali script |
| **Class Distribution** | Skewed: Illegal Parking (27.7%), Heat/Hot Water (14.2%), Noise (12.0%) | Balanced: Each of 6 categories accounts for ~16.5% of samples |
| **Missingness** | `closed_date` (47.1% null), `resolution_description` (20.6% null) | 0% null in text, category, or severity columns |

---

### 3. Why NYC 311 is the Primary Category Dataset

1. **Operational Scale & Real-World Density:** NYC 311 represents the world's largest, most heavily utilized municipal service request system, handling over 3 million inquiries annually across 14 municipal agencies.
2. **Granular Civic Taxonomy:** With 14 distinct curated categories representing diverse physical infrastructure (potholes, water leaks, traffic lights) and public safety issues (noise, parking obstructions), it serves as the benchmark for multi-class agency routing.
3. **Limitation & Research Honesty:** NYC 311 **does not provide native human-annotated urgency or severity labels**. Claiming that resolution time or agency response speed equates to genuine urgency is scientifically invalid, as resolution speed is heavily confounded by agency staffing and backlog. Therefore, NYC 311 urgency labels are explicitly designated as **Proxy Labels** for baseline verification only.

---

### 4. Why BanglaPSG is the Supplementary Severity Dataset (Gold Standard)

1. **Human-Annotated Ground Truth:** BanglaPSG was curated through formal academic annotation by domain experts who evaluated each complaint for its genuine real-world severity (`Low`, `Medium`, `High`).
2. **Gold Standard for NLI Validation:** Because the severity labels are genuine human annotations, BanglaPSG serves as the **ground truth benchmark** for validating our Natural Language Inference (NLI) zero-shot entailment engine.
3. **Multilingual NLP Evaluation:** Bangla is an Indic language written in the Bengali-Assamese script (U+0980–U+09FF) with complex morphology. Evaluating our architecture on BanglaPSG demonstrates true cross-lingual and cross-institutional generalization without data leakage.

---

### 5. Architectural Separation of Tasks

To maintain research integrity:
- **Category Classification** is evaluated on its own task metrics (Accuracy, Macro-F1 across 14 NYC classes and 6 BanglaPSG classes).
- **Urgency / Severity Prediction** is evaluated separately on 3-class metrics (Accuracy, Macro-F1, High-urgency recall).
- **Category metrics are never reported as urgency metrics.**
- **Test splits (15% stratified) are isolated prior to any feature extraction or model fitting.**

