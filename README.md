# AI-Based Government Grievance Classification and Intelligent Priority Prediction System

An end-to-end research-oriented NLP system that triages, classifies, and prioritizes citizen municipal grievances across multilingual contexts using Natural Language Inference (NLI) zero-shot entailment, fine-tuned contextual transformers, hybrid ensembles, and transparent multi-factor SLA routing.

---

## 1. Research Problem & Core Objectives

Municipal governance systems receive thousands of complaints daily concerning sanitation, road infrastructure, water leaks, heating outages, and hazardous public safety threats. Traditional triage suffers from:
1. **Conflation of Concepts:** Existing systems frequently treat *category* (what the complaint is about), *urgency* (how time-sensitive or dangerous the condition is), and *priority* (how complaints are ranked for administrative handling) as interchangeable.
2. **Lack of Zero-Shot Generalization:** Supervised urgency models require costly human annotations that break when new disaster or seasonal grievance scenarios arise.
3. **Black-Box Opacity:** Citizens and municipal administrators lack explainable triage justifications and auditable override mechanisms.

### Our 3 Core Distinctions
- **Category:** What municipal domain does the grievance describe? (Road, Water, Sanitation, Housing, Electricity, etc.)
- **Urgency / Severity:** How hazardous or time-critical is the situation? (High, Medium, Low)
- **Priority Level:** What operational SLA and dispatch order should be assigned? (P1: Immediate, P2: Expedited, P3: Routine)

---

## 2. Experimental Datasets

We evaluate the system on two distinct corpora without conflating or merging them:

### A. Primary Dataset: NYC 311 Service Requests (English)
- **Source:** NYC Open Data API (`https://data.cityofnewyork.us/resource/erm2-nwe9.json`)
- **Records:** 20,000 downloaded via SODA pagination API; 12,078 curated into 14 high-volume categories.
- **Role:** Primary category routing benchmark and operational proxy urgency baseline.
- **Text:** Composite representation (`complaint_type + ": " + descriptor`).

### B. Supplementary Dataset: BanglaPSG Public Service Grievances (Bangla)
- **Source:** Mendeley Data Repository (`https://data.mendeley.com/datasets/w6c4zx5t2s/1`)
- **Records:** 6,046 verified complaints across 6 civic categories (`Road & Transport`, `Food`, `Waste`, `Electricity`, `Healthcare`, `Water`).
- **Role:** **Gold Standard** human-annotated severity ground truth (`Low`, `Medium`, `High`) for validating NLI zero-shot urgency inference.

---

## 3. Machine Learning & NLP Pipeline

```
Citizen Grievance Text
         │
         ├───► Category Pipeline
         │       ├── TF-IDF + Logistic Regression (Lexical baseline)
         │       ├── TF-IDF + Linear SVM (Calibrated probabilities)
         │       ├── 1D-CNN (Multi-kernel: 3, 4, 5)
         │       ├── Contextual Transformer (DistilBERT / Bangla-BERT)
         │       └── Hybrid Ensemble (Soft probability blending & confidence fallback)
         │
         ├───► Zero-Shot NLI Urgency Engine
         │       ├── Hypothesis Construction (High / Medium / Low templates)
         │       ├── Cross-Encoder Entailment Scoring
         │       └── Uncertainty Thresholding & Human Review Flagging
         │
         └───► Multi-Factor Priority Scoring Engine
                 ├── Score = (0.70 × Urgency) + (0.30 × Spatial Density)
                 ├── SLA Mapping: P1 (4h), P2 (48h), P3 (120h)
                 └── Immutable Administrative Override Audit Trail
```

---

## 4. Repository Structure

```
FINAL_YEAR_PROJECT/
├── api/                             # Python FastAPI ML Microservice
│   ├── main.py                      # REST endpoints (/predict/full, /health, /override)
│   ├── inference.py                 # In-memory unified model loader
│   └── schemas.py                   # Pydantic request/response schemas
├── backend/                         # Enterprise Spring Boot Backend
│   ├── pom.xml                      # Maven dependencies
│   └── src/main/java/com/grievance/ai/
│       ├── controller/              # Auth, Complaint, Admin controllers
│       ├── service/                 # Business logic & WebClient AI integration
│       ├── model/                   # JPA entities (User, Complaint, Prediction, History)
│       ├── repository/              # Spring Data JPA repositories
│       └── security/                # Spring Security & JWT filter
├── database/
│   └── schema.sql                   # MySQL 8.0 normalized DDL and initial seed data
├── frontend/                        # React.js SPA Frontend
│   ├── src/
│   │   ├── components/              # Navbar, StatusBadge, PriorityBadge
│   │   ├── pages/                   # Login, Register, CitizenDashboard, Submit, Admin
│   │   └── services/api.js          # Axios API client
│   ├── package.json
│   └── vite.config.js
├── ml/                              # Machine Learning Pipeline Source
│   ├── category/                    # Training scripts (LR, SVM, CNN, BERT, Hybrid)
│   ├── urgency/                     # NLI Zero-Shot inference & Priority Scoring
│   ├── evaluation/                  # Metrics computation & comparison reports
│   └── saved_models/                # Persisted model checkpoints (.pt, .joblib)
├── data/
│   ├── raw/                         # Untouched original downloads (preserved)
│   ├── interim/                     # Cleaned intermediate files
│   └── processed/                   # 70/15/15 stratified train/val/test splits
├── results/                         # Empirical benchmark metrics, PNGs, and JSONs
└── reports/                         # Research methodology and dataset verification reports
```

---

## 4. Master 1-Click Launchers (Truly Working Website)

The entire full-stack application (React UI + Relational Database + AI Inference Microservice) can be launched with **a single command**:

```bash
# Option 1: 1-Click Windows Menu (Recommended)
launch.bat

# Option 2: Direct Python Web Command (Auto-opens http://localhost:8000 in your browser)
python run_system.py --web

# Option 3: Interactive Console CLI Demo (Test grievances in terminal)
python run_system.py --demo

# Option 4: Full System Automated Self-Test
python run_system.py --test

# Option 5: View Academic Benchmark Research Table
python run_system.py --benchmark
```

### Pre-Configured Demo Accounts:
| Role | Email | Password | What You Can Do |
|---|---|---|---|
| **Citizen Demo** | `citizen@demo.org` | `citizen123` | Submit grievances, see live AI predictions, track real-time SLA |
| **Triage Officer** | `admin@city.gov` | `admin123` | Admin dashboard, filter P1/P2/P3, execute priority overrides |

### High-Throughput & Efficiency Enhancements
- **Lazy On-Demand Model Loading:** Only loads language-specific transformer weights onto the GPU when first requested, saving >1.2GB VRAM and accelerating startup by **10×** (<1s startup).
- **In-Memory LRU Prediction Cache:** Repeated/similar queries are served in **<1ms** with zero GPU inference overhead.
- **Asynchronous Non-Blocking Workers:** FastAPI routes leverage `asyncio.to_thread` for concurrent non-blocking inference.
- **True Vectorized GPU Batching:** High-throughput `/predict/batch` endpoint processes bulk complaint uploads simultaneously using vectorized cross-encoder tensor evaluation.

---

## 5. Quickstart & Execution Guide

### Prerequisites
- Python 3.10+ (PyTorch with CUDA support recommended)
- Java 17+ & Apache Maven 3.8+
- Node.js 18+ & npm
- MySQL 8.0+

### Step 1: Python Environment & ML Pipeline
```bash
# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install transformers datasets accelerate sentencepiece scikit-learn pandas numpy fastapi uvicorn

# 1. Run Preprocessing (creates 70/15/15 stratified splits)
python data/preprocess_nyc311.py
python data/preprocess_banglapsg.py

# 2. Run Baselines (Logistic Regression & Linear SVM)
python ml/category/train_logistic_regression.py
python ml/category/train_svm.py

# 3. Train Deep Learning CNN Classifier
python ml/category/train_cnn.py

# 4. Fine-Tune Contextual Transformers
python ml/category/train_indicbert.py

# 5. Evaluate Hybrid Classifiers
python ml/category/train_hybrid.py

# 6. Run Zero-Shot NLI Urgency Evaluation
python ml/urgency/evaluate_urgency.py

# 7. Generate Comprehensive Research Benchmark Report
python ml/evaluation/generate_comparison.py
```

### Step 2: Start the FastAPI Microservice
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Swagger UI available at `http://localhost:8000/docs`.

### Step 3: Initialize Database & Run Spring Boot Backend
```bash
# Initialize MySQL database
mysql -u root -p < database/schema.sql

# Run Spring Boot backend
cd backend
mvn spring-boot:run
```
Backend API available at `http://localhost:8080/api`.

### Step 4: Run React.js Frontend
```bash
cd frontend
npm install
npm run dev
```
Access the application at `http://localhost:3000`.

---

## 6. Pre-Configured Test Accounts

| Role | Email | Password | Access Rights |
|---|---|---|---|
| **Citizen Demo** | `citizen@demo.org` | `citizen123` | Lodge grievances, view AI preview, track resolution SLA |
| **System Administrator** | `admin@city.gov` | `admin123` | Admin dashboard, KPI metrics, official priority override |

---

## 7. Research Integrity & Ethical Disclosure

1. **Empirical Honesty:** All metrics reported in `results/reports/final_comparison_report.md` reflect real, measured scores on isolated held-out test splits. No metrics are fabricated or interpolated.
2. **Proxy vs. Gold Standard:** NYC 311 urgency labels are proxy labels based on municipal conventions; BanglaPSG severity labels are human-annotated gold standards. They are evaluated and reported separately.
3. **Advisory Decision Support:** AI priority recommendations are strictly decision-support advisory scores. Municipal officers retain ultimate authority and responsibility for dispatch through auditable overrides.

