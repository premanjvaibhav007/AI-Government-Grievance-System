"""
run_system.py
=============
Master Unified Runner for the AI-Based Government Grievance Classification
and Intelligent Priority Prediction System.

Commands:
    python run_system.py --demo         # Interactive CLI Triage Assistant
    python run_system.py --api          # Start FastAPI Microservice (port 8000)
    python run_system.py --benchmark    # Display empirical ML benchmark table
    python run_system.py --test         # Run end-to-end self-test
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ANSI Color formatting
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"


def print_banner():
    banner = f"""
{CYAN}{BOLD}========================================================================{RESET}
{CYAN}{BOLD}   AI-Based Government Grievance Classification & Priority Triage System{RESET}
{CYAN}   Deep Learning | Contextual Transformers | Zero-Shot NLI | Rule Engine{RESET}
{CYAN}{BOLD}========================================================================{RESET}
"""
    print(banner)


def run_benchmark():
    summary_path = ROOT / "results" / "reports" / "final_comparison_summary.json"
    if not summary_path.exists():
        print(f"{RED}Error: Benchmark summary not found at {summary_path}{RESET}")
        return

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n{BOLD}Empirical Research Benchmark Results (Held-Out Test Splits){RESET}\n")
    print(f"{'Dataset':<18} | {'Task':<22} | {'Model':<38} | {'Test Acc':<8} | {'Test F1':<8}")
    print("-" * 105)
    for row in data:
        ds = row.get("Dataset", "")
        task = row.get("Task", "")
        model = row.get("Model", "")
        acc = row.get("Test Acc", "N/A")
        f1 = row.get("Test Macro-F1", "N/A")
        print(f"{ds:<18} | {task:<22} | {model:<38} | {acc:<8} | {f1:<8}")
    print("-" * 105)


def run_demo():
    print_banner()
    print(f"{YELLOW}Initializing Inference Engine (Lazy Loading Active)...{RESET}")
    from api.inference import GrievanceInferenceEngine

    t0 = time.time()
    engine = GrievanceInferenceEngine(preload_nli=False)
    print(f"{GREEN}[READY] Inference engine loaded in {(time.time() - t0)*1000:.1f}ms on {engine.device}{RESET}\n")

    samples = [
        ("Exploded high-pressure water main flooding apartment building basement", "Manhattan", "en"),
        ("Exposed 440V live electrical transformer sparking near school entrance", "Bronx", "en"),
        ("Pothole on neighborhood secondary road causing minor inconvenience", "Queens", "en"),
        ("পৌরসভার প্রধান পাইপ ফেটে রাস্তায় তীব্র জলজট সৃষ্টি হয়েছে", "Dhaka", "bn"),
        ("রাস্তার বাতিটি গত দুই দিন ধরে জ্বলছে না", "Chittagong", "bn")
    ]

    print(f"{BOLD}PRE-SET DEMONSTRATION EXAMPLES:{RESET}")
    for idx, (text, loc, lang) in enumerate(samples, 1):
        print(f"  [{idx}] ({lang.upper()}) \"{text}\" ({loc})")
    print("  [0] Enter custom complaint\n")

    try:
        choice = input(f"{BOLD}Select an option [0-5] (default 1): {RESET}").strip()
    except (EOFError, KeyboardInterrupt):
        choice = "1"

    if choice == "0":
        try:
            text = input(f"{BOLD}Enter complaint narrative: {RESET}").strip()
            loc = input(f"{BOLD}Enter location/borough (default Manhattan): {RESET}").strip() or "Manhattan"
            lang = input(f"{BOLD}Language ('en' or 'bn', default 'en'): {RESET}").strip().lower() or "en"
        except (EOFError, KeyboardInterrupt):
            text = samples[0][0]
            loc = samples[0][1]
            lang = samples[0][2]
    else:
        idx = int(choice) if choice in ["1", "2", "3", "4", "5"] else 1
        text, loc, lang = samples[idx - 1]

    print(f"\n{CYAN}Running AI Triage Pipeline...{RESET}")
    t_start = time.time()
    result = engine.predict_full(text, location=loc, language=lang)
    elapsed = (time.time() - t_start) * 1000.0

    cat = result["category"]
    urg = result["urgency"]
    prio = result["priority"]

    prio_color = RED if prio["priority_level"] == "P1" else (YELLOW if prio["priority_level"] == "P2" else GREEN)

    print(f"\n{BOLD}================ TRIAGE RESULT REPORT ================{RESET}")
    print(f"Complaint:    \"{text}\"")
    print(f"Location:     {loc} | Language: {lang}")
    print(f"Inference:    {elapsed:.1f}ms (Cached: {result.get('cached', False)})\n")

    print(f"{BOLD}1. CATEGORY CLASSIFICATION:{RESET}")
    print(f"   Predicted: {GREEN}{cat['predicted_category']}{RESET} (Confidence: {cat['confidence']:.2%})")
    print(f"   Model:     {cat['model_name']}\n")

    print(f"{BOLD}2. ZERO-SHOT NLI URGENCY ASSESSMENT:{RESET}")
    print(f"   Predicted: {prio_color}{urg['predicted_urgency']}{RESET} (Confidence: {urg['confidence']:.2%})")
    print(f"   Entailment Scores: High={urg['entailment_scores']['High']:.2f}, Med={urg['entailment_scores']['Medium']:.2f}, Low={urg['entailment_scores']['Low']:.2f}")
    print(f"   Hypothesis Entailed: \"{urg['selected_hypothesis']}\"")
    print(f"   Human Review Required?: {RED if urg['needs_human_review'] else GREEN}{urg['needs_human_review']}{RESET}\n")

    print(f"{BOLD}3. INTELLIGENT PRIORITY RECOMMENDATION:{RESET}")
    print(f"   Priority Level: {prio_color}{BOLD}{prio['priority_level']}{RESET} (Score: {prio['priority_score']:.2f}/3.0)")
    print(f"   Target SLA:     {BOLD}{prio['sla']['target_sla_hours']} hours{RESET} ({prio['sla']['handling_guidance']})")
    print(f"   Governance:     {prio['governance']['review_reason'] or 'Auto-approved for normal routing'}")
    print(f"{BOLD}======================================================{RESET}\n")


def run_web(open_browser: bool = True):
    import threading
    import webbrowser
    import uvicorn

    print_banner()
    print(f"{GREEN}{BOLD}Launching Full-Stack Government Grievance AI Web Application...{RESET}")
    print(f"{CYAN}Web Portal URL:       {BOLD}http://localhost:8000{RESET}")
    print(f"{CYAN}Interactive API Docs: {BOLD}http://localhost:8000/docs{RESET}\n")
    print(f"{YELLOW}Demo Accounts Pre-Configured:{RESET}")
    print(f"  * {BOLD}Citizen Demo:{RESET}   Email: {CYAN}citizen@demo.org{RESET}   | Password: {CYAN}citizen123{RESET}")
    print(f"  * {BOLD}Triage Officer:{RESET} Email: {CYAN}admin@city.gov{RESET}     | Password: {CYAN}admin123{RESET}\n")

    if open_browser:
        def _open():
            time.sleep(1.8)
            webbrowser.open("http://localhost:8000")
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)


def run_api():
    import uvicorn
    print_banner()
    print(f"{GREEN}Starting FastAPI Microservice on http://0.0.0.0:8000 ...{RESET}")
    print(f"{CYAN}API Documentation: http://localhost:8000/docs{RESET}\n")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)


def run_test():
    print(f"{CYAN}Running Self-Test Suite...{RESET}")
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        # 1. Health
        h = client.get("/health").json()
        assert h["status"] == "HEALTHY", "Health check failed"
        print(f"{GREEN}[PASS] Health check verified{RESET}")

        # 2. Prediction
        res = client.post("/predict/full", json={
            "complaint_text": "Dangerous sinkhole opening in roadway",
            "location": "Brooklyn",
            "language": "en"
        })
        assert res.status_code == 200, f"Predict failed: {res.text}"
        data = res.json()
        assert "priority" in data, "Priority missing"
        print(f"{GREEN}[PASS] Full prediction pipeline verified: {data['priority']['priority_level']} ({data['priority']['sla']['target_sla_hours']}h SLA){RESET}")

        # 3. Batch
        b_res = client.post("/predict/batch", json={
            "complaints": [
                {"complaint_text": "Water leakage in pipe", "location": "Manhattan", "language": "en"},
                {"complaint_text": "রাস্তার আলো নষ্ট", "location": "Dhaka", "language": "bn"}
            ]
        })
        assert b_res.status_code == 200, "Batch failed"
        b_data = b_res.json()
        assert b_data["total_processed"] == 2, "Batch count mismatch"
        print(f"{GREEN}[PASS] Multilingual batch pipeline verified ({b_data['processing_time_ms']} ms){RESET}")

    print(f"\n{GREEN}{BOLD}ALL SELF-TESTS PASSED SUCCESSFULLY!{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Government Grievance AI Management System")
    parser.add_argument("--web", action="store_true", help="Launch full-stack web application (browser + backend + AI)")
    parser.add_argument("--demo", action="store_true", help="Launch interactive CLI triage demo")
    parser.add_argument("--api", action="store_true", help="Launch FastAPI server on port 8000")
    parser.add_argument("--benchmark", action="store_true", help="Display benchmark metrics summary")
    parser.add_argument("--test", action="store_true", help="Execute automated test suite")

    args = parser.parse_args()

    if args.web:
        run_web(open_browser=True)
    elif args.demo:
        run_demo()
    elif args.api:
        run_web(open_browser=False)
    elif args.benchmark:
        run_benchmark()
    elif args.test:
        run_test()
    else:
        # Default to web app
        run_web(open_browser=True)

