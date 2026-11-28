"""
api/web_api.py
==============
Lightweight, zero-configuration Relational Web API for Government Grievance Management.
Provides authentication, complaint CRUD, real-time AI triage integration,
and administrative priority overrides using an embedded SQLite database.

Enables the entire web application to work out-of-the-box with zero external dependencies.
"""

import hashlib
import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "grievances.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

JWT_SECRET = "grievance_ai_secret_token_key_2026_x89"
JWT_ALGORITHM = "HS256"

router = APIRouter(prefix="/api", tags=["Web Portal"])


# ---------------------------------------------------------------------------
# Database Utilities
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(f"salt_{password}_2026".encode("utf-8")).hexdigest()


def create_jwt(user_id: int, email: str, role: str, name: str) -> str:
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "name": name,
        "exp": int(time.time()) + 86400 * 7  # 7 days
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict:
    if not authorization:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authorization header missing")
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token format")
    token = parts[1]
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {
            "id": int(payload["sub"]),
            "email": payload["email"],
            "role": payload["role"],
            "name": payload.get("name", "User")
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired, please log in again")
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session token")


# ---------------------------------------------------------------------------
# Schema Definitions
# ---------------------------------------------------------------------------
class RegisterDto(BaseModel):
    name: str = Field(..., min_length=2)
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=4)


class LoginDto(BaseModel):
    email: str
    password: str


class SubmitComplaintDto(BaseModel):
    complaintText: str = Field(..., min_length=5)
    location: Optional[str] = "Manhattan"
    language: Optional[str] = "en"


class OverrideDto(BaseModel):
    newPriority: str
    newStatus: str = "ASSIGNED"
    departmentId: Optional[int] = None
    remarks: Optional[str] = "Administrative review by triage officer."


# ---------------------------------------------------------------------------
# Database Initialization & Seeding
# ---------------------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    cursor.execute("PRAGMA journal_mode = WAL;")
    cursor.execute("PRAGMA synchronous = NORMAL;")

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'ROLE_CITIZEN',
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS departments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        code TEXT UNIQUE NOT NULL,
        description TEXT
    );

    CREATE TABLE IF NOT EXISTS complaints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        complaint_text TEXT NOT NULL,
        location TEXT NOT NULL,
        language TEXT NOT NULL DEFAULT 'en',
        status TEXT NOT NULL DEFAULT 'PENDING',
        department_id INTEGER,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (department_id) REFERENCES departments(id)
    );

    CREATE TABLE IF NOT EXISTS complaint_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        complaint_id INTEGER UNIQUE NOT NULL,
        predicted_category TEXT NOT NULL,
        category_confidence REAL NOT NULL,
        predicted_urgency TEXT NOT NULL,
        urgency_confidence REAL NOT NULL,
        priority_level TEXT NOT NULL,
        priority_score REAL NOT NULL,
        handling_guidance TEXT,
        target_sla_hours INTEGER,
        needs_human_review INTEGER DEFAULT 0,
        nli_scores TEXT,
        is_overridden INTEGER DEFAULT 0,
        override_remarks TEXT,
        override_by TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (complaint_id) REFERENCES complaints(id)
    );

    CREATE TABLE IF NOT EXISTS status_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        complaint_id INTEGER NOT NULL,
        from_status TEXT,
        to_status TEXT NOT NULL,
        changed_by TEXT NOT NULL,
        remarks TEXT,
        changed_at TEXT NOT NULL,
        FOREIGN KEY (complaint_id) REFERENCES complaints(id)
    );

    CREATE INDEX IF NOT EXISTS idx_complaints_user ON complaints(user_id);
    CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);
    CREATE INDEX IF NOT EXISTS idx_complaint_preds_priority ON complaint_predictions(priority_level);
    CREATE INDEX IF NOT EXISTS idx_complaint_preds_complaint ON complaint_predictions(complaint_id);
    """)

    # Seed Departments if empty
    cursor.execute("SELECT COUNT(*) FROM departments")
    if cursor.fetchone()[0] == 0:
        depts = [
            ("Department of Environmental Protection", "DEP", "Water mains, sewer, water leaks, hazardous emissions"),
            ("Department of Transportation", "DOT", "Potholes, street conditions, traffic signals, street lighting"),
            ("Department of Sanitation", "DSNY", "Refuse collection, dirty conditions, illegal dumping"),
            ("Department of Housing Preservation & Development", "HPD", "Heat/hot water outages, unsanitary residential conditions"),
            ("Police Department", "NYPD", "Illegal parking, blocked driveways, residential noise, public disturbances"),
            ("City Municipal Corporation", "CMC", "Civil infrastructure, local municipal grievances")
        ]
        cursor.executemany("INSERT INTO departments (name, code, description) VALUES (?, ?, ?)", depts)

    # Seed Users if empty
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        now = datetime.now(timezone.utc).isoformat()
        admin_pass = hash_password("admin123")
        citizen_pass = hash_password("citizen123")

        cursor.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            ("Municipal Triage Officer", "admin@city.gov", admin_pass, "ROLE_ADMIN", now)
        )
        cursor.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            ("Demo Citizen", "citizen@demo.org", citizen_pass, "ROLE_CITIZEN", now)
        )

    # Seed initial complaints if empty
    cursor.execute("SELECT COUNT(*) FROM complaints")
    if cursor.fetchone()[0] == 0:
        now = datetime.now(timezone.utc).isoformat()
        seed_complaints = [
            {
                "text": "Burst high-pressure water pipe flooding apartment basement and electrical junction box",
                "loc": "Manhattan",
                "lang": "en",
                "dept_id": 1,
                "cat": "Water Maintenance",
                "urg": "High",
                "prio": "P1",
                "score": 3.0,
                "sla": 4,
                "guide": "Immediate Review (Dispatch within 2-4 hours)",
                "review": 1,
                "status": "IN_PROGRESS"
            },
            {
                "text": "Exposed high-voltage electrical cable sparking outside public elementary school",
                "loc": "Bronx",
                "lang": "en",
                "dept_id": 2,
                "cat": "Street Light Condition",
                "urg": "High",
                "prio": "P1",
                "score": 2.7,
                "sla": 4,
                "guide": "Immediate Review (Dispatch within 2-4 hours)",
                "review": 0,
                "status": "ASSIGNED"
            },
            {
                "text": "Large deep pothole on avenue causing vehicle tire damage and severe traffic congestion",
                "loc": "Queens",
                "lang": "en",
                "dept_id": 2,
                "cat": "Street Condition",
                "urg": "Medium",
                "prio": "P2",
                "score": 2.0,
                "sla": 24,
                "guide": "Expedited Review (Inspection within 24-48 hours)",
                "review": 0,
                "status": "PENDING"
            },
            {
                "text": "রাস্তার বৈদ্যুতিক তার ছিঁড়ে পড়ে আছে, যে কোনো মুহূর্তে মারাত্মক দুর্ঘটনা ঘটতে পারে।",
                "loc": "Dhaka",
                "lang": "bn",
                "dept_id": 6,
                "cat": "Electricity",
                "urg": "High",
                "prio": "P1",
                "score": 3.0,
                "sla": 4,
                "guide": "Immediate Review (Dispatch within 2-4 hours)",
                "review": 1,
                "status": "ASSIGNED"
            },
            {
                "text": "Commercial van parked across residential dropped curb blocking garage access",
                "loc": "Staten Island",
                "lang": "en",
                "dept_id": 5,
                "cat": "Blocked Driveway",
                "urg": "Low",
                "prio": "P3",
                "score": 1.0,
                "sla": 72,
                "guide": "Normal Queue (Standard resolution schedule)",
                "review": 0,
                "status": "RESOLVED"
            }
        ]

        for s in seed_complaints:
            cursor.execute(
                "INSERT INTO complaints (user_id, complaint_text, location, language, status, department_id, created_at, updated_at) VALUES (2, ?, ?, ?, ?, ?, ?, ?)",
                (s["text"], s["loc"], s["lang"], s["status"], s["dept_id"], now, now)
            )
            cid = cursor.lastrowid
            nli_json = json.dumps({"High": 0.85, "Medium": 0.10, "Low": 0.05} if s["urg"] == "High" else {"High": 0.10, "Medium": 0.70, "Low": 0.20})
            cursor.execute(
                """INSERT INTO complaint_predictions 
                (complaint_id, predicted_category, category_confidence, predicted_urgency, urgency_confidence, 
                 priority_level, priority_score, handling_guidance, target_sla_hours, needs_human_review, nli_scores, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (cid, s["cat"], 0.95, s["urg"], 0.88, s["prio"], s["score"], s["guide"], s["sla"], s["review"], nli_json, now)
            )

    conn.commit()
    conn.close()
    log.info("Relational database initialized & seeded successfully at %s", DB_PATH)


# Helper: format row into ComplaintResponseDto matching frontend expectations
def format_complaint(c_row, p_row=None, u_row=None, d_row=None) -> Dict:
    c_dict = dict(c_row)
    p_dict = dict(p_row) if p_row else {}
    u_dict = dict(u_row) if u_row else {}
    d_dict = dict(d_row) if d_row else {}

    return {
        "id": c_dict["id"],
        "userId": c_dict["user_id"],
        "citizenName": u_dict.get("name", "Citizen"),
        "complaintText": c_dict["complaint_text"],
        "location": c_dict["location"],
        "language": c_dict.get("language", "en"),
        "status": c_dict["status"],
        "departmentName": d_dict.get("name", "General Municipal Authority"),
        "departmentCode": d_dict.get("code", "GMA"),
        "createdAt": c_dict["created_at"],
        "updatedAt": c_dict["updated_at"],
        # Prediction Fields
        "category": p_dict.get("predicted_category", "General"),
        "urgency": p_dict.get("predicted_urgency", "Medium"),
        "priority": p_dict.get("priority_level", "P2"),
        "confidence": p_dict.get("category_confidence", 0.50),
        "priorityScore": p_dict.get("priority_score", 2.0),
        "handlingGuidance": p_dict.get("handling_guidance", "Standard handling queue"),
        "targetSlaHours": p_dict.get("target_sla_hours", 48),
        "needsHumanReview": bool(p_dict.get("needs_human_review", 0)),
        "nliScores": p_dict.get("nli_scores", "{}"),
        "isOverridden": bool(p_dict.get("is_overridden", 0)),
        "overrideRemarks": p_dict.get("override_remarks"),
        "overrideBy": p_dict.get("override_by")
    }


def map_category_to_department(category: str, location: str, db: sqlite3.Connection) -> int:
    cat = category.lower()
    loc = location.lower()
    cursor = db.cursor()

    if any(k in loc for k in ["dhaka", "chittagong", "bangladesh"]):
        cursor.execute("SELECT id FROM departments WHERE code = 'CMC'")
        r = cursor.fetchone()
        if r: return r[0]

    code = "DOT"
    if any(k in cat for k in ["water", "sewer", "leak", "plumb"]):
        code = "DEP"
    elif any(k in cat for k in ["sanit", "waste", "dirty", "garbage", "trash", "dump"]):
        code = "DSNY"
    elif any(k in cat for k in ["heat", "hot water", "unsanitary", "housing", "paint"]):
        code = "HPD"
    elif any(k in cat for k in ["park", "block", "driveway", "noise", "vehicle", "traffic"]):
        code = "NYPD"

    cursor.execute("SELECT id FROM departments WHERE code = ?", (code,))
    row = cursor.fetchone()
    return row[0] if row else 1


# ---------------------------------------------------------------------------
# API Routes: Authentication
# ---------------------------------------------------------------------------
@router.post("/auth/login")
def login(req: LoginDto, db: sqlite3.Connection = Depends(get_db)):
    pass_hash = hash_password(req.password)
    cursor = db.cursor()
    cursor.execute("SELECT id, name, email, role, password_hash FROM users WHERE email = ?", (req.email,))
    user = cursor.fetchone()
    if not user or user["password_hash"] != pass_hash:
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_jwt(user["id"], user["email"], user["role"], user["name"])
    return {
        "token": token,
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "role": user["role"]
    }


@router.post("/auth/register")
def register(req: RegisterDto, db: sqlite3.Connection = Depends(get_db)):
    cursor = db.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (req.email,))
    if cursor.fetchone():
        raise HTTPException(status_code=400, detail="An account with this email already exists")

    pass_hash = hash_password(req.password)
    now = datetime.now(timezone.utc).isoformat()
    cursor.execute(
        "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?, ?, ?, 'ROLE_CITIZEN', ?)",
        (req.name, req.email, pass_hash, now)
    )
    db.commit()
    user_id = cursor.lastrowid
    token = create_jwt(user_id, req.email, "ROLE_CITIZEN", req.name)
    return {
        "token": token,
        "id": user_id,
        "name": req.name,
        "email": req.email,
        "role": "ROLE_CITIZEN"
    }


# ---------------------------------------------------------------------------
# API Routes: Complaints CRUD
# ---------------------------------------------------------------------------
@router.post("/complaints/submit")
def submit_complaint(
    req: SubmitComplaintDto,
    current_user: Dict = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db)
):
    from api.main import engine
    if not engine:
        raise HTTPException(status_code=503, detail="AI inference engine not initialized")

    # Run AI inference
    triage = engine.predict_full(req.complaintText, location=req.location, language=req.language)
    cat_pred = triage["category"]
    urg_pred = triage["urgency"]
    prio_pred = triage["priority"]

    dept_id = map_category_to_department(cat_pred["predicted_category"], req.location or "", db)
    now = datetime.now(timezone.utc).isoformat()

    cursor = db.cursor()
    cursor.execute(
        """INSERT INTO complaints 
        (user_id, complaint_text, location, language, status, department_id, created_at, updated_at) 
        VALUES (?, ?, ?, ?, 'PENDING', ?, ?, ?)""",
        (current_user["id"], req.complaintText, req.location or "Unspecified", req.language or "en", dept_id, now, now)
    )
    complaint_id = cursor.lastrowid

    cursor.execute(
        """INSERT INTO complaint_predictions
        (complaint_id, predicted_category, category_confidence, predicted_urgency, urgency_confidence,
         priority_level, priority_score, handling_guidance, target_sla_hours, needs_human_review,
         nli_scores, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            complaint_id,
            cat_pred["predicted_category"],
            cat_pred["confidence"],
            urg_pred["predicted_urgency"],
            urg_pred["confidence"],
            prio_pred["priority_level"],
            prio_pred["priority_score"],
            prio_pred["sla"]["handling_guidance"],
            prio_pred["sla"]["target_sla_hours"],
            1 if urg_pred["needs_human_review"] else 0,
            json.dumps(urg_pred["entailment_scores"]),
            now
        )
    )

    # Initial history log
    cursor.execute(
        """INSERT INTO status_history (complaint_id, from_status, to_status, changed_by, remarks, changed_at)
        VALUES (?, NULL, 'PENDING', ?, 'Grievance lodged via citizen portal with automated AI triage.', ?)""",
        (complaint_id, current_user["email"], now)
    )
    db.commit()

    # Retrieve freshly created complaint
    return get_complaint_by_id_internal(complaint_id, db)


@router.get("/complaints/my")
def get_my_complaints(
    current_user: Dict = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db)
):
    cursor = db.cursor()
    cursor.execute("""
        SELECT c.*, p.predicted_category, p.category_confidence, p.predicted_urgency, p.urgency_confidence,
               p.priority_level, p.priority_score, p.handling_guidance, p.target_sla_hours,
               p.needs_human_review, p.nli_scores, p.is_overridden, p.override_remarks, p.override_by,
               u.name as citizen_name, d.name as dept_name, d.code as dept_code
        FROM complaints c
        LEFT JOIN complaint_predictions p ON c.id = p.complaint_id
        LEFT JOIN users u ON c.user_id = u.id
        LEFT JOIN departments d ON c.department_id = d.id
        WHERE c.user_id = ?
        ORDER BY c.created_at DESC
    """, (current_user["id"],))

    rows = cursor.fetchall()
    results = []
    for r in rows:
        c_dict = dict(r)
        results.append({
            "id": c_dict["id"],
            "userId": c_dict["user_id"],
            "citizenName": c_dict.get("citizen_name", "Citizen"),
            "complaintText": c_dict["complaint_text"],
            "location": c_dict["location"],
            "language": c_dict.get("language", "en"),
            "status": c_dict["status"],
            "departmentName": c_dict.get("dept_name", "Municipal Authority"),
            "createdAt": c_dict["created_at"],
            "updatedAt": c_dict["updated_at"],
            "category": c_dict.get("predicted_category", "General"),
            "urgency": c_dict.get("predicted_urgency", "Medium"),
            "priority": c_dict.get("priority_level", "P2"),
            "confidence": c_dict.get("category_confidence", 0.50),
            "priorityScore": c_dict.get("priority_score", 2.0),
            "handlingGuidance": c_dict.get("handling_guidance", "Standard handling queue"),
            "targetSlaHours": c_dict.get("target_sla_hours", 48),
            "needsHumanReview": bool(c_dict.get("needs_human_review", 0)),
            "nliScores": c_dict.get("nli_scores", "{}"),
            "isOverridden": bool(c_dict.get("is_overridden", 0)),
            "overrideRemarks": c_dict.get("override_remarks")
        })
    return results


@router.get("/complaints/{complaint_id}")
def get_complaint_detail(complaint_id: int, db: sqlite3.Connection = Depends(get_db)):
    return get_complaint_by_id_internal(complaint_id, db)


def get_complaint_by_id_internal(complaint_id: int, db: sqlite3.Connection) -> Dict:
    cursor = db.cursor()
    cursor.execute("""
        SELECT c.*, p.predicted_category, p.category_confidence, p.predicted_urgency, p.urgency_confidence,
               p.priority_level, p.priority_score, p.handling_guidance, p.target_sla_hours,
               p.needs_human_review, p.nli_scores, p.is_overridden, p.override_remarks, p.override_by,
               u.name as citizen_name, d.name as dept_name, d.code as dept_code
        FROM complaints c
        LEFT JOIN complaint_predictions p ON c.id = p.complaint_id
        LEFT JOIN users u ON c.user_id = u.id
        LEFT JOIN departments d ON c.department_id = d.id
        WHERE c.id = ?
    """, (complaint_id,))
    row = cursor.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Complaint record not found")

    c_dict = dict(row)
    return {
        "id": c_dict["id"],
        "userId": c_dict["user_id"],
        "citizenName": c_dict.get("citizen_name", "Citizen"),
        "complaintText": c_dict["complaint_text"],
        "location": c_dict["location"],
        "language": c_dict.get("language", "en"),
        "status": c_dict["status"],
        "departmentName": c_dict.get("dept_name", "Municipal Authority"),
        "createdAt": c_dict["created_at"],
        "updatedAt": c_dict["updated_at"],
        "category": c_dict.get("predicted_category", "General"),
        "urgency": c_dict.get("predicted_urgency", "Medium"),
        "priority": c_dict.get("priority_level", "P2"),
        "confidence": c_dict.get("category_confidence", 0.50),
        "priorityScore": c_dict.get("priority_score", 2.0),
        "handlingGuidance": c_dict.get("handling_guidance", "Standard handling queue"),
        "targetSlaHours": c_dict.get("target_sla_hours", 48),
        "needsHumanReview": bool(c_dict.get("needs_human_review", 0)),
        "nliScores": c_dict.get("nli_scores", "{}"),
        "isOverridden": bool(c_dict.get("is_overridden", 0)),
        "overrideRemarks": c_dict.get("override_remarks"),
        "overrideBy": c_dict.get("override_by")
    }


# ---------------------------------------------------------------------------
# API Routes: Administration & Overrides
# ---------------------------------------------------------------------------
@router.get("/admin/complaints")
def get_admin_complaints(
    priority: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    current_user: Dict = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db)
):
    if current_user["role"] not in ["ROLE_ADMIN", "ROLE_OFFICER"]:
        raise HTTPException(status_code=403, detail="Administrative access required")

    query = """
        SELECT c.*, p.predicted_category, p.category_confidence, p.predicted_urgency, p.urgency_confidence,
               p.priority_level, p.priority_score, p.handling_guidance, p.target_sla_hours,
               p.needs_human_review, p.nli_scores, p.is_overridden, p.override_remarks, p.override_by,
               u.name as citizen_name, d.name as dept_name, d.code as dept_code
        FROM complaints c
        LEFT JOIN complaint_predictions p ON c.id = p.complaint_id
        LEFT JOIN users u ON c.user_id = u.id
        LEFT JOIN departments d ON c.department_id = d.id
        WHERE 1=1
    """
    params = []
    if priority and priority != "ALL":
        query += " AND p.priority_level = ?"
        params.append(priority)
    if status_filter and status_filter != "ALL":
        query += " AND c.status = ?"
        params.append(status_filter)

    query += " ORDER BY c.created_at DESC"
    cursor = db.cursor()
    cursor.execute(query, params)
    rows = cursor.fetchall()

    results = []
    for r in rows:
        c_dict = dict(r)
        results.append({
            "id": c_dict["id"],
            "userId": c_dict["user_id"],
            "citizenName": c_dict.get("citizen_name", "Citizen"),
            "complaintText": c_dict["complaint_text"],
            "location": c_dict["location"],
            "language": c_dict.get("language", "en"),
            "status": c_dict["status"],
            "departmentName": c_dict.get("dept_name", "Municipal Authority"),
            "createdAt": c_dict["created_at"],
            "updatedAt": c_dict["updated_at"],
            "category": c_dict.get("predicted_category", "General"),
            "urgency": c_dict.get("predicted_urgency", "Medium"),
            "priority": c_dict.get("priority_level", "P2"),
            "confidence": c_dict.get("category_confidence", 0.50),
            "priorityScore": c_dict.get("priority_score", 2.0),
            "handlingGuidance": c_dict.get("handling_guidance", "Standard handling queue"),
            "targetSlaHours": c_dict.get("target_sla_hours", 48),
            "needsHumanReview": bool(c_dict.get("needs_human_review", 0)),
            "nliScores": c_dict.get("nli_scores", "{}"),
            "isOverridden": bool(c_dict.get("is_overridden", 0)),
            "overrideRemarks": c_dict.get("override_remarks"),
            "overrideBy": c_dict.get("override_by")
        })
    return results


@router.get("/admin/stats")
def get_dashboard_stats(
    current_user: Dict = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db)
):
    if current_user["role"] not in ["ROLE_ADMIN", "ROLE_OFFICER"]:
        raise HTTPException(status_code=403, detail="Administrative access required")

    cursor = db.cursor()
    cursor.execute("SELECT COUNT(*) FROM complaints")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT predicted_category, COUNT(*) FROM complaint_predictions GROUP BY predicted_category")
    by_cat = {row[0]: row[1] for row in cursor.fetchall()}

    cursor.execute("SELECT predicted_urgency, COUNT(*) FROM complaint_predictions GROUP BY predicted_urgency")
    by_urg = {row[0]: row[1] for row in cursor.fetchall()}

    cursor.execute("SELECT priority_level, COUNT(*) FROM complaint_predictions GROUP BY priority_level")
    by_prio = {row[0]: row[1] for row in cursor.fetchall()}

    return {
        "total_complaints": total,
        "by_category": by_cat,
        "by_urgency": by_urg,
        "by_priority": by_prio
    }


@router.get("/admin/departments")
def get_departments(db: sqlite3.Connection = Depends(get_db)):
    cursor = db.cursor()
    cursor.execute("SELECT id, name, code, description FROM departments ORDER BY id ASC")
    rows = cursor.fetchall()
    return [dict(r) for r in rows]


@router.post("/admin/complaints/{complaint_id}/override")
def override_priority(
    complaint_id: int,
    req: OverrideDto,
    current_user: Dict = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db)
):
    if current_user["role"] not in ["ROLE_ADMIN", "ROLE_OFFICER"]:
        raise HTTPException(status_code=403, detail="Administrative authority required for overrides")

    cursor = db.cursor()
    cursor.execute("SELECT status, department_id FROM complaints WHERE id = ?", (complaint_id,))
    comp = cursor.fetchone()
    if not comp:
        raise HTTPException(status_code=404, detail="Complaint not found")

    old_status = comp["status"]
    now = datetime.now(timezone.utc).isoformat()

    # Update complaint status and department
    new_dept_id = req.departmentId or comp["department_id"]
    cursor.execute(
        "UPDATE complaints SET status = ?, department_id = ?, updated_at = ? WHERE id = ?",
        (req.newStatus, new_dept_id, now, complaint_id)
    )

    # Update prediction priority and audit remarks
    cursor.execute(
        """UPDATE complaint_predictions 
        SET priority_level = ?, is_overridden = 1, override_remarks = ?, override_by = ?, needs_human_review = 0
        WHERE complaint_id = ?""",
        (req.newPriority, req.remarks, current_user["email"], complaint_id)
    )

    # Insert status history entry
    cursor.execute(
        """INSERT INTO status_history (complaint_id, from_status, to_status, changed_by, remarks, changed_at)
        VALUES (?, ?, ?, ?, ?, ?)""",
        (complaint_id, old_status, req.newStatus, current_user["email"], req.remarks, now)
    )

    db.commit()
    log.info("Official override recorded for complaint #%d by %s: priority=%s, status=%s",
             complaint_id, current_user["email"], req.newPriority, req.newStatus)

    return get_complaint_by_id_internal(complaint_id, db)
