import sqlite3
import os
import json
import random
import string
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

import bcrypt
import uvicorn
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from jose import jwt, JWTError
from pydantic import BaseModel
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as pdf_canvas

try:
    from model import predict_risk
    print("ML model loaded OK")
except Exception as e:
    print("ML load error:", e)
    def predict_risk(features):
        return {"score": 0.5, "level": "MODERATE", "action": "ML model not loaded."}

BASE   = Path(__file__).resolve().parent
DB     = BASE / "app.db"
PDFS   = BASE / "pdfs"
PDFS.mkdir(exist_ok=True)

SECRET = "dementia-app-secret-2024"
ALGO   = "HS256"

app = FastAPI(title="Dementia Risk API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

bearer = HTTPBearer()


def db():
    c = sqlite3.connect(str(DB))
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init_db():
    d = db()
    d.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN('patient','doctor')),
        created_at TEXT DEFAULT(datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS doctor_codes(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doctor_id INTEGER REFERENCES users(id),
        code TEXT UNIQUE NOT NULL
    );
    CREATE TABLE IF NOT EXISTS patient_doctor(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER REFERENCES users(id),
        doctor_id  INTEGER REFERENCES users(id),
        linked_at  TEXT DEFAULT(datetime('now')),
        UNIQUE(patient_id, doctor_id)
    );
    CREATE TABLE IF NOT EXISTS risk_scores(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER REFERENCES users(id),
        score REAL NOT NULL,
        level TEXT NOT NULL,
        features TEXT,
        scored_at TEXT DEFAULT(datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS reminders(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER REFERENCES users(id),
        title TEXT NOT NULL,
        time TEXT NOT NULL,
        repeat TEXT DEFAULT 'daily',
        active INTEGER DEFAULT 1
    );
    """)
    d.commit()
    print("DB ready.")


def hash_pw(p):
    return bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()


def chk_pw(p, h):
    return bcrypt.checkpw(p.encode(), h.encode())


def make_token(uid, role, name):
    return jwt.encode(
        {"id": uid, "role": role, "name": name,
         "exp": datetime.utcnow() + timedelta(hours=10)},
        SECRET, ALGO
    )


def current_user(c: HTTPAuthorizationCredentials = Depends(bearer)):
    try:
        return jwt.decode(c.credentials, SECRET, algorithms=[ALGO])
    except JWTError:
        raise HTTPException(401, "Invalid or expired token")


def gen_code():
    digits  = "".join(random.choices(string.digits, k=4))
    letters = "".join(random.choices(string.ascii_uppercase, k=2))
    return "DR-" + digits + "-" + letters


class RegBody(BaseModel):
    name: str
    email: str
    password: str


class LoginBody(BaseModel):
    email: str
    password: str


class LinkBody(BaseModel):
    doctor_code: str


from typing import Optional

class SessionBody(BaseModel):
    avg_typing_speed:         Optional[float] = None
    mouse_touch_speed:        Optional[float] = None
    idle_ratio:               Optional[float] = None
    task_switch_rate:         Optional[float] = None
    response_latency_ms:      Optional[float] = None
    session_time_consistency: Optional[float] = None
    task_abandonment_rate:    Optional[float] = None
    repetitive_nav_count:     Optional[float] = None
    path_complexity_ratio:    Optional[float] = None
    longitudinal_drift_z:     Optional[float] = None

class ReminderBody(BaseModel):
    title: str
    time: str
    repeat: str = "daily"


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Dementia Risk API running"}


@app.post("/auth/register/patient", tags=["Auth"])
def reg_patient(b: RegBody):
    d = db()
    if d.execute("SELECT id FROM users WHERE email=?", (b.email,)).fetchone():
        raise HTTPException(400, "Email already registered")
    d.execute("INSERT INTO users(name,email,password,role)VALUES(?,?,?,?)",
              (b.name, b.email, hash_pw(b.password), "patient"))
    d.commit()
    return {"message": "Patient registered. Please log in."}


@app.post("/auth/register/doctor", tags=["Auth"])
def reg_doctor(b: RegBody):
    d = db()
    if d.execute("SELECT id FROM users WHERE email=?", (b.email,)).fetchone():
        raise HTTPException(400, "Email already registered")
    d.execute("INSERT INTO users(name,email,password,role)VALUES(?,?,?,?)",
              (b.name, b.email, hash_pw(b.password), "doctor"))
    d.commit()
    uid  = d.execute("SELECT id FROM users WHERE email=?", (b.email,)).fetchone()["id"]
    code = gen_code()
    d.execute("INSERT INTO doctor_codes(doctor_id,code)VALUES(?,?)", (uid, code))
    d.commit()
    return {"message": "Doctor registered.", "access_code": code}


@app.post("/auth/login", tags=["Auth"])
def login(b: LoginBody):
    d = db()
    u = d.execute("SELECT * FROM users WHERE email=?", (b.email,)).fetchone()
    if not u:
        raise HTTPException(401, "Email not found")
    if not chk_pw(b.password, u["password"]):
        raise HTTPException(401, "Wrong password")
    return {"token": make_token(u["id"], u["role"], u["name"]),
            "role": u["role"], "name": u["name"], "id": u["id"]}


@app.post("/patient/link-doctor", tags=["Patient"])
def link_doctor(b: LinkBody, u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    d   = db()
    row = d.execute("SELECT doctor_id FROM doctor_codes WHERE code=?",
                    (b.doctor_code.upper(),)).fetchone()
    if not row:
        raise HTTPException(404, "Doctor code not found")
    if d.execute("SELECT id FROM patient_doctor WHERE patient_id=? AND doctor_id=?",
                 (u["id"], row["doctor_id"])).fetchone():
        raise HTTPException(400, "Already linked")
    d.execute("INSERT INTO patient_doctor(patient_id,doctor_id)VALUES(?,?)",
              (u["id"], row["doctor_id"]))
    d.commit()
    doc = d.execute("SELECT name FROM users WHERE id=?",
                    (row["doctor_id"],)).fetchone()
    return {"message": "Linked to Dr. " + doc["name"]}


@app.get("/patient/my-doctors", tags=["Patient"])
def my_doctors(u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    rows = db().execute("""
        SELECT u.id, u.name, pd.linked_at
        FROM users u
        JOIN patient_doctor pd ON pd.doctor_id = u.id
        WHERE pd.patient_id = ?
    """, (u["id"],)).fetchall()
    return [dict(r) for r in rows]


@app.delete("/patient/unlink-doctor/{did}", tags=["Patient"])
def unlink(did: int, u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    d = db()
    d.execute("DELETE FROM patient_doctor WHERE patient_id=? AND doctor_id=?",
              (u["id"], did))
    d.commit()
    return {"message": "Doctor unlinked"}


@app.post("/patient/submit-session", tags=["Patient"])
def submit_session(b: SessionBody, u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    result = predict_risk(b.dict())
    d = db()
    d.execute(
        "INSERT INTO risk_scores(patient_id,score,level,features)VALUES(?,?,?,?)",
        (u["id"], result["score"], result["level"], json.dumps(b.dict()))
    )
    d.commit()
    return result


@app.get("/patient/my-scores", tags=["Patient"])
def my_scores(u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    rows = db().execute(
        "SELECT score, level, scored_at FROM risk_scores "
        "WHERE patient_id=? ORDER BY scored_at DESC LIMIT 30",
        (u["id"],)
    ).fetchall()
    return [dict(r) for r in rows]


@app.get("/patient/reminders", tags=["Patient"])
def get_reminders(u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    rows = db().execute(
        "SELECT * FROM reminders WHERE patient_id=? AND active=1",
        (u["id"],)
    ).fetchall()
    return [dict(r) for r in rows]


@app.post("/patient/reminders", tags=["Patient"])
def add_reminder(b: ReminderBody, u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    d = db()
    d.execute(
        "INSERT INTO reminders(patient_id,title,time,repeat)VALUES(?,?,?,?)",
        (u["id"], b.title, b.time, b.repeat)
    )
    d.commit()
    return {"message": "Reminder added"}


@app.delete("/patient/reminders/{rid}", tags=["Patient"])
def del_reminder(rid: int, u=Depends(current_user)):
    if u["role"] != "patient":
        raise HTTPException(403, "Patients only")
    d = db()
    d.execute(
        "UPDATE reminders SET active=0 WHERE id=? AND patient_id=?",
        (rid, u["id"])
    )
    d.commit()
    return {"message": "Reminder removed"}


@app.get("/doctor/my-code", tags=["Doctor"])
def my_code(u=Depends(current_user)):
    if u["role"] != "doctor":
        raise HTTPException(403, "Doctors only")
    row = db().execute(
        "SELECT code FROM doctor_codes WHERE doctor_id=?",
        (u["id"],)
    ).fetchone()
    return {"code": row["code"] if row else None}


@app.get("/doctor/patients", tags=["Doctor"])
def my_patients(u=Depends(current_user)):
    if u["role"] != "doctor":
        raise HTTPException(403, "Doctors only")
    rows = db().execute("""
        SELECT u.id, u.name, u.email, pd.linked_at,
          (SELECT score FROM risk_scores
           WHERE patient_id=u.id
           ORDER BY scored_at DESC LIMIT 1) as latest_score,
          (SELECT level FROM risk_scores
           WHERE patient_id=u.id
           ORDER BY scored_at DESC LIMIT 1) as latest_level,
          (SELECT scored_at FROM risk_scores
           WHERE patient_id=u.id
           ORDER BY scored_at DESC LIMIT 1) as last_active
        FROM users u
        JOIN patient_doctor pd ON pd.patient_id = u.id
        WHERE pd.doctor_id = ?
        ORDER BY latest_score DESC
    """, (u["id"],)).fetchall()
    return [dict(r) for r in rows]


@app.get("/doctor/patient/{pid}/history", tags=["Doctor"])
def patient_history(pid: int, u=Depends(current_user)):
    if u["role"] != "doctor":
        raise HTTPException(403, "Doctors only")
    d = db()
    if not d.execute(
        "SELECT id FROM patient_doctor WHERE doctor_id=? AND patient_id=?",
        (u["id"], pid)
    ).fetchone():
        raise HTTPException(404, "Patient not found")
    patient = d.execute(
        "SELECT name FROM users WHERE id=?", (pid,)
    ).fetchone()
    scores = d.execute(
        "SELECT score, level, scored_at FROM risk_scores "
        "WHERE patient_id=? ORDER BY scored_at DESC LIMIT 60",
        (pid,)
    ).fetchall()
    vals  = [s["score"] for s in scores]
    trend = "insufficient data"
    if len(vals) >= 14:
        diff  = sum(vals[:7]) / 7 - sum(vals[7:14]) / 7
        trend = "worsening" if diff > 0.05 else (
                "improving" if diff < -0.05 else "stable")
    return {"patient_name": patient["name"],
            "scores": [dict(s) for s in scores],
            "trend": trend}


@app.get("/doctor/patient/{pid}/report", tags=["Doctor"])
def download_report(pid: int, days: int = 30, u=Depends(current_user)):
    if u["role"] != "doctor":
        raise HTTPException(403, "Doctors only")
    d = db()
    if not d.execute(
        "SELECT id FROM patient_doctor WHERE doctor_id=? AND patient_id=?",
        (u["id"], pid)
    ).fetchone():
        raise HTTPException(404, "Patient not found")
    patient = d.execute(
        "SELECT name, email, created_at FROM users WHERE id=?", (pid,)
    ).fetchone()
    cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
    scores = d.execute(
        "SELECT score, level, scored_at FROM risk_scores "
        "WHERE patient_id=? AND scored_at>? ORDER BY scored_at DESC",
        (pid, cutoff)
    ).fetchall()
    pdf_path = PDFS / ("report_" + str(pid) + "_" +
                       datetime.utcnow().strftime("%Y%m%d") + ".pdf")
    _make_pdf(pdf_path, patient, scores, days, u["name"])
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename="report_" + patient["name"].replace(" ", "_") + ".pdf"
    )


def _make_pdf(path, patient, scores, days, doctor_name):
    c = pdf_canvas.Canvas(str(path), pagesize=A4)
    w, h = A4
    c.setFillColorRGB(0.13, 0.37, 0.71)
    c.rect(0, h - 80, w, 80, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(40, h - 45, "MindCare - Dementia Risk Report")
    c.setFont("Helvetica", 11)
    c.drawString(40, h - 65,
                 "Generated: " + datetime.utcnow().strftime("%d %b %Y") +
                 "  |  Dr. " + doctor_name)
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(40, h - 110, "Patient Information")
    c.setFont("Helvetica", 11)
    c.drawString(40, h - 130, "Name:  " + patient["name"])
    c.drawString(40, h - 148, "Email: " + patient["email"])
    c.drawString(40, h - 166, "Period: Last " + str(days) + " days")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(40, h - 200, "Summary")
    c.setFont("Helvetica", 11)
    if scores:
        avg    = sum(s["score"] for s in scores) / len(scores)
        latest = scores[0]
        c.drawString(40, h - 220, "Sessions: " + str(len(scores)))
        c.drawString(40, h - 238, "Average score: " + str(round(avg, 3)))
        c.drawString(40, h - 256,
                     "Latest: " + str(latest["score"]) +
                     "  (" + latest["level"] + ")")
    else:
        c.drawString(40, h - 220, "No sessions in this period.")
    y = h - 300
    c.setFont("Helvetica-Bold", 10)
    c.drawString(40,  y, "Date")
    c.drawString(180, y, "Score")
    c.drawString(280, y, "Level")
    y -= 5
    c.line(40, y, 400, y)
    y -= 15
    c.setFont("Helvetica", 10)
    clr = {"LOW": (0.1,0.6,0.1), "MODERATE": (0.8,0.6,0),
           "ELEVATED": (0.9,0.4,0), "HIGH": (0.8,0,0)}
    for s in scores[:20]:
        if y < 60:
            break
        c.setFillColorRGB(*clr.get(s["level"], (0,0,0)))
        c.drawString(40,  y, s["scored_at"][:10])
        c.drawString(180, y, str(round(s["score"], 4)))
        c.drawString(280, y, s["level"])
        c.setFillColorRGB(0, 0, 0)
        y -= 18
    c.setFont("Helvetica-Oblique", 9)
    c.setFillColorRGB(0.5, 0.5, 0.5)
    c.drawString(40, 40, "DISCLAIMER: Screening tool only. Not a clinical diagnosis.")
    c.save()


init_db()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
