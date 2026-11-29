import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_FILE = Path(__file__).resolve().parent / "scamshield.db"


def connect():
    connection = sqlite3.connect(DB_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                input_type TEXT NOT NULL,
                submitted_text TEXT,
                submitted_url TEXT,
                classification TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                risk_score REAL NOT NULL,
                explanation TEXT NOT NULL,
                genai_used INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)
        db.commit()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 310000
    ).hex()


def register(username: str, password: str):
    username = username.strip().lower()
    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")
    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    salt = secrets.token_hex(16)
    password_hash = _hash_password(password, salt)
    try:
        with connect() as db:
            cursor = db.execute(
                "INSERT INTO users(username,password_hash,salt,created_at) VALUES(?,?,?,?)",
                (username, password_hash, salt, datetime.now(timezone.utc).isoformat())
            )
            db.commit()
            return {"id": cursor.lastrowid, "username": username}
    except sqlite3.IntegrityError:
        raise ValueError("That username is already registered.")


def login(username: str, password: str):
    with connect() as db:
        user = db.execute(
            "SELECT * FROM users WHERE username=?", (username.strip().lower(),)
        ).fetchone()
    if not user:
        return None
    candidate = _hash_password(password, user["salt"])
    if not hmac.compare_digest(candidate, user["password_hash"]):
        return None
    return {"id": user["id"], "username": user["username"]}


def save_analysis(user_id: int, result: dict, explanation: str, genai_used: bool):
    input_type = "Message and URL" if result["text"] and result["url"] else (
        "Message" if result["text"] else "URL"
    )
    with connect() as db:
        cursor = db.execute("""
            INSERT INTO analyses(
                user_id,created_at,input_type,submitted_text,submitted_url,
                classification,risk_level,risk_score,explanation,genai_used
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
        """, (
            user_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
            input_type, result["text"], result["url"], result["classification"],
            result["risk_level"], result["risk_score"], explanation, int(genai_used)
        ))
        db.commit()
        return cursor.lastrowid


def get_history(user_id: int, limit: int = 100):
    with connect() as db:
        rows = db.execute("""
            SELECT id,created_at,input_type,submitted_text,submitted_url,
                   classification,risk_level,risk_score,explanation,genai_used
            FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT ?
        """, (user_id, limit)).fetchall()
    return [dict(row) for row in rows]


def delete_analysis(user_id: int, analysis_id: int):
    with connect() as db:
        db.execute("DELETE FROM analyses WHERE id=? AND user_id=?", (analysis_id, user_id))
        db.commit()


def get_summary(user_id: int):
    with connect() as db:
        row = db.execute("""
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN risk_level='High' THEN 1 ELSE 0 END) AS high,
                   SUM(CASE WHEN risk_level='Medium' THEN 1 ELSE 0 END) AS medium,
                   SUM(CASE WHEN risk_level='Low' THEN 1 ELSE 0 END) AS low
            FROM analyses WHERE user_id=?
        """, (user_id,)).fetchone()
    return {k: int(row[k] or 0) for k in ("total", "high", "medium", "low")}
