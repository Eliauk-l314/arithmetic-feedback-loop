"""Durable jobs, feedback queue and atomic deployment changes."""
import json
import sqlite3
from contextlib import contextmanager
from settings import STATE, now

@contextmanager
def connect():
    connection = sqlite3.connect(STATE / "system.sqlite3", timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

def initialize():
    with connect() as db:
        db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs (
          id TEXT PRIMARY KEY, image_sha256 TEXT NOT NULL, model_version TEXT NOT NULL,
          status TEXT NOT NULL, created_at TEXT NOT NULL, result_json TEXT, error TEXT,
          evaluation_only INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS feedback (
          id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL REFERENCES jobs(id),
          error_type TEXT NOT NULL, corrected_text TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL, priority INTEGER NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', label_task_id INTEGER, last_error TEXT,
          UNIQUE(job_id,error_type,corrected_text)
        );
        CREATE TABLE IF NOT EXISTS deployments (
          id INTEGER PRIMARY KEY AUTOINCREMENT, model_version TEXT NOT NULL,
          previous_version TEXT, created_at TEXT NOT NULL, action TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS integration (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        columns = {row[1] for row in db.execute("PRAGMA table_info(feedback)")}
        if "origin" not in columns:
            db.execute("ALTER TABLE feedback ADD COLUMN origin TEXT NOT NULL DEFAULT 'web_user'")

def active_version():
    with connect() as db:
        row = db.execute("SELECT model_version FROM deployments ORDER BY id DESC LIMIT 1").fetchone()
    return row[0] if row else None

def deploy(version, action="activate"):
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT model_version FROM deployments ORDER BY id DESC LIMIT 1").fetchone()
        previous = row[0] if row else None
        if previous == version:
            return
        db.execute("INSERT INTO deployments(model_version,previous_version,created_at,action) VALUES(?,?,?,?)",
                   (version, previous, now(), action))

def integration(key, value=None):
    with connect() as db:
        if value is not None:
            db.execute("INSERT INTO integration VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, str(value)))
        row = db.execute("SELECT value FROM integration WHERE key=?", (key,)).fetchone()
    return row[0] if row else None

initialize()
