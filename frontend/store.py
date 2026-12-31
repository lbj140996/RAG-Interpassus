"""Lokales Log aller Fragen, Antworten und Bewertungen (SQLite unter logs/).

Gespeichert wird nur die Frage, wie sie an Gemini ging (also nach der Anonymisierung),
nie der Originaltext mit den markierten Stellen. Von der PII-Prüfung werden nur
Typen und Anzahlen geloggt – damit lässt sich auch die Fehlalarmquote der Prüfung auswerten.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from rag.config import ROOT

LOG_DIR = ROOT / "logs"
DB_PATH = LOG_DIR / "frontend.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    question      TEXT NOT NULL,   -- so wie an Gemini gesendet
    response      TEXT,
    chunk_ids     TEXT,            -- JSON-Liste
    model         TEXT,
    k             INTEGER,
    latency_s     REAL,
    error         TEXT,
    pii_found     TEXT,            -- JSON {Label: Anzahl}, alle Treffer der Prüfung
    pii_redacted  TEXT,            -- JSON {Label: Anzahl}, vom Nutzer als personenbezogen bestätigt
    rating        INTEGER,         -- 1 = hilfreich, 0 = nicht hilfreich, NULL = nicht bewertet
    comment       TEXT,
    rated_at      TEXT
)
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect():
    LOG_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        con.execute(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _count(findings):
    counts = {}
    for f in findings:
        counts[f.label] = counts.get(f.label, 0) + 1
    return json.dumps(counts)


def log_interaction(session_id, question, response, chunk_ids, model, k, latency_s,
                    pii_found=(), pii_redacted=(), error=None):
    with _connect() as con:
        cur = con.execute(
            """INSERT INTO interactions
               (created_at, session_id, question, response, chunk_ids, model, k,
                latency_s, error, pii_found, pii_redacted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_now(), session_id, question, response, json.dumps(chunk_ids), model, k,
             round(latency_s, 2), error, _count(pii_found), _count(pii_redacted)),
        )
        return cur.lastrowid


def save_rating(interaction_id, rating=None, comment=None):
    """Aktualisiert Bewertung und/oder Kommentar; None lässt den Wert unverändert."""
    with _connect() as con:
        con.execute(
            """UPDATE interactions
               SET rating = COALESCE(?, rating), comment = COALESCE(?, comment), rated_at = ?
               WHERE id = ?""",
            (rating, comment, _now(), interaction_id),
        )


def fetch_all():
    with _connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM interactions ORDER BY id")]


def stats():
    with _connect() as con:
        row = con.execute(
            """SELECT COUNT(*) AS total,
                      SUM(rating = 1) AS positive,
                      SUM(rating = 0) AS negative
               FROM interactions WHERE error IS NULL"""
        ).fetchone()
        return {k: row[k] or 0 for k in row.keys()}
