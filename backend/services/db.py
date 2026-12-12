"""SQLite persistence for prediction history and application settings."""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from config import (ABNORMAL_CLASSES, CLASSES, DB_PATH, DEFAULT_SETTINGS, RECORDS_DIR)

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL,
    patient_id      TEXT    NOT NULL DEFAULT '',
    filename        TEXT    NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    predicted_class TEXT    NOT NULL,
    confidence      REAL    NOT NULL,
    probabilities   TEXT    NOT NULL,
    cams            TEXT    NOT NULL,
    model_name      TEXT    NOT NULL,
    model_file      TEXT    NOT NULL,
    engine          TEXT    NOT NULL DEFAULT 'torch',
    saved           INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}
        if "saved" not in columns:   # databases created by the previous version: all old rows count as saved
            conn.execute("ALTER TABLE predictions ADD COLUMN saved INTEGER NOT NULL DEFAULT 1")
    purge_unsaved()


def purge_unsaved(older_than_hours: int = 24) -> int:
    """Predictions that were analysed but never saved are temporary; remove stale ones."""
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=older_than_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with connect() as conn:
        ids = [r["id"] for r in conn.execute(
            "SELECT id FROM predictions WHERE saved=0 AND created_at < ?", (cutoff,))]
        for pid in ids:
            conn.execute("DELETE FROM predictions WHERE id=?", (pid,))
    for pid in ids:
        shutil.rmtree(RECORDS_DIR / str(pid), ignore_errors=True)
    return len(ids)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row(row: sqlite3.Row, with_cams: bool = False) -> Dict[str, Any]:
    d = dict(row)
    d["probabilities"] = json.loads(d["probabilities"])
    cams = d.pop("cams")
    d["saved"] = bool(d.get("saved", 1))
    try:
        local = datetime.strptime(d["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone()
        d["date"] = local.strftime("%d %b %Y")
        d["time"] = local.strftime("%I:%M:%S %p")
        d["date_iso"] = local.strftime("%Y-%m-%d")
    except ValueError:
        d["date"] = d["time"] = d["date_iso"] = ""
    if with_cams:
        d["cams"] = json.loads(cams)
    return d


def insert_prediction(*, patient_id: str, filename: str, width: int, height: int, predicted_class: str,
                      confidence: float, probabilities: Dict[str, float], cams: Dict[str, list],
                      model_name: str, model_file: str, engine: str, saved: int = 1) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO predictions (created_at, patient_id, filename, width, height, predicted_class,"
            " confidence, probabilities, cams, model_name, model_file, engine, saved)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (utc_now(), patient_id, filename, width, height, predicted_class, confidence,
             json.dumps(probabilities), json.dumps(cams), model_name, model_file, engine, int(saved)),
        )
        return int(cur.lastrowid)


def get_prediction(pred_id: int, with_cams: bool = False) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id=?", (pred_id,)).fetchone()
    return _row(row, with_cams) if row else None


def list_predictions(search: str = "", disease: str = "", date_from: str = "", date_to: str = "",
                     limit: int = 200, offset: int = 0) -> Dict[str, Any]:
    where, args = ["saved = 1"], []
    if search:
        like = f"%{search.strip()}%"
        where.append("(patient_id LIKE ? OR filename LIKE ? OR predicted_class LIKE ? OR CAST(id AS TEXT) LIKE ?)")
        args += [like, like, like, like]
    if disease and disease in CLASSES:
        where.append("predicted_class = ?")
        args.append(disease)
    if date_from:   # dates are compared in the computer's local time zone
        where.append("date(created_at, 'localtime') >= date(?)")
        args.append(date_from[:10])
    if date_to:
        where.append("date(created_at, 'localtime') <= date(?)")
        args.append(date_to[:10])
    clause = "WHERE " + " AND ".join(where)
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM predictions {clause}", args).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM predictions {clause} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            args + [limit, offset],
        ).fetchall()
    return {"total": total, "items": [_row(r) for r in rows]}


def mark_saved(pred_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute("UPDATE predictions SET saved=1 WHERE id=?", (pred_id,))
        return cur.rowcount > 0


def update_patient_id(pred_id: int, patient_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("UPDATE predictions SET patient_id=? WHERE id=?", (patient_id, pred_id))
        return cur.rowcount > 0


def delete_prediction(pred_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id=?", (pred_id,))
        deleted = cur.rowcount > 0
    shutil.rmtree(RECORDS_DIR / str(pred_id), ignore_errors=True)
    return deleted


def clear_all() -> int:
    with connect() as conn:
        count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.execute("DELETE FROM predictions")
    shutil.rmtree(RECORDS_DIR, ignore_errors=True)
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    return count


def stats() -> Dict[str, Any]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions WHERE saved=1").fetchone()[0]
        per = {r["predicted_class"]: r["n"] for r in conn.execute(
            "SELECT predicted_class, COUNT(*) AS n FROM predictions WHERE saved=1 GROUP BY predicted_class")}
        last = conn.execute("SELECT id, created_at FROM predictions WHERE saved=1 "
                            "ORDER BY created_at DESC, id DESC LIMIT 1").fetchone()
    normal = per.get("Normal", 0)
    abnormal = sum(per.get(c, 0) for c in ABNORMAL_CLASSES)
    return {
        "total": total,
        "normal": normal,
        "abnormal": abnormal,
        "normal_pct": round(100 * normal / total, 1) if total else 0.0,
        "abnormal_pct": round(100 * abnormal / total, 1) if total else 0.0,
        "by_class": {c: per.get(c, 0) for c in CLASSES},
        "supported_classes": len(CLASSES),
        "latest_id": last["id"] if last else None,
        "latest_at": last["created_at"] if last else None,
    }


# --------------------------------------------------------------------------- settings
def get_settings() -> Dict[str, Any]:
    out = dict(DEFAULT_SETTINGS)
    with connect() as conn:
        for row in conn.execute("SELECT key, value FROM settings"):
            if row["key"] in out:
                try:
                    out[row["key"]] = json.loads(row["value"])
                except ValueError:
                    pass
    return out


def save_settings(values: Dict[str, Any]) -> Dict[str, Any]:
    with connect() as conn:
        for key, value in values.items():
            conn.execute("INSERT INTO settings(key, value) VALUES(?,?) "
                         "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))
    return get_settings()


def reset_settings() -> Dict[str, Any]:
    with connect() as conn:
        conn.execute("DELETE FROM settings")
    return get_settings()
