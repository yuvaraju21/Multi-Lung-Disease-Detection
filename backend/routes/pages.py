"""HTML pages (Jinja templates) + the few JSON endpoints they need."""
from __future__ import annotations

import re
from pathlib import Path

from flask import (Blueprint, abort, current_app, jsonify, redirect, render_template, request, send_file, url_for)

import config
from routes.api import PATIENT_RE, _record_json
from services import case_report as case_service, db, evaluation, project_info
from services.analysis import load_model_card, run_analysis
from services.preprocessing import ImageError
from services.model_loader import get_engine

pages = Blueprint("pages", __name__)

NAV = [
    ("dashboard", "Dashboard", "grid", "pages.dashboard"),
    ("detect", "Disease Detection", "scan", "pages.detect"),
    ("evaluation", "Model Evaluation", "chart", "pages.evaluation"),
    ("disease-analysis", "Individual Disease Analysis", "pie", "pages.disease_analysis"),
    ("history", "Prediction History", "clock", "pages.history"),
    ("case-report", "Case Report", "clipboard", "pages.case_report"),
    ("datasets", "Datasets", "database", "pages.datasets"),
    ("about", "About Project", "info", "pages.about"),
    ("settings", "Settings", "sliders", "pages.settings"),
]
CLASS_COLORS = {"COVID-19": "#f59e0b", "Normal": "#7c3aed", "Pneumonia": "#2563eb",
                "Tuberculosis": "#16a34a", "Lung Cancer": "#e11d48"}


def _engine(load=False):
    if load:
        return get_engine()
    return current_app.config.get("ENGINE")


@pages.app_context_processor
def inject_globals():
    engine = _engine()
    return {
        "NAV": NAV,
        "APP_NAME": config.APP_NAME,
        "APP_VERSION": config.APP_VERSION,
        "CLASSES": config.CLASSES,
        "CLASS_COLORS": CLASS_COLORS,
        "model_loaded": engine is not None,
        "model_error": current_app.config.get("ENGINE_ERROR"),
        "engine_info": engine.info() if engine else None,
        "is_stub": bool(engine and getattr(engine, "is_stub", False)),
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "allowed_ext": sorted(e.lstrip(".").upper() for e in config.ALLOWED_EXTENSIONS),
    }


# ----------------------------------------------------------------------------- pages
@pages.get("/")
@pages.get("/dashboard")
def dashboard():
    stats = db.stats()
    recent = db.list_predictions(limit=6)["items"]
    latest = db.get_prediction(stats["latest_id"]) if stats["latest_id"] else None
    metrics = evaluation.get_metrics()
    splits = evaluation.get_split_stats()
    return render_template("dashboard.html", page="dashboard", stats=stats, recent=recent, latest=latest,
                           metrics=metrics, splits=splits, history=evaluation.get_history())


@pages.get("/detect")
def detect():
    return render_template("detection.html", page="detect")


@pages.get("/evaluation", endpoint="evaluation")
def evaluation_page():
    return render_template("evaluation.html", page="evaluation", metrics=evaluation.get_metrics(),
                           history=evaluation.get_history(), splits=evaluation.get_split_stats())



@pages.get("/disease-analysis")
def disease_analysis():
    selected = request.args.get("class", config.CLASSES[0])
    if selected not in config.CLASSES:
        selected = config.CLASSES[0]
    return render_template("disease_analysis.html", page="disease-analysis", metrics=evaluation.get_metrics(),
                           selected=selected, class_dataset=project_info.class_to_dataset())


@pages.get("/history")
def history():
    q = request.args
    result = db.list_predictions(search=q.get("search", "")[:100], disease=q.get("disease", ""),
                                 date_from=q.get("from", ""), date_to=q.get("to", ""), limit=500)
    return render_template("history.html", page="history", items=result["items"], total=result["total"],
                           filters={"search": q.get("search", ""), "disease": q.get("disease", ""),
                                    "from": q.get("from", ""), "to": q.get("to", "")},
                           overall_total=db.stats()["total"])


@pages.get("/history/<int:rid>")
def history_detail(rid: int):
    rec = db.get_prediction(rid)
    if rec is None:
        abort(404)
    return render_template("history_detail.html", page="history", rec=_record_json(rec),
                           ranked=sorted(rec["probabilities"].items(), key=lambda kv: -kv[1]))


@pages.get("/datasets")
def datasets():
    return render_template("datasets.html", page="datasets", cards=project_info.dataset_cards(),
                           splits=evaluation.get_split_stats(), preprocessing=project_info.PREPROCESSING,
                           not_used=project_info.NOT_USED)


@pages.get("/about")
def about():
    return render_template("about.html", page="about", metrics=evaluation.get_metrics(), splits=evaluation.get_split_stats(),
                           training=project_info.TRAINING_CONFIG, preprocessing=project_info.PREPROCESSING,
                           cards=project_info.dataset_cards())


@pages.get("/case-report", defaults={"rid": None})
@pages.get("/case-report/<int:rid>")
def case_report(rid):
    """Complete Case Report: a printable HTML page built from a real prediction + the real evaluation results."""
    rec = None
    if rid is not None:
        rec = db.get_prediction(rid)
        if rec is None:
            abort(404)
    ctx = case_service.build(rec)
    ctx["recent"] = db.list_predictions(limit=8)["items"] if rec is None else []
    return render_template("case_report.html", page="case-report", **ctx)


@pages.get("/view-pdf")
def legacy_view_pdf():
    """The PDF viewer was replaced by the Case Report page."""
    return redirect(url_for("pages.case_report"), code=301)


@pages.get("/settings")
def settings():
    try:
        db_size = round(config.DB_PATH.stat().st_size / 1024, 1)
    except OSError:
        db_size = None
    return render_template("settings.html", page="settings", stats=db.stats(), db_path=str(config.DB_PATH), db_size=db_size,
                           card=load_model_card(), model_path=str(config.MODEL_PATH), settings=db.get_settings())


# ----------------------------------------------------------------------------- prediction + history actions
@pages.post("/predict")
def predict():
    engine = _engine(load=True)
    if engine is None:
        return jsonify({"error": "The AI model is not loaded: " + (current_app.config.get("ENGINE_ERROR") or "unknown error")}), 503
    file = request.files.get("ct_image")
    if file is None or not file.filename:
        return jsonify({"error": "Please select an image first."}), 400
    if Path(file.filename).suffix.lower() not in config.ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Please upload a PNG, JPG or JPEG image."}), 400
    patient_id = (request.form.get("patient_id") or "").strip()
    if not PATIENT_RE.match(patient_id):
        return jsonify({"error": "Patient ID may contain letters, digits, spaces and - _ . / only (max 64 characters)."}), 400
    data = file.read()
    if not data:
        return jsonify({"error": "The selected file is empty."}), 400
    try:
        rid = run_analysis(engine, data, Path(file.filename).name[:200], patient_id, saved=False)
    except ImageError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500
    rec = _record_json(db.get_prediction(rid))
    return jsonify(rec), 201


@pages.post("/history/delete")
def history_delete():
    body = request.get_json(silent=True) or {}
    if body.get("all") is True:
        if body.get("confirm") != "yes":
            return jsonify({"error": "Confirmation required."}), 400
        return jsonify({"deleted": db.clear_all(), "all": True})
    try:
        rid = int(body.get("id"))
    except (TypeError, ValueError):
        return jsonify({"error": "A valid prediction id is required."}), 400
    if not db.delete_prediction(rid):
        return jsonify({"error": "Prediction not found."}), 404
    return jsonify({"deleted": rid})


@pages.post("/history/save/<int:rid>")
def history_save(rid: int):
    if not db.mark_saved(rid):
        return jsonify({"error": "Prediction not found (it may have expired). Please analyse the image again."}), 404
    return jsonify({"saved": rid, "history_url": url_for("pages.history")})


# ----------------------------------------------------------------------------- data endpoints
@pages.get("/api/metrics")
def api_metrics():
    return jsonify({"test_metrics": evaluation.get_metrics(), "training_history": evaluation.get_history(),
                    "dataset_splits": evaluation.get_split_stats()})
