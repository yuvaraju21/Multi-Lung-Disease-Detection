"""Multi-Lung Disease Detection - Flask application entry point.

Run:  python backend/app.py        (start_project.bat does this for you on Windows)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, jsonify, render_template, request  # noqa: E402

import config  # noqa: E402
from routes.api import api  # noqa: E402
from routes.pages import pages  # noqa: E402
from services import db  # noqa: E402


def create_app(engine=None, load_engine: bool = True) -> Flask:
    """Application factory. `engine` can be injected (used by the automated tests only)."""
    app = Flask(__name__, template_folder=str(config.TEMPLATES_DIR), static_folder=str(config.STATIC_DIR), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = (config.MAX_UPLOAD_MB + 1) * 1024 * 1024
    db.init_db()

    app.config["ENGINE"] = engine
    app.config["ENGINE_ERROR"] = None
    if engine is None and load_engine:
        from services.engine import EngineUnavailable, TorchEngine
        try:
            app.config["ENGINE"] = TorchEngine(config.MODEL_PATH, config.CLASSES)
        except EngineUnavailable as exc:
            app.config["ENGINE_ERROR"] = str(exc)
    app.register_blueprint(api)
    app.register_blueprint(pages)

    def wants_json() -> bool:
        return request.path.startswith(("/api/", "/predict", "/history/delete", "/history/save"))

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        if (request.path.startswith("/api/") or request.method == "POST") and "Cache-Control" not in resp.headers:
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify({"error": f"Image must be smaller than {config.MAX_UPLOAD_MB} MB."}), 413

    @app.errorhandler(404)
    def not_found(_e):
        if wants_json():
            return jsonify({"error": "Not found."}), 404
        return render_template("error.html", page="", code=404, title="Page not found",
                               message="The page or record you asked for does not exist (it may have been deleted)."), 404

    @app.errorhandler(405)
    def bad_method(_e):
        return jsonify({"error": "Method not allowed."}), 405

    @app.errorhandler(500)
    def server_error(_e):
        if wants_json():
            return jsonify({"error": "Internal server error."}), 500
        return render_template("error.html", page="", code=500, title="Something went wrong",
                               message="An internal error occurred. Details are in the terminal window."), 500

    return app


def main() -> None:
    app = create_app()
    engine = app.config["ENGINE"]
    print("=" * 62)
    print(" MULTI-LUNG DISEASE DETECTION SYSTEM  -  EfficientNet-B0 (CT)")
    print("=" * 62)
    if engine:
        info = engine.info()
        print(f" Model   : {info['name']} ({info['checkpoint']}) on {info['device']}")
    else:
        print(" Model   : NOT LOADED")
        print("           " + str(app.config["ENGINE_ERROR"]).replace("\n", "\n           "))
        print("           The website will open, but analysis is disabled until this is fixed.")
    print(f" Data    : {config.DATA_DIR}")
    print(f" Open    : http://{config.HOST}:{config.PORT}")
    print(" Stop    : press Ctrl+C")
    print("=" * 62)
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
