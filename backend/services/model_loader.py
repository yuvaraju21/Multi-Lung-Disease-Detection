
"""Thread-safe lazy loading of the EfficientNet-B0 model."""

from flask import current_app

from config import MODEL_PATH, CLASSES
from services.engine import EngineUnavailable, TorchEngine


def get_engine():
    """Load the model once, only when a prediction is requested."""

    app = current_app._get_current_object()

    # Return an already-loaded model.
    if app.config.get("ENGINE") is not None:
        return app.config["ENGINE"]

    if not app.config.get("LOAD_ENGINE", True):
        app.config["ENGINE_ERROR"] = "Model loading is disabled."
        return None

    lock = app.config["ENGINE_LOCK"]

    with lock:
        # Another request may have loaded the model while we waited.
        if app.config.get("ENGINE") is not None:
            return app.config["ENGINE"]

        try:
            app.logger.info("Loading EfficientNet-B0 model...")
            engine = TorchEngine(MODEL_PATH, CLASSES)

            app.config["ENGINE"] = engine
            app.config["ENGINE_ERROR"] = None

            app.logger.info("EfficientNet-B0 model loaded successfully.")
            return engine

        except EngineUnavailable as exc:
            app.config["ENGINE_ERROR"] = str(exc)
            app.logger.exception("Could not load the AI model.")
            return None

        except Exception as exc:
            app.config["ENGINE_ERROR"] = (
                f"Unexpected model loading error: {exc}"
            )
            app.logger.exception("Unexpected model loading failure.")
            return None
