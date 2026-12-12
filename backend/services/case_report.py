"""Builds the data for the Complete Case Report web page.

Everything case-specific (image, predicted class, confidence, probabilities, Grad-CAM) comes from the stored prediction record that the
EfficientNet-B0 model produced. Everything about model quality comes from services/evaluation.py (held-out test set). The only
invented content is the clearly labelled DEMO patient information, which exists so the report has a realistic layout.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from flask import url_for

import config
from routes.api import _record_json
from services import evaluation, project_info
from services.disease_info import CHEST_CT_BACKGROUND, DISEASE_INFO

# SAMPLE DATA ONLY - never real patient details. Shown with a "DEMO DATA" label on the page.
DEMO_PATIENT = [
    ("Patient name", "Sample Patient (demo)"),
    ("Age / sex", "58 years / male (demo)"),
    ("Referring reason", "Persistent cough and breathlessness (demo)"),
    ("Smoking history", "Former smoker (demo)"),
    ("Study type", "Chest CT, single axial slice"),
]


def confidence_band(conf: float) -> Dict[str, str]:
    """Descriptive wording for the model's softmax value (percent). Not a clinical certainty."""
    if conf >= 90:
        return {"label": "Very high", "tone": "good"}
    if conf >= 75:
        return {"label": "High", "tone": "good"}
    if conf >= 50:
        return {"label": "Moderate", "tone": "warn"}
    return {"label": "Low", "tone": "bad"}


def build(rec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = evaluation.get_metrics()
    splits = evaluation.get_split_stats()
    ctx: Dict[str, Any] = {
        "generated": datetime.now().strftime("%d %B %Y, %I:%M %p"),
        "metrics": metrics, "splits": splits,
        "disease_info": DISEASE_INFO, "ct_background": CHEST_CT_BACKGROUND,
        "demo_patient": DEMO_PATIENT, "class_dataset": project_info.class_to_dataset(),
        "datasets_used": [d["name"] for d in project_info.DATASETS],
        "has_case": rec is not None, "rec": None,
    }
    if rec is None:
        return ctx

    r = _record_json(rec)
    probs = r["probabilities"]
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    top, second = ranked[0], ranked[1]
    margin = top[1] - second[1]
    pred = r["predicted_class"]
    band = confidence_band(r["confidence"])
    ctx.update({
        "rec": r, "ranked": ranked, "second": second, "margin": margin, "band": band,
        "case_id": f"CASE-{r['id']:04d}", "info": DISEASE_INFO[pred],
        "other_classes": [c for c in config.CLASSES if c != pred],
        "pred_color_class": pred,
        "urls": {
            "original": r["urls"]["original"], "processed": r["urls"]["processed"],
            "gradcam": r["urls"]["gradcam"],
            "detect": url_for("pages.detect"),
            "detail": url_for("pages.history_detail", rid=r["id"]),
        },
        "is_stub": r.get("engine") == "stub",
    })

    cm = metrics.get("per_class", {}).get(pred) if metrics.get("available") else None
    ctx["class_metrics"] = cm

    notes = []
    notes.append(f"The model assigned this image to <b>{pred}</b> with a probability of <b>{r['confidence']:.2f}%</b>. "
                 "This number is the model's softmax output; it is not the chance that the diagnosis is correct, and neural networks are often over-confident.")
    if margin < 15:
        notes.append(f"The result is a <b>close call</b>: {second[0]} received {second[1]:.2f}%, only {margin:.1f} percentage points below the top class. "
                     "Treat the prediction as uncertain.")
    else:
        notes.append(f"The next most likely class was {second[0]} ({second[1]:.2f}%), {margin:.1f} percentage points lower.")
    if cm:
        notes.append(f"On the held-out test set ({cm['support']} {pred} images from {cm['test_patients']} patients) the model recognised "
                     f"{cm['recall'] * 100:.1f}% of true {pred} images (recall) and {cm['precision'] * 100:.1f}% of the images it labelled {pred} were correct "
                     f"(precision). Specificity was {cm['specificity'] * 100:.1f}%.")
        if cm["test_patients"] is not None and cm["test_patients"] <= 3:
            notes.append(f"Only {cm['test_patients']} test patients represent {pred}; these test scores are therefore very uncertain.")
    else:
        notes.append("Test-set performance for this class is not available (evaluation files missing).")
    if pred == "Normal":
        notes.append("A “Normal” result does not exclude disease: early or small abnormalities can be missed, and one slice shows only part of the lungs.")
    else:
        notes.append(f"A “{pred}” result is a pattern match, not a confirmed diagnosis. Other conditions can look similar on CT, and confirmation needs clinical and laboratory work-up by a qualified doctor.")
    notes.append("The model was trained only on CT slices from three public datasets. Chest X-rays, photographs or CT from very different scanners may give unreliable output.")
    if ctx["is_stub"]:
        notes.insert(0, "<b>TEST STUB ENGINE:</b> this record was NOT produced by the trained model.")
    ctx["interpretation"] = notes

    acc = metrics["overall"]["accuracy"] * 100 if metrics.get("available") else None
    ctx["conclusion"] = (
        f"For the analysed CT slice ({r['filename']}), the experimental EfficientNet-B0 classifier predicted {pred} "
        f"with {r['confidence']:.2f}% confidence ({band['label'].lower()} model confidence"
        + (", close to the runner-up class" if margin < 15 else "") + "). "
        + (f"On its held-out test set the model reached an overall accuracy of {acc:.2f}%, with the limitations described above. " if acc is not None else
           "Overall test accuracy is not available. ")
        + "This output is for research and education only and cannot replace the assessment of a qualified medical professional."
    )
    return ctx
