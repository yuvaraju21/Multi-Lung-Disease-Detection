"""Model evaluation computed from the REAL test-set predictions of the trained model.

Source of truth: ``research/results_five_class/test_predictions.csv`` - written by
``research/src/train_five_class.py`` after it loaded ``best_model.pth`` and ran it on the held-out
*test* patients (one row per test image: true label + the five softmax probabilities).

Nothing here is trained, simulated or typed in. Everything (confusion matrix, classification report,
one-vs-rest TP/FP/FN/TN, specificity, macro / weighted averages, ROC-AUC) is recomputed with
scikit-learn from those rows, and then cross-checked against the metrics file the training script wrote
(``performance_metrics.csv``) so that any mismatch is visible instead of hidden.

If a required file is missing the functions return ``{"available": False, "reason": ...}``.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize

import config

CLASSES: List[str] = list(config.CLASSES)
_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _mtime(path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return -1.0


def _cached(key: str, paths, builder):
    stamp = tuple(_mtime(p) for p in paths)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
    value = builder()
    with _lock:
        _cache[key] = (stamp, value)
    return value


def _f(x) -> float | None:
    """numpy -> JSON-safe float (NaN / inf -> None)."""
    x = float(x)
    return x if np.isfinite(x) else None


# ----------------------------------------------------------------------------- test-set metrics
def _build_metrics() -> Dict[str, Any]:
    path = config.TEST_PREDICTIONS_CSV
    if not path.is_file():
        return {"available": False,
                "reason": f"Test predictions file not found: {path}. Run research/src/train_five_class.py "
                          "(it writes test_predictions.csv) or set RESULTS_DIR in .env."}
    df = pd.read_csv(path)
    prob_cols = [f"prob_{c}" for c in CLASSES]
    needed = {"true_label", "predicted_label", *prob_cols}
    if needed - set(df.columns):
        return {"available": False, "reason": f"test_predictions.csv is missing columns: {sorted(needed - set(df.columns))}"}
    if df.empty or df[list(needed)].isna().any().any():
        return {"available": False, "reason": "test_predictions.csv is empty or contains missing values."}
    unknown = (set(df.true_label) | set(df.predicted_label)) - set(CLASSES)
    if unknown:
        return {"available": False, "reason": f"Unknown class names in test_predictions.csv: {sorted(unknown)}"}

    idx = {c: i for i, c in enumerate(CLASSES)}
    y_true = df.true_label.map(idx).to_numpy()
    probs = df[prob_cols].to_numpy(dtype=float)
    y_pred = probs.argmax(axis=1)                      # prediction = highest model probability
    csv_pred = df.predicted_label.map(idx).to_numpy()
    n = len(df)
    labels = list(range(len(CLASSES)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rep = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                output_dict=True, zero_division=0)

    per_class: Dict[str, Any] = {}
    max_diff_vs_sklearn = 0.0
    for i, c in enumerate(CLASSES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(n - tp - fn - fp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        max_diff_vs_sklearn = max(max_diff_vs_sklearn, abs(precision - rep[c]["precision"]),
                                  abs(recall - rep[c]["recall"]), abs(f1 - rep[c]["f1-score"]))
        patients = int(df.loc[df.true_label == c, "patient_id"].nunique()) if "patient_id" in df else None
        per_class[c] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": int(cm[i, :].sum()),
            "precision": precision, "recall": recall, "sensitivity": recall, "f1": f1,
            "specificity": specificity, "accuracy_ovr": (tp + tn) / n,
            "test_patients": patients,
            "predicted_as": {CLASSES[j]: int(cm[i, j]) for j in labels},   # row of the confusion matrix
            "confused_into_this_class": {CLASSES[j]: int(cm[j, i]) for j in labels if j != i},
        }

    support = np.array([per_class[c]["support"] for c in CLASSES], dtype=float)

    def avg(key: str, weighted: bool):
        values = np.array([per_class[c][key] for c in CLASSES], dtype=float)
        return float(np.average(values, weights=support) if weighted else values.mean())

    accuracy = float(np.trace(cm) / n)
    overall = {
        "accuracy": accuracy,
        "macro": {k: avg(k, False) for k in ("precision", "recall", "f1", "specificity")},
        "weighted": {k: avg(k, True) for k in ("precision", "recall", "f1", "specificity")},
        "support": n,
        "test_patients": int(df.patient_id.nunique()) if "patient_id" in df else None,
    }

    # ROC-AUC (one-vs-rest) from the model's probabilities
    auc_macro, auc_per_class = None, {}
    try:
        y_bin = label_binarize(y_true, classes=labels)
        auc_macro = _f(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
        for i, c in enumerate(CLASSES):
            auc_per_class[c] = _f(roc_auc_score(y_bin[:, i], probs[:, i]))
    except ValueError:
        pass
    overall["roc_auc_macro"] = auc_macro
    for c in CLASSES:
        per_class[c]["roc_auc"] = auc_per_class.get(c)

    # Consistency checks (shown on the evaluation page)
    checks: Dict[str, Any] = {
        "rows": n,
        "argmax_matches_saved_labels": int((y_pred == csv_pred).sum()),
        "argmax_mismatches": int((y_pred != csv_pred).sum()),
        "per_class_vs_sklearn_max_abs_diff": max_diff_vs_sklearn,
        "probabilities_sum_to_one": bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)),
    }
    ref = _read_reference_metrics()
    if ref:
        mine = {"Accuracy": accuracy, "Precision (macro)": overall["macro"]["precision"],
                "Recall (macro)": overall["macro"]["recall"], "F1-Score (macro)": overall["macro"]["f1"],
                "Precision (weighted)": overall["weighted"]["precision"],
                "Recall (weighted)": overall["weighted"]["recall"], "F1-Score (weighted)": overall["weighted"]["f1"]}
        if auc_macro is not None:
            mine["ROC-AUC (macro OVR)"] = auc_macro
        diffs = {k: abs(v - ref[k]) for k, v in mine.items() if k in ref}
        checks["training_script_metrics_file"] = "performance_metrics.csv"
        checks["max_abs_diff_vs_training_script"] = max(diffs.values()) if diffs else None
        checks["agrees_with_training_script"] = bool(diffs) and max(diffs.values()) < 1e-6

    return {
        "available": True,
        "classes": CLASSES,
        "source_file": str(path.relative_to(config.PROJECT_DIR)) if path.is_relative_to(config.PROJECT_DIR) else str(path),
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalised": (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).round(6).tolist(),
        "checks": checks,
        "notes": _caveats(per_class),
    }


def _read_reference_metrics() -> Dict[str, float]:
    p = config.PERFORMANCE_METRICS_CSV
    if not p.is_file():
        return {}
    try:
        d = pd.read_csv(p)
        return {str(r.iloc[0]): float(r.iloc[1]) for _, r in d.iterrows() if pd.notna(r.iloc[1])}
    except Exception:
        return {}


def _caveats(per_class: Dict[str, Any]) -> List[str]:
    """Plain-language warnings derived from the numbers (not hard-coded claims)."""
    notes: List[str] = []
    small = [f"{c} ({v['test_patients']} patients)" for c, v in per_class.items()
             if v["test_patients"] is not None and v["test_patients"] <= 3]
    if small:
        notes.append("Very few test patients for: " + ", ".join(small) +
                     ". Scores for these classes rest on a handful of people and can change a lot with a different split.")
    perfect = [c for c, v in per_class.items() if v["f1"] >= 0.98]
    if perfect:
        notes.append("Near-perfect F1 for " + ", ".join(perfect) +
                     ". With each class coming from a different source dataset, this may partly reflect "
                     "scanner / source differences rather than disease features. External validation is needed.")
    notes.append("Slices from the same patient are highly correlated; the split is by patient, so there is no "
                 "patient overlap, but the test set is still small and from the same sources as training.")
    return notes


def get_metrics() -> Dict[str, Any]:
    return _cached("metrics", [config.TEST_PREDICTIONS_CSV, config.PERFORMANCE_METRICS_CSV], _build_metrics)


# ----------------------------------------------------------------------------- training history
def _build_history() -> Dict[str, Any]:
    p = config.TRAINING_HISTORY_CSV
    if not p.is_file():
        return {"available": False, "reason": f"Training history not found: {p}"}
    h = pd.read_csv(p)
    need = {"epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy"}
    if need - set(h.columns):
        return {"available": False, "reason": f"training_history.csv is missing columns: {sorted(need - set(h.columns))}"}
    best = int(h.loc[h.validation_loss.idxmin(), "epoch"])
    return {
        "available": True,
        "epochs": h.epoch.astype(int).tolist(),
        "train_accuracy": h.train_accuracy.round(6).tolist(),
        "validation_accuracy": h.validation_accuracy.round(6).tolist(),
        "train_loss": h.train_loss.round(6).tolist(),
        "validation_loss": h.validation_loss.round(6).tolist(),
        "learning_rate": h.learning_rate.tolist() if "learning_rate" in h else None,
        "best_epoch_by_validation_loss": best,
        "best_validation_loss": _f(h.validation_loss.min()),
        "best_validation_accuracy_any_epoch": _f(h.validation_accuracy.max()),
        "final_train_accuracy": _f(h.train_accuracy.iloc[-1]),
        "final_validation_accuracy": _f(h.validation_accuracy.iloc[-1]),
    }


def get_history() -> Dict[str, Any]:
    return _cached("history", [config.TRAINING_HISTORY_CSV], _build_history)


# ----------------------------------------------------------------------------- dataset split statistics
def _build_split_stats() -> Dict[str, Any]:
    p = config.SPLIT_MANIFEST_CSV
    if not p.is_file():
        return {"available": False, "reason": f"Split manifest not found: {p}"}
    m = pd.read_csv(p, usecols=["patient_id", "label", "modality", "source", "reference_standard", "split"])
    splits = ["train", "validation", "test"]
    images = {s: {c: int(((m.split == s) & (m.label == c)).sum()) for c in CLASSES} for s in splits}
    patients = {s: {c: int(m[(m.split == s) & (m.label == c)].patient_id.nunique()) for c in CLASSES} for s in splits}
    per_source = (m.groupby(["label", "source", "reference_standard", "modality"])
                  .agg(images=("patient_id", "size"), patients=("patient_id", "nunique")).reset_index())
    return {
        "available": True,
        "splits": splits,
        "images": images,
        "patients": patients,
        "totals": {"images": int(len(m)), "patients": int(m.patient_id.nunique())},
        "split_totals": {s: {"images": int((m.split == s).sum()), "patients": int(m[m.split == s].patient_id.nunique())}
                         for s in splits},
        "class_totals": {c: {"images": int((m.label == c).sum()), "patients": int(m[m.label == c].patient_id.nunique())}
                         for c in CLASSES},
        "sources": per_source.to_dict(orient="records"),
        "modalities": sorted(m.modality.astype(str).unique().tolist()),
        "patient_leakage": bool((m.groupby("patient_id").split.nunique() > 1).any()),
    }


def get_split_stats() -> Dict[str, Any]:
    return _cached("splits", [config.SPLIT_MANIFEST_CSV], _build_split_stats)
