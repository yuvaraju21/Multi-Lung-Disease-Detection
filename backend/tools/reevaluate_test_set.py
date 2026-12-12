"""OPTIONAL: re-run the trained model on the test images and rewrite research/results_five_class/test_predictions.csv.

The Evaluation pages normally read the test_predictions.csv that train_five_class.py wrote. Use this script if you want to
regenerate it yourself with the CURRENT models/best_model.pth, using the same preprocessing as the website
(CLAHE -> 224x224 -> ImageNet normalisation).

The manifest stores image paths from the machine that created it, so give the folder that now contains the processed images:

  python backend\\tools\\reevaluate_test_set.py --images-root "D:\\data\\processed\\images"

Expected layout:  <images-root>\\<patient_id>\\slice_XX.png   (as written by research/src/prepare_five_class.py)
NOTE: this script needs the dataset images, which are not part of the repository; it has not been run by the author of this
change because those images were not available. Check the printed accuracy against performance_metrics.csv.
"""
import argparse, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from services.engine import TorchEngine  # noqa: E402
from services.preprocessing import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=config.TEST_PREDICTIONS_CSV)
    a = ap.parse_args()
    manifest = pd.read_csv(config.SPLIT_MANIFEST_CSV)
    test = manifest[manifest.split == "test"].reset_index(drop=True)
    engine = TorchEngine(config.MODEL_PATH, config.CLASSES)
    rows = []
    for i, r in test.iterrows():
        name = Path(str(r["path"]).replace("\\", "/")).name
        f = a.images_root / str(r["patient_id"]) / name
        if not f.is_file():
            sys.exit(f"Image not found: {f}  (check --images-root)")
        _, _, x = prepare(f.read_bytes())
        probs = np.asarray(engine.analyze(x)[0], dtype=float).reshape(-1)
        rows.append({"path": str(f), "patient_id": r["patient_id"], "true_label": r["label"],
                     "predicted_label": config.CLASSES[int(probs.argmax())], **{f"prob_{c}": p for c, p in zip(config.CLASSES, probs)}})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(test)}")
    out = pd.DataFrame(rows)
    acc = float((out.true_label == out.predicted_label).mean())
    if a.out.exists():
        shutil.copy(a.out, a.out.with_suffix(".csv.bak"))
    out.to_csv(a.out, index=False)
    print(f"Wrote {a.out}  ({len(out)} images, accuracy {acc:.4f}). Previous file saved as .bak")


if __name__ == "__main__":
    main()
