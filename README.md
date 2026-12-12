# Multi-Lung Disease Detection System

A Flask web application around a trained **EfficientNet-B0** (PyTorch / timm) classifier. It classifies a **lung CT slice** into five classes —
**COVID-19, Normal, Pneumonia, Tuberculosis, Lung Cancer** — shows the model's probability for every class, explains the decision with Grad-CAM,
and stores results in SQLite.

> **Experimental research tool — not a medical diagnosis.** It was trained on CT slices only (not chest X-rays), on small public datasets, and has not been clinically validated.

## Features

| Page | What it does |
|---|---|
| **Dashboard** | Model status, number of saved predictions, test accuracy, latest prediction, prediction distribution, per-class F1, dataset distribution, recent history. |
| **Disease Detection** | Drag-and-drop / browse upload, preview, validation, analysis with the real model, 5 probabilities (bars + chart), Grad-CAM, **Generate Complete Case Report**, *Save Prediction*, *View Detailed Results*. The last result is restored when you come back from the report. |
| **Model Evaluation** | Classification report (precision, recall/sensitivity, F1, specificity, ROC-AUC, support, macro and weighted averages), confusion matrix, accuracy / precision / recall / F1 charts, training and validation accuracy and loss graphs. |
| **Individual Disease Analysis** | Dropdown for each class: TP / FP / FN / TN, precision, recall, F1, specificity, sensitivity, support, three charts. |
| **Prediction History** | SQLite history with search, disease filter, date filter, detail view with stored image and Grad-CAM, delete (with confirmation), clear history (with confirmation). |
| **Case Report** | Complete, printable **web-page** report (15 sections) for a prediction: demo patient block, uploaded CT, predicted disease, confidence, disease information (description, symptoms, causes, CT features), Grad-CAM, real test-set metrics, confusion matrix, interpretation, limitations, conclusion, disclaimer. Opened with **Generate Complete Case Report** after a prediction; **Print Case Report** uses the browser's print dialog. No PDF viewer. |
| **Datasets** | The three datasets that were really used, with counts read from the split manifest, links, preprocessing and split tables. |
| **About Project** | Introduction, problem, objectives, methodology, **original EfficientNet-B0 architecture diagram**, technologies, algorithms, limitations, future scope. |
| **Settings** | Application / model / file-type / database information, light-dark-system theme, clear history. |

## Where the numbers come from (nothing is invented)

* **Predictions** — `models/best_model.pth` is loaded once at start-up (the model is never trained on start). Same preprocessing as training: CLAHE → 224×224 → ImageNet normalisation. The class order `COVID-19, Normal, Pneumonia, Tuberculosis, Lung Cancer` is verified against the checkpoint.
* **Evaluation** — computed with scikit-learn from `research/results_five_class/test_predictions.csv`: the model's own softmax outputs on the **held-out test patients**
  (732 images, 53 patients). The page also shows checks: the recomputed metrics are compared with `performance_metrics.csv` written by the training script. Training data is never used for these metrics.
* **Training graphs** — `training_history.csv`. **Dataset counts** — `split_manifest.csv`.
* If a result file is missing, the page shows **“Not available”** instead of a number.

The Evaluation page also states the weak points: Tuberculosis comes from only 10 patients (2 in the test set), each class (except the three from COVID-CT-MD) comes from a different dataset, and the near-perfect Tuberculosis / Lung Cancer scores may partly reflect source differences.

## Project structure

```
Multi-Lung-Disease-Detection-main/
├── start_project.bat            one-click Windows launcher (creates .venv, installs packages, opens browser)
├── models/best_model.pth        trained EfficientNet-B0 checkpoint (5 classes)
├── backend/
│   ├── app.py                   Flask app factory + start-up (model loaded once)
│   ├── config.py                paths, classes, limits
│   ├── routes/pages.py          HTML pages, /predict, /case-report[/<id>], /history/delete, /api/metrics
│   ├── routes/api.py            REST API (analyze, predictions, Grad-CAM images, settings; the original per-case PDF endpoint is kept but the website does not use it)
│   ├── services/                engine.py (PyTorch + Grad-CAM), preprocessing.py, db.py (SQLite), evaluation.py,
│   │                            project_info.py (datasets, training config), case_report.py + disease_info.py (Case Report), analysis.py, gradcam.py
│   ├── templates/               base, dashboard, detection, evaluation, disease_analysis, history, history_detail,
│   │                            datasets, about, case_report, settings, error
│   ├── static/                  css/style.css, js/*.js, images/efficientnet_b0_architecture.(png|svg)
│   ├── tools/                   make_architecture_diagram.py, reevaluate_test_set.py
│   ├── tests/                   test_backend.py, test_pages.py, ui_test.py (stub engine - test only)
│   └── data/                    predictions.db + stored images (created automatically)
└── research/                    your original training code, results, dataset notes (untouched), legacy_spa/ (previous UI)
```

## Run in VS Code (Windows)

1. **File → Open Folder…** and choose `Multi-Lung-Disease-Detection-main`. Install the *Python* extension if VS Code asks.
2. Open a terminal: **Terminal → New Terminal** (PowerShell) and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked:  Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
python backend\app.py
```

3. Open **http://127.0.0.1:5000/detect** (Ctrl+click the link in the terminal), upload a CT image, press **Analyze Image**, then **Generate Complete Case Report**.
4. Stop the server with `Ctrl+C`. If VS Code shows “Select interpreter”, press `Ctrl+Shift+P` → *Python: Select Interpreter* → choose `.venv`.

## Installation and run (Windows PowerShell)

Requirements: Python 3.9 – 3.12 (tick “Add python.exe to PATH”).

```powershell
cd path\to\Multi-Lung-Disease-Detection-main
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # if blocked:  Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
python backend\check_model.py           # optional: self-check of the REAL model on this computer
python backend\app.py
```

Open **http://127.0.0.1:5000** (the Dashboard). Or double-click `start_project.bat`. Stop with `Ctrl+C`.
Port, upload size, model path and results folder can be overridden in a `.env` file (copy `.env.example`).
The pages load Bootstrap and Chart.js from the jsDelivr CDN; for offline use see `backend\static\vendor\README.txt`.

## Model setup

* Put the checkpoint at `models\best_model.pth` (or set `MODEL_PATH` in `.env`). It must contain `model_state` and `classes` (as written by `train_five_class.py`).
* If it is missing or fails to load, the site still opens, a red banner explains why, and **analysis is disabled** — it never fabricates a result.
* The checkpoint's tensors were inspected: stem 3→32, 16 MBConv blocks in 7 stages, head 320→1280, classifier `Linear(1280→5)`.
  The architecture diagram follows this exactly; dropout is drawn as inactive because `train_five_class.py` passes no `drop_rate` (timm default 0.0).

## Dataset setup and training (your original pipeline, unchanged)

The datasets (all CT) are described on the **Datasets** page and in `research/DATASET_SOURCES.md`. The images themselves are not in this repository.

```powershell
pip install -r research\requirements_training.txt
python research\download_dataset.py              # COVID-CT-MD from Figshare (see script)
python research\convert_dataset.py               # DICOM -> lung-window PNG slices
python research\src\prepare_five_class.py        # adds Tuberculosis + Lung Cancer, patient-level split
python research\src\train_five_class.py --epochs 10 --batch-size 4
copy research\models_five_class\best_model.pth models\best_model.pth
```

Training writes `test_predictions.csv`, `training_history.csv`, `performance_metrics.csv` and `split_manifest.csv` into `research\results_five_class`; the website reads them.
Optionally regenerate `test_predictions.csv` from your processed test images with the current model:
`python backend\tools\reevaluate_test_set.py --images-root "D:\data\processed\images"` (needs the dataset images).

Rebuild the architecture diagram with `python backend\tools\make_architecture_diagram.py` (needs `pip install matplotlib`; not needed to run the website).

## Tests

```powershell
python backend\tests\test_backend.py     # 16 API tests (stub engine)
python backend\tests\test_pages.py       # 11 page / route / database / case-report tests (stub engine)
pip install playwright ; playwright install chromium
python backend\tests\ui_test.py          # browser test (needs Bootstrap CSS path, see the file header)
```

`backend\tests\stub_engine.py` is a **test-only stand-in** for the neural network; `app.py` never uses it, and if it is ever active every page shows a red “TEST STUB ENGINE” banner.

## Troubleshooting

| Problem | Fix |
|---|---|
| Red banner “model could not be loaded” | Read its text: missing `models\best_model.pth`, PyTorch not installed, or class-order mismatch. Run `python backend\check_model.py`. |
| `pip install torch` is slow / fails | PyTorch is large; use a stable connection or the CPU build from pytorch.org, then `pip install -r backend\requirements.txt`. |
| Charts are empty / “Chart.js could not be loaded” | No internet: download the two files described in `backend\static\vendor\README.txt`. |
| Case Report images say “Not available” | The image files of that prediction were deleted or Grad-CAM could not be computed; analyse the image again. |
| “Not available” on evaluation pages | `research\results_five_class\test_predictions.csv` (or another result file) is missing: run training or set `RESULTS_DIR`. |
| Port 5000 is busy | Set `PORT=5001` in `.env`. |
| Running scripts is blocked | `Set-ExecutionPolicy -Scope Process Bypass` |

## Limitations

* 2-D single-slice classifier; no DICOM/NIfTI upload and no 3-D volume analysis. Chest X-rays are outside the training distribution.
* Each class (except COVID-19 / Pneumonia / Normal, which share one dataset) comes from a different source and preprocessing, so the model may learn the source. Tuberculosis has 10 patients. Small test set, no external validation.
* Grad-CAM shows model attention, not confirmed lesions.
* Single-user local application without authentication; do not expose it to a network with real patient data.
