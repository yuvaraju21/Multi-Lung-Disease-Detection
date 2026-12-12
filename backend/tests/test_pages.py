"""Tests for the multi-page website (stub engine, temp database). Run: python backend/tests/test_pages.py"""
import io, os, sys, tempfile, unittest, json
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="lung_pages_")
os.environ["DATA_DIR"] = TMP
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image
import config
from app import create_app
from services import db, evaluation
from stub_engine import StubEngine


def png(seed=1):
    rng = np.random.default_rng(seed)
    b = io.BytesIO(); Image.fromarray(rng.normal(110, 35, (260, 300)).clip(0, 255).astype(np.uint8)).save(b, "PNG"); return b.getvalue()


def metrics_for(cls):
    return evaluation.get_metrics()["per_class"][cls]


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(engine=StubEngine()); cls.c = cls.app.test_client()

    def predict(self, data=None, name="scan.png"):
        return self.c.post("/predict", data={"ct_image": (io.BytesIO(data or png()), name), "patient_id": "P1"}, content_type="multipart/form-data")

    def test_01_all_pages_render(self):
        for path in ["/", "/dashboard", "/detect", "/evaluation", "/disease-analysis", "/disease-analysis?class=Tuberculosis",
                     "/history", "/datasets", "/about", "/case-report", "/settings"]:
            r = self.c.get(path); self.assertEqual(r.status_code, 200, path)
            self.assertIn(b"sidebar", r.data)
        self.assertEqual(self.c.get("/nope").status_code, 404)
        self.assertEqual(self.c.get("/history/9999").status_code, 404)

    def test_02_nav_has_nine_working_items(self):
        html = self.c.get("/dashboard").data.decode()
        for label in ["Dashboard", "Disease Detection", "Model Evaluation", "Individual Disease Analysis", "Prediction History", "Case Report", "Datasets", "About Project", "Settings"]:
            self.assertIn(label, html)
        self.assertNotIn("Download PDF", html)
        self.assertNotIn("View PDF", html)
        self.assertEqual(html.count('class="nav-item active"'), 1)

    def test_03_evaluation_is_real(self):
        m = self.c.get("/api/metrics").get_json()["test_metrics"]
        self.assertTrue(m["available"]); self.assertEqual(sum(map(sum, m["confusion_matrix"])), m["overall"]["support"])
        self.assertEqual(m["checks"]["argmax_mismatches"], 0); self.assertTrue(m["checks"]["agrees_with_training_script"])
        for c in m["classes"]:
            v = m["per_class"][c]; self.assertEqual(v["tp"] + v["fp"] + v["fn"] + v["tn"], m["overall"]["support"])

    def test_04_predict_save_history_delete(self):
        r = self.predict(); self.assertEqual(r.status_code, 201, r.data); rec = r.get_json()
        self.assertAlmostEqual(sum(rec["probabilities"].values()), 100, delta=0.2); self.assertEqual(set(rec["probabilities"]), set(config.CLASSES))
        self.assertEqual(rec["detail_url"], f"/history/{rec['id']}")
        restored = self.c.get(f"/api/predictions/{rec['id']}").get_json()
        self.assertEqual(restored["detail_url"], rec["detail_url"])
        self.assertNotIn(b"scan.png", self.c.get("/history").data)            # not saved yet
        self.assertEqual(self.c.post(f"/history/save/{rec['id']}").status_code, 200)
        h = self.c.get("/history").data; self.assertIn(b"scan.png", h)
        self.assertEqual(self.c.get(f"/history/{rec['id']}").status_code, 200)
        self.assertEqual(self.c.get(rec["urls"]["original"]).status_code, 200)
        self.assertEqual(self.c.post("/history/delete", json={"id": rec["id"]}).status_code, 200)
        self.assertEqual(self.c.post("/history/delete", json={"id": rec["id"]}).status_code, 404)

    def test_05_validation(self):
        self.assertEqual(self.c.post("/predict", data={}, content_type="multipart/form-data").status_code, 400)
        self.assertEqual(self.predict(b"not an image", "x.png").status_code, 400)
        self.assertEqual(self.predict(png(), "x.gif").status_code, 400)
        self.assertEqual(self.c.post("/history/delete", json={"id": "abc"}).status_code, 400)
        self.assertEqual(self.c.post("/history/delete", json={"all": True}).status_code, 400)
        self.assertEqual(self.c.post("/history/save/99999").status_code, 404)

    def test_06_filters_and_clear(self):
        ids = []
        for i, n in enumerate(["alpha.png", "beta.png", "gamma.png"]):
            rec = self.predict(png(i + 5), n).get_json(); self.c.post(f"/history/save/{rec['id']}"); ids.append(rec)
        self.assertIn(b"beta.png", self.c.get("/history?search=beta").data); self.assertNotIn(b"alpha.png", self.c.get("/history?search=beta").data)
        cls = ids[0]["predicted_class"]
        self.assertIn(b"alpha.png", self.c.get("/history?disease=" + cls).data)
        self.assertNotIn(b"alpha.png", self.c.get("/history?from=2999-01-01").data)
        self.assertIn(b"alpha.png", self.c.get("/history?from=2000-01-01&to=2999-01-01").data)
        self.assertEqual(self.c.post("/history/delete", json={"all": True, "confirm": "yes"}).get_json()["all"], True)
        self.assertEqual(db.stats()["total"], 0)

    def test_07_case_report_workflow(self):
        rec = self.predict(png(11), "workflow.png").get_json()                  # unsaved prediction -> report still works
        r = self.c.get(f"/case-report/{rec['id']}"); self.assertEqual(r.status_code, 200)
        html = r.data.decode()
        for n, title in enumerate(["Project Overview", "Patient Case Information", "Clinical Background", "Chest CT Image Analysis", "AI Model Prediction",
                                   "Predicted Disease", "Prediction Confidence", "Individual Disease Information", "Image Analysis Explanation",
                                   "Grad-CAM Visualization", "Model Evaluation Results", "Accuracy, Precision, Recall, F1-score and Specificity",
                                   "Confusion Matrix", "Clinical Interpretation and Limitations", "Conclusion"], 1):
            self.assertIn(f'<span class="rpt-n">{n}</span><h2>{title}</h2>', html, title)
        self.assertIn(rec["predicted_class"], html); self.assertIn(f"{rec['confidence']:.2f}%", html)
        self.assertIn(f"/api/predictions/{rec['id']}/image/original", html); self.assertIn(f"/api/predictions/{rec['id']}/gradcam/", html)
        self.assertIn("cannot replace", html.lower()); self.assertIn("Print Case Report", html); self.assertIn("Back to Disease Detection", html)
        self.assertIn("Sample / demo data", html)
        for bad in ("<iframe", "<embed", "<object", "pdf.js", "pdfjs", "application/pdf", ".pdf"):
            self.assertNotIn(bad, html, bad)
        self.assertEqual(self.c.get("/case-report/999999").status_code, 404)
        self.assertEqual(self.c.get("/report.pdf").status_code, 404)
        self.assertEqual(self.c.get("/view-pdf").status_code, 301)
        self.assertTrue(self.c.get("/view-pdf").headers["Location"].endswith("/case-report"))
        self.assertIn("Generate Complete Case Report", self.c.get("/detect").data.decode())
        self.assertIn("Start Detection", self.c.get("/case-report").data.decode())      # hub without a selected case

    def test_07b_all_five_classes_in_case_report(self):
        expect = {"COVID-19": "Ground-glass", "Pneumonia": "Air bronchograms", "Tuberculosis": "Cavities", "Lung Cancer": "Spiculated", "Normal": "No nodules"}
        for cls, marker in expect.items():
            probs = {c: 2.0 for c in config.CLASSES}; probs[cls] = 92.0
            rid = db.insert_prediction(patient_id="T", filename=f"{cls}.png", width=10, height=10, predicted_class=cls, confidence=92.0,
                                       probabilities=probs, cams={}, model_name="m", model_file="f", engine="torch", saved=1)
            html = self.c.get(f"/case-report/{rid}").data.decode()
            self.assertIn(marker, html, cls); self.assertIn("Common symptoms", html); self.assertIn("Causes and risk factors", html)
            self.assertIn("General CT imaging characteristics", html)
            cm = metrics_for(cls); self.assertIn(f"{cm['support']} {cls} images", html)
            db.delete_prediction(rid)

    def test_07c_close_call_wording(self):
        probs = {c: 5.0 for c in config.CLASSES}; probs["Normal"] = 40.0; probs["Pneumonia"] = 35.0
        rid = db.insert_prediction(patient_id="", filename="c.png", width=1, height=1, predicted_class="Normal", confidence=40.0, probabilities=probs,
                                   cams={}, model_name="m", model_file="f", engine="torch", saved=0)
        html = self.c.get(f"/case-report/{rid}").data.decode()
        self.assertIn("close call", html); self.assertIn("Low", html); self.assertIn("Not yet (temporary result)", html)

    def test_08_missing_results_show_not_available(self):
        orig = config.TEST_PREDICTIONS_CSV
        try:
            config.TEST_PREDICTIONS_CSV = Path(TMP) / "missing.csv"; evaluation._cache.clear()
            rid = db.insert_prediction(patient_id="", filename="m.png", width=1, height=1, predicted_class="Normal", confidence=80.0,
                                       probabilities={c: (80.0 if c == "Normal" else 5.0) for c in config.CLASSES}, cams={}, model_name="m", model_file="f", engine="torch", saved=1)
            self.assertEqual(self.c.get(f"/case-report/{rid}").status_code, 200)
            self.assertIn(b"Not available", self.c.get(f"/case-report/{rid}").data)
            for p in ["/dashboard", "/evaluation", "/disease-analysis", "/about"]:
                self.assertEqual(self.c.get(p).status_code, 200, p)
            self.assertIn(b"Not available", self.c.get("/dashboard").data)
        finally:
            config.TEST_PREDICTIONS_CSV = orig; evaluation._cache.clear()

    def test_09_dataset_links(self):
        html = self.c.get("/datasets").data.decode()
        for u in ["https://doi.org/10.1038/s41597-021-00900-3", "https://doi.org/10.7937/K9/TCIA.2015.A6V7JIWX", "https://www.kaggle.com/datasets/damianhan/nifti-dataset"]:
            self.assertIn(u, html)
        self.assertEqual(html.count('target="_blank" rel="noopener noreferrer"'), 6)   # 3 + 1 + 2 links

    def test_10_about_page_has_full_project_overview(self):
        html = self.c.get("/about").data.decode()
        self.assertIn('class="about-hero"', html)
        self.assertIn("How an image moves through the system", html)
        self.assertIn("Three sources, five labels", html)
        self.assertIn("What the test results say", html)
        self.assertIn("Known limitations", html)
        self.assertIn("/static/images/about_pipeline.svg", html)
        self.assertIn("/static/images/efficientnet_b0_architecture.svg", html)
        for section in ["overview", "workflow", "data", "method", "results", "architecture", "technology", "limitations"]:
            self.assertIn(f'href="#{section}"', html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
