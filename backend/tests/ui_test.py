"""Browser test (Playwright/Chromium) of the multi-page website using the STUB engine.
Bootstrap CSS/JS-free layout is served from a local Bootstrap 5.3 copy and Chart.js is replaced by a recorder, because the
CDN is not reachable in the sandbox. Run: python backend/tests/ui_test.py  (needs: pip install playwright + chromium)"""
import io, json, os, subprocess, sys, time, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PORT = 5077; BASE = f"http://127.0.0.1:{PORT}"
SHOTS = Path(os.environ.get("SHOTS", "/tmp/shots")); SHOTS.mkdir(parents=True, exist_ok=True)
BOOT_CSS = os.environ.get("BOOTSTRAP_CSS", "/usr/local/lib/python3.12/dist-packages/mkdocs/themes/mkdocs/css/bootstrap.min.css")
MOCK_CHART = """window.Chart = function (canvas, cfg) { (window.__charts = window.__charts || []).push({ id: canvas.id, type: cfg.type,
  labels: cfg.data.labels, data: cfg.data.datasets.map(d => d.data) }); this.options = cfg.options || {}; this.destroy = function(){}; this.update = function(){}; };
window.Chart.defaults = { font: {}, color: '' };"""
results = []
def check(name, ok, extra=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{extra}]" if extra and not ok else ""))

def img_file(seed=3):
    p = Path(tempfile.gettempdir()) / f"ct_{seed}.png"
    rng = np.random.default_rng(seed); Image.fromarray(rng.normal(110, 40, (320, 300)).clip(0, 255).astype(np.uint8)).save(p); return str(p)

def main():
    from playwright.sync_api import sync_playwright
    srv = subprocess.Popen([sys.executable, str(HERE / "run_test_server.py"), str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                import urllib.request; urllib.request.urlopen(BASE + "/health" if False else BASE + "/api/health"); break
            except Exception: time.sleep(.2)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=False)
            errors = []
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
            def route(r):
                u = r.request.url
                if "bootstrap" in u and u.endswith(".css"): r.fulfill(path=BOOT_CSS, content_type="text/css")
                elif "chart.js" in u or "chart.umd" in u: r.fulfill(body=MOCK_CHART, content_type="application/javascript")
                else: r.continue_()
            ctx.route("**/cdn.jsdelivr.net/**", route)

            # ---- navigation: every sidebar item
            page.goto(BASE + "/dashboard")
            items = page.locator(".nav-item").all()
            check("sidebar has 9 items", len(items) == 9, str(len(items)))
            labels = [i.inner_text().strip() for i in items]
            for lab in labels:
                page.locator(".sidebar .nav-item", has_text=lab).first.click(); page.wait_for_load_state("networkidle")
                act = page.locator(".nav-item.active").inner_text().strip()
                check(f"nav → {lab}", act == lab and page.locator("h1").count() >= 1, act)
            check("no JS errors while navigating", not errors, "; ".join(errors[:3]))

            # ---- dashboard buttons
            page.goto(BASE + "/dashboard")
            for text, frag in [("Start Detection", "/detect"), ("View Evaluation", "/evaluation"), ("View History", "/history"), ("View Datasets", "/datasets")]:
                page.locator(".hero a", has_text=text).click(); page.wait_for_load_state("networkidle")
                check(f"dashboard button '{text}'", page.url.endswith(frag), page.url); page.goto(BASE + "/dashboard")
            charts = page.evaluate("window.__charts || []"); ids = [c["id"] for c in charts]
            check("dashboard charts (perf + dataset)", "perfChart" in ids and "dataChart" in ids, str(ids))
            perf = next(c for c in charts if c["id"] == "perfChart")
            check("perf chart has 5 F1 values", len(perf["data"][0]) == 5)
            page.screenshot(path=str(SHOTS / "dashboard.png"), full_page=True)

            # ---- detection
            page.goto(BASE + "/detect")
            check("Analyze disabled before upload", page.locator("#analyzeBtn").is_disabled())
            bad = Path(tempfile.gettempdir()) / "x.gif"; bad.write_bytes(b"GIF89a")
            page.set_input_files("#fileInput", str(bad))
            check("unsupported type message", "Unsupported" in page.locator("#uploadError").inner_text())
            big = Path(tempfile.gettempdir()) / "big.png"; big.write_bytes(b"\x89PNG" + b"0" * (11 * 1024 * 1024))
            page.set_input_files("#fileInput", str(big))
            check("oversize message", "too large" in page.locator("#uploadError").inner_text())
            page.set_input_files("#fileInput", img_file())
            page.wait_for_selector("#previewBox:not([hidden])")
            check("preview shown + Analyze enabled", page.locator("#analyzeBtn").is_enabled())
            page.click("#removeBtn")
            check("Remove image resets", page.locator("#previewBox").is_hidden() and page.locator("#analyzeBtn").is_disabled())
            # drag & drop
            page.evaluate("""() => { const dt = new DataTransfer(); const f = new File([new Uint8Array(2000)], 'drop.png', {type:'image/png'}); dt.items.add(f);
               document.getElementById('dropzone').dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true})); }""")
            check("drag-and-drop accepted a file", page.locator("#previewBox").is_visible() or "displayed" in page.locator("#uploadError").inner_text())
            page.click("#removeBtn") if page.locator("#removeBtn").is_visible() else None
            page.set_input_files("#fileInput", img_file(4)); page.wait_for_selector("#previewBox:not([hidden])")
            page.fill("#patientId", "UI-TEST")
            page.click("#analyzeBtn"); page.wait_for_selector("#resultBody:not([hidden])", timeout=20000)
            vals = [float(t.replace("%", "")) for t in page.locator("#probRows .v").all_inner_texts()]
            check("5 probabilities shown, sum≈100", len(vals) == 5 and abs(sum(vals) - 100) < 0.5, str(vals))
            pc = [c for c in page.evaluate("window.__charts") if c["id"] == "probChart"][-1]
            check("probability chart has 5 classes", len(pc["labels"]) == 5 and len(pc["data"][0]) == 5)
            check("predicted name equals the max probability", page.locator("#predName").inner_text() == pc["labels"][int(np.argmax(pc["data"][0]))])
            page.wait_for_function("document.getElementById('camOverlay').complete && document.getElementById('camOverlay').naturalWidth > 0")
            check("Grad-CAM overlay loaded", True)
            page.screenshot(path=str(SHOTS / "detect_result.png"), full_page=True)
            page.click("#saveBtn"); page.wait_for_function("document.getElementById('saveBtn').textContent.includes('Saved')")
            check("Save Prediction works", "Saved" in page.locator("#saveNote").inner_text())
            page.click("#detailsBtn"); page.wait_for_load_state("networkidle")
            check("View Detailed Results → detail page", "/history/" in page.url and page.locator("h1").inner_text().startswith("Prediction #"))
            page.screenshot(path=str(SHOTS / "detail.png"), full_page=True)
            page.goto(BASE + "/detect"); page.set_input_files("#fileInput", img_file(5)); page.click("#analyzeBtn"); page.wait_for_selector("#resultBody:not([hidden])")
            page.click("#historyBtn"); page.wait_for_load_state("networkidle")
            check("View History button", page.url.endswith("/history"))
            check("unsaved analysis not in history", page.locator("#historyTable tbody tr").count() == 1, str(page.locator("#historyTable tbody tr").count()))

            # ---- history: filters + delete
            page.goto(BASE + "/detect")
            for s in (6, 7):
                page.set_input_files("#fileInput", img_file(s)); page.click("#analyzeBtn"); page.wait_for_selector("#resultBody:not([hidden])")
                page.click("#saveBtn"); page.wait_for_function("document.getElementById('saveBtn').textContent.includes('Saved')")
                page.click("#removeBtn")
            page.goto(BASE + "/history"); n = page.locator("#historyTable tbody tr").count(); check("history lists 3 saved", n == 3, str(n))
            first_name = page.locator("#historyTable tbody tr").first.locator("td").nth(2).inner_text()
            page.fill("#fSearch", "ct_6"); page.click("#filterForm button[type=submit]"); page.wait_for_load_state("networkidle")
            check("search filter", page.locator("#historyTable tbody tr").count() == 1)
            page.goto(BASE + "/history?search=zzzz"); check("empty state on no match", page.locator(".empty").count() == 1)
            cls = page.evaluate("fetch('/api/predictions').then(r=>r.json()).then(j=>j.items[0].predicted_class)")
            page.goto(BASE + "/history"); page.select_option("#fDisease", cls); page.wait_for_load_state("networkidle")
            check("disease filter (auto-submit)", page.locator("#historyTable tbody tr").count() >= 1 and cls in page.locator("#historyTable").inner_text())
            page.goto(BASE + "/history"); page.fill("#fFrom", "2999-01-01"); page.dispatch_event("#fFrom", "change"); page.wait_for_load_state("networkidle")
            check("date filter (from future → none)", page.locator("#historyTable").count() == 0)
            page.goto(BASE + "/history")
            page.locator(".js-delete").first.click(); page.wait_for_selector("#confirmDialog[open]")
            page.click("#confirmCancel"); check("delete → Cancel keeps entry", page.locator("#historyTable tbody tr").count() == 3)
            page.locator(".js-delete").first.click(); page.wait_for_selector("#confirmDialog[open]"); page.click("#confirmOk")
            page.wait_for_function("document.querySelectorAll('#historyTable tbody tr').length === 2", timeout=8000); check("delete → Confirm removes entry", True)
            page.click("#clearAllBtn"); page.wait_for_selector("#confirmDialog[open]"); page.click("#confirmOk")
            page.wait_for_selector(".empty", timeout=8000); check("Clear history works", page.locator("#historyTable").count() == 0)

            # ---- evaluation + disease analysis
            page.goto(BASE + "/evaluation")
            ids = [c["id"] for c in page.evaluate("window.__charts")]
            check("evaluation has 8 charts", all(i in ids for i in ["accChart", "precChart", "recChart", "f1Chart", "trAcc", "vaAcc", "trLoss", "vaLoss"]), str(ids))
            cells = page.locator("#cmTable td").all_inner_texts(); check("confusion matrix 5x5", len(cells) == 25)
            check("matrix total = 732", sum(int(c) for c in cells) == 732)
            page.click("#cmNorm"); check("normalised matrix toggle", "%" in page.locator("#cmTable td").first.inner_text())
            page.screenshot(path=str(SHOTS / "evaluation.png"), full_page=True)
            page.goto(BASE + "/disease-analysis")
            for cls in ["Pneumonia", "Lung Cancer", "COVID-19", "Tuberculosis", "Normal"]:
                page.select_option("#diseaseSelect", cls)
                vis = page.locator(".disease-section:not([hidden])"); 
                check(f"dropdown → {cls}", vis.count() == 1 and vis.get_attribute("data-class") == cls)
            page.select_option("#diseaseSelect", "Tuberculosis")
            check("TB section shows few-patients warning", "very few patients" in page.locator(".disease-section:not([hidden])").inner_text())
            page.screenshot(path=str(SHOTS / "disease.png"), full_page=True)

            # ---- datasets / about / settings
            page.goto(BASE + "/datasets")
            links = page.locator("a[target=_blank]").evaluate_all("els => els.map(e => e.href)")
            check("dataset external links present and https", len(links) == 6 and all(l.startswith("https://") for l in links), str(links))
            page.screenshot(path=str(SHOTS / "datasets.png"), full_page=True)
            page.goto(BASE + "/about")
            check("About page has all project sections", page.locator(".about-section").count() == 8)
            check("workflow illustration loads", page.locator(".about-hero-visual img").evaluate("img => img.complete && img.naturalWidth >= 1200"))
            check("architecture image loads", page.locator(".arch-img").evaluate("img => img.complete && img.naturalWidth > 1000"))
            page.set_viewport_size({"width": 390, "height": 844})
            check("About page fits mobile width", page.locator("body").evaluate("el => el.scrollWidth <= el.clientWidth"))
            page.set_viewport_size({"width": 1440, "height": 900})
            page.screenshot(path=str(SHOTS / "about.png"), full_page=True)
            page.goto(BASE + "/settings"); page.check("input[name=theme][value=dark]")
            check("theme → dark", page.get_attribute("html", "data-theme") == "dark")
            page.screenshot(path=str(SHOTS / "settings_dark.png"), full_page=True)
            page.goto(BASE + "/dashboard"); check("theme persists across pages", page.get_attribute("html", "data-theme") == "dark")
            page.click("#themeToggle"); check("topbar toggle → light", page.get_attribute("html", "data-theme") == "light")
            page.goto(BASE + "/settings"); page.check("input[name=theme][value=light]")

            # ---- prediction -> Complete Case Report workflow
            page.goto(BASE + "/detect")
            page.set_input_files("#fileInput", img_file(21)); page.click("#analyzeBtn"); page.wait_for_selector("#resultBody:not([hidden])")
            pred_name = page.locator("#predName").inner_text(); pred_conf = page.locator("#confText").inner_text()
            btn = page.locator("#caseReportBtn")
            check("'Generate Complete Case Report' button shown", btn.is_visible() and "Generate Complete Case Report" in btn.inner_text())
            btn.click(); page.wait_for_load_state("networkidle")
            check("opens /case-report/<id>", "/case-report/" in page.url, page.url)
            heads = page.locator(".rpt-h h2").all_inner_texts()
            check("report has all 15 sections", len(heads) == 15, str(len(heads)))
            check("report shows the predicted class", pred_name in page.locator("#caseReport").inner_text())
            rep_conf = page.locator(".rpt-conf .conf-ring b").inner_text()
            check("report confidence equals detection result", rep_conf == pred_conf, f"{rep_conf} vs {pred_conf}")
            page.wait_for_function("[...document.querySelectorAll('#caseReport img')].every(i => i.complete)")
            imgs = page.evaluate("[...document.querySelectorAll('#caseReport img')].map(i => [i.alt, i.naturalWidth])")
            check("uploaded CT + Grad-CAM images loaded", all(w > 0 for _, w in imgs) and len(imgs) >= 8, str(imgs[:3]))
            check("no PDF viewer / embed / iframe / canvas", page.locator("iframe, embed, object, canvas").count() == 0)
            check("PDF not mentioned in navigation", "PDF" not in page.locator(".sidebar").inner_text())
            check("demo-data label present", "Sample / demo data" in page.inner_text("#caseReport"))
            check("disclaimer present", "cannot replace" in page.inner_text("#caseReport").lower())
            check("Case Report nav item active", page.locator(".nav-item.active").inner_text().strip() == "Case Report")
            page.evaluate("(() => { window.__printed = 0; window.print = () => { window.__printed++; }; })()")
            page.click("#printBtn"); page.click("#printBtn2")
            check("Print Case Report triggers browser printing", page.evaluate("window.__printed") == 2, str(page.evaluate("window.__printed")))
            page.screenshot(path=str(SHOTS / "case_report.png"), full_page=True)
            page.emulate_media(media="print")
            check("print layout hides sidebar/topbar/buttons", not page.locator("#sidebar").is_visible() and not page.locator(".topbar").is_visible() and not page.locator("#printBtn").is_visible())
            page.screenshot(path=str(SHOTS / "case_report_print.png"), full_page=True)
            page.emulate_media(media="screen")
            page.locator(".rpt-toolbar a", has_text="Back to Disease Detection").first.click(); page.wait_for_load_state("networkidle")
            check("back link returns to prediction page", page.url.endswith("/detect"))
            page.wait_for_selector("#resultBody:not([hidden])", timeout=8000)
            check("previous prediction restored on return", page.locator("#predName").inner_text() == pred_name)
            check("restored result still offers the case report", page.locator("#caseReportBtn").get_attribute("href").startswith("/case-report/"))
            page.goto(BASE + "/case-report"); check("Case Report hub works with no id", page.locator(".rpt-h h2").count() == 15)
            check("old /view-pdf redirects to case report", page.goto(BASE + "/view-pdf").url.endswith("/case-report"))
            page.goto(BASE + "/detect"); page.evaluate("sessionStorage.clear()"); page.reload()
            page.set_input_files("#fileInput", img_file(22)); page.click("#analyzeBtn"); page.wait_for_selector("#resultBody:not([hidden])")
            page.click("#saveBtn"); page.wait_for_function("document.getElementById('saveBtn').textContent.includes('Saved')")
            page.goto(BASE + "/history"); page.locator("a[href^='/case-report/']").first.click(); page.wait_for_load_state("networkidle")
            check("history → case report link", "/case-report/" in page.url)

            # ---- mobile
            m = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, device_scale_factor=2)
            m.route("**/cdn.jsdelivr.net/**", route)
            mp = m.new_page(); merr = []; mp.on("pageerror", lambda e: merr.append(str(e)))
            mp.goto(BASE + "/dashboard")
            check("mobile: sidebar hidden", not mp.locator("#sidebar").is_visible() or mp.evaluate("document.getElementById('sidebar').getBoundingClientRect().right <= 0"))
            mp.click("#sidebarToggle"); mp.wait_for_timeout(350)
            check("mobile: menu opens", mp.evaluate("document.getElementById('sidebar').getBoundingClientRect().left >= 0"))
            mp.screenshot(path=str(SHOTS / "mobile_menu.png"))
            mp.click(".nav-item[data-nav=evaluation]"); mp.wait_for_load_state("networkidle")
            check("mobile: nav works", mp.url.endswith("/evaluation"))
            for path in ["/dashboard", "/detect", "/evaluation", "/history", "/datasets", "/about", "/settings", "/disease-analysis", "/case-report"]:
                mp.goto(BASE + path); mp.wait_for_load_state("networkidle")
                over = mp.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check(f"mobile: no horizontal page scroll {path}", over <= 1, str(over))
            rid = page.evaluate("fetch('/api/predictions').then(r=>r.json()).then(j=>j.items[0].id)")
            mp.goto(BASE + f"/case-report/{rid}"); mp.wait_for_load_state("networkidle")
            check("mobile: case report has no horizontal scroll", mp.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 1)
            mp.screenshot(path=str(SHOTS / "mobile_case_report.png"), full_page=True)
            mp.goto(BASE + "/dashboard"); mp.screenshot(path=str(SHOTS / "mobile_dashboard.png"), full_page=True)
            check("no JS errors (mobile)", not merr, "; ".join(merr[:3]))
            check("no JS errors overall", not errors, "; ".join(errors[:3]))
            browser.close()
    finally:
        srv.terminate()
    print(f"\n{sum(results)}/{len(results)} checks passed"); sys.exit(0 if all(results) else 1)

main()
