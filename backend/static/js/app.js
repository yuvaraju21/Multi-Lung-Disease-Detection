/* Shared helpers for every page. No framework; Bootstrap is used for CSS only. */
(function () {
  "use strict";
  const root = document.documentElement;
  const MLD = (window.MLD = window.MLD || {});

  /* ---------- theme ---------- */
  MLD.getTheme = function () { try { return localStorage.getItem("mld-theme") || "light"; } catch (e) { return "light"; } };
  MLD.applyTheme = function (choice) {
    try { localStorage.setItem("mld-theme", choice); } catch (e) {}
    const dark = choice === "dark" || (choice === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    root.setAttribute("data-theme", dark ? "dark" : "light");
    root.setAttribute("data-bs-theme", dark ? "dark" : "light");
    document.dispatchEvent(new CustomEvent("mld:theme", { detail: { dark } }));
  };
  const themeBtn = document.getElementById("themeToggle");
  if (themeBtn) themeBtn.addEventListener("click", () => {
    MLD.applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });
  if (window.matchMedia) {
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (MLD.getTheme() === "system") MLD.applyTheme("system"); });
  }

  /* ---------- mobile sidebar ---------- */
  const toggle = document.getElementById("sidebarToggle");
  const backdrop = document.getElementById("sidebarBackdrop");
  function setSidebar(open) {
    document.body.classList.toggle("sidebar-open", open);
    if (backdrop) backdrop.hidden = !open;
    if (toggle) toggle.setAttribute("aria-expanded", String(open));
  }
  if (toggle) toggle.addEventListener("click", () => setSidebar(!document.body.classList.contains("sidebar-open")));
  if (backdrop) backdrop.addEventListener("click", () => setSidebar(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setSidebar(false); });
  document.querySelectorAll(".nav-item").forEach((a) => a.addEventListener("click", () => setSidebar(false)));
  window.addEventListener("resize", () => { if (window.innerWidth >= 992) setSidebar(false); });

  /* ---------- toasts ---------- */
  MLD.toast = function (message, kind) {
    const stack = document.getElementById("toastStack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = "toast-x " + (kind || "info");
    el.setAttribute("role", kind === "error" ? "alert" : "status");
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => el.remove(), kind === "error" ? 7000 : 4000);
  };

  /* ---------- confirmation dialog (native <dialog>) ---------- */
  MLD.confirm = function (title, text, okLabel) {
    const dlg = document.getElementById("confirmDialog");
    document.getElementById("confirmTitle").textContent = title;
    document.getElementById("confirmText").textContent = text;
    document.getElementById("confirmOk").textContent = okLabel || "Delete";
    return new Promise((resolve) => {
      const done = () => { dlg.removeEventListener("close", done); resolve(dlg.returnValue === "ok"); };
      dlg.returnValue = "cancel";
      dlg.addEventListener("close", done);
      if (typeof dlg.showModal === "function") dlg.showModal();
      else { dlg.removeEventListener("close", done); resolve(window.confirm(title + "\n" + text)); }
    });
  };

  /* ---------- fetch helper ---------- */
  MLD.api = async function (url, options) {
    let res;
    try { res = await fetch(url, options); }
    catch (e) { throw new Error("Could not reach the server. Is the Flask app still running?"); }
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON body */ }
    if (!res.ok) throw new Error((data && data.error) || ("Request failed (" + res.status + ")."));
    return data;
  };

  /* ---------- formatting ---------- */
  MLD.pct = (x, d) => (x === null || x === undefined ? "Not available" : (x * 100).toFixed(d === undefined ? 1 : d) + "%");
  MLD.num = (x, d) => (x === null || x === undefined ? "Not available" : Number(x).toFixed(d === undefined ? 3 : d));
  MLD.color = (name) => (MLD.colors && MLD.colors[name]) || "#2563eb";
  MLD.esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------- Chart.js helpers ---------- */
  MLD.chartsAvailable = () => typeof window.Chart !== "undefined";
  const live = new Map();   // canvas id -> Chart
  function cssVar(name) { return getComputedStyle(root).getPropertyValue(name).trim(); }
  MLD.themeColors = () => ({ text: cssVar("--text"), muted: cssVar("--muted"), grid: cssVar("--grid"), surface: cssVar("--surface") });

  MLD.chart = function (id, config) {
    const canvas = document.getElementById(id);
    if (!canvas) return null;
    const box = canvas.parentElement;
    if (!MLD.chartsAvailable()) { box.classList.add("no-chart"); return null; }
    box.classList.remove("no-chart");
    if (live.has(id)) { live.get(id).destroy(); live.delete(id); }
    const c = MLD.themeColors();
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = c.muted;
    config.options = Object.assign({ responsive: true, maintainAspectRatio: false }, config.options || {});
    const chart = new Chart(canvas, config);
    live.set(id, chart);
    return chart;
  };
  MLD.barScales = (max, title) => {
    const c = MLD.themeColors();
    return { x: { grid: { display: false }, ticks: { color: c.muted } },
             y: { beginAtZero: true, max: max, grid: { color: c.grid }, ticks: { color: c.muted }, title: title ? { display: true, text: title, color: c.muted } : undefined } };
  };
  /* re-colour charts when the theme changes */
  document.addEventListener("mld:theme", () => {
    const c = MLD.themeColors();
    live.forEach((chart) => {
      if (!chart || !chart.options) return;
      Chart.defaults.color = c.muted;
      Object.values(chart.options.scales || {}).forEach((s) => {
        if (s.grid && s.grid.display !== false) s.grid.color = c.grid;
        if (s.ticks) s.ticks.color = c.muted;
        if (s.title) s.title.color = c.muted;
      });
      if (chart.options.plugins && chart.options.plugins.legend && chart.options.plugins.legend.labels) chart.options.plugins.legend.labels.color = c.muted;
      chart.update();
    });
  });
  MLD.noChartMessage = "Charts need Chart.js, which could not be loaded (no internet?). See static/vendor/README.txt to use a local copy.";
  document.querySelectorAll(".chart-fallback").forEach((el) => { el.textContent = MLD.noChartMessage; });
})();
