(function () {
  const D = window.DIS, M = window.MLD, m = D.metrics, classes = m.classes;
  const select = document.getElementById("diseaseSelect");
  const drawn = new Set();

  function draw(name) {
    const i = classes.indexOf(name), v = m.per_class[name];
    if (drawn.has(name)) return; drawn.add(name);
    const c = M.color(name), t = M.themeColors();
    M.chart("outcome-" + i, { type: "bar",
      data: { labels: ["TP", "FP", "FN", "TN"], datasets: [{ data: [v.tp, v.fp, v.fn, v.tn], backgroundColor: ["#16a34a", "#f59e0b", "#e11d48", "#64748b"], borderRadius: 8 }] },
      options: { scales: M.barScales(), plugins: { legend: { display: false } } } });
    M.chart("metric-" + i, { type: "bar",
      data: { labels: ["Precision", "Recall", "F1", "Specificity"], datasets: [{ data: [v.precision, v.recall, v.f1, v.specificity], backgroundColor: c, borderRadius: 8 }] },
      options: { scales: M.barScales(1), plugins: { legend: { display: false } } } });
    M.chart("split-" + i, { type: "doughnut",
      data: { labels: classes, datasets: [{ data: classes.map((k) => v.predicted_as[k]), backgroundColor: classes.map(M.color), borderColor: t.surface, borderWidth: 2 }] },
      options: { cutout: "55%", plugins: { legend: { position: "right", labels: { color: t.muted, boxWidth: 10, usePointStyle: true, font: { size: 11 } } } } } });
  }
  function show(name) {
    document.querySelectorAll(".disease-section").forEach((s) => { s.hidden = s.dataset.class !== name; });
    select.value = name;
    draw(name);   // charts are created when a section becomes visible (correct size)
    const url = new URL(window.location); url.searchParams.set("class", name); history.replaceState(null, "", url);
  }
  select.addEventListener("change", () => show(select.value));
  document.querySelectorAll("tr.row-link").forEach((tr) => tr.addEventListener("click", () => { show(tr.dataset.class); document.querySelector(".disease-section:not([hidden])").scrollIntoView({ behavior: "smooth" }); }));
  show(D.selected);
})();
