(function () {
  const D = window.DASH, M = window.MLD, classes = M.classes, c = () => M.themeColors();
  if (D.total) M.chart("distChart", { type: "doughnut",
    data: { labels: classes, datasets: [{ data: classes.map((k) => D.byClass[k] || 0), backgroundColor: classes.map(M.color), borderColor: c().surface, borderWidth: 3 }] },
    options: { cutout: "62%", plugins: { legend: { position: "bottom", labels: { color: c().muted, usePointStyle: true } } } } });
  if (D.metrics) M.chart("perfChart", { type: "bar",
    data: { labels: classes, datasets: [{ label: "F1-score", data: classes.map((k) => D.metrics.per_class[k].f1), backgroundColor: classes.map(M.color), borderRadius: 8 }] },
    options: { scales: M.barScales(1), plugins: { legend: { display: false } } } });
  if (D.splits) {
    const col = { train: "#2563eb", validation: "#0e9aa7", test: "#f59e0b" };
    M.chart("dataChart", { type: "bar",
      data: { labels: classes, datasets: D.splits.splits.map((s) => ({ label: s[0].toUpperCase() + s.slice(1), data: classes.map((k) => D.splits.images[s][k]), backgroundColor: col[s] })) },
      options: { scales: (() => { const sc = M.barScales(); sc.x.stacked = true; sc.y.stacked = true; return sc; })(),
        plugins: { legend: { position: "bottom", labels: { color: c().muted } } } } });
  }
})();
