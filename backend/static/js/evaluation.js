(function () {
  const E = window.EVAL, M = window.MLD, m = E.metrics, classes = m.classes, tc = () => M.themeColors();
  const colors = classes.map(M.color);

  /* ---- confusion matrix (HTML heat-table) ---- */
  const table = document.getElementById("cmTable");
  function drawCM(norm) {
    const cm = norm ? m.confusion_matrix_normalised : m.confusion_matrix;
    let h = "<thead><tr><th></th>" + classes.map((c) => "<th>" + M.esc(c) + "</th>").join("") + "</tr></thead><tbody>";
    classes.forEach((rowName, i) => {
      h += '<tr><th class="rowhead">' + M.esc(rowName) + "</th>";
      classes.forEach((_, j) => {
        const raw = m.confusion_matrix[i][j], frac = m.confusion_matrix_normalised[i][j];
        const label = norm ? (frac * 100).toFixed(1) + "%" : raw;
        h += '<td class="' + (i === j ? "diag " : "") + (frac > 0.5 ? "hi" : "") + '" style="--v:' + frac.toFixed(3) + '" title="True ' + M.esc(rowName) + " → predicted " + M.esc(classes[j]) + ": " + raw + " images (" + (frac * 100).toFixed(1) + '%)">' +
             label + (norm ? "<small>" + raw + "</small>" : "") + "</td>";
      });
      h += "</tr>";
    });
    table.innerHTML = h + "</tbody>";
  }
  drawCM(false);
  const bC = document.getElementById("cmCounts"), bN = document.getElementById("cmNorm");
  function setMode(norm) { drawCM(norm); bC.className = "btn " + (norm ? "btn-light" : "btn-primary"); bN.className = "btn " + (norm ? "btn-primary" : "btn-light"); }
  bC.addEventListener("click", () => setMode(false)); bN.addEventListener("click", () => setMode(true));

  /* ---- bar charts ---- */
  const bar = (id, key, label) => M.chart(id, { type: "bar",
    data: { labels: classes, datasets: [{ label, data: classes.map((c) => m.per_class[c][key]), backgroundColor: colors, borderRadius: 8 }] },
    options: { scales: M.barScales(1), plugins: { legend: { display: false } } } });
  bar("precChart", "precision", "Precision"); bar("recChart", "recall", "Recall"); bar("f1Chart", "f1", "F1-score");
  M.chart("accChart", { type: "bar",
    data: { labels: classes.concat(["Overall"]), datasets: [{ label: "Accuracy",
      data: classes.map((c) => m.per_class[c].accuracy_ovr).concat([m.overall.accuracy]),
      backgroundColor: colors.concat(["#0b2a4a"]), borderRadius: 8 }] },
    options: { scales: M.barScales(1), plugins: { legend: { display: false },
      tooltip: { callbacks: { label: (c) => (c.dataIndex < classes.length ? "One-vs-rest accuracy: " : "Overall accuracy: ") + (c.raw * 100).toFixed(2) + "%" } } } } });

  /* ---- training curves ---- */
  const H = E.history;
  if (H) {
    const line = (id, data, label, color, isAcc) => M.chart(id, { type: "line",
      data: { labels: H.epochs, datasets: [{ label, data, borderColor: color, backgroundColor: color + "33", fill: true, tension: .25, pointRadius: 3 }] },
      options: { scales: { x: { title: { display: true, text: "Epoch", color: tc().muted }, grid: { display: false }, ticks: { color: tc().muted } },
                           y: { beginAtZero: false, max: isAcc ? 1 : undefined, grid: { color: tc().grid }, ticks: { color: tc().muted } } },
                 plugins: { legend: { display: false } } } });
    line("trAcc", H.train_accuracy, "Training accuracy", "#2563eb", true);
    line("vaAcc", H.validation_accuracy, "Validation accuracy", "#0e9aa7", true);
    line("trLoss", H.train_loss, "Training loss", "#f59e0b", false);
    line("vaLoss", H.validation_loss, "Validation loss", "#e11d48", false);
  }
})();
