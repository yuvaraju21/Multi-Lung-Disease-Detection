
(function () {
  const M = window.MLD, $ = (id) => document.getElementById(id);
  const MAX = M.maxUploadMb * 1024 * 1024, OK_EXT = ["png", "jpg", "jpeg"];
  let file = null, record = null, previewUrl = null, busy = false;

  const dz = $("dropzone"), input = $("fileInput"), analyze = $("analyzeBtn");
  const show = (el, on) => { el.hidden = !on; };

  function setError(msg) {
    const e = $("uploadError");
    e.textContent = msg || "";
    show(e, !!msg);
  }

  const KEY = "mld-last-prediction";

  function reset() {
    file = null;
    record = null;

    try {
      sessionStorage.removeItem(KEY);
    } catch (e) {}

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;

    input.value = "";
    show($("previewBox"), false);
    setError("");
    analyze.disabled = true;

    show($("resultBody"), false);
    show($("resultError"), false);
    show($("resultLoading"), false);
    show($("resultEmpty"), true);
  }

  function validate(f) {
    const ext = (f.name.split(".").pop() || "").toLowerCase();

    if (!OK_EXT.includes(ext))
      return "Unsupported file type. Please choose a PNG, JPG or JPEG image.";

    if (f.size === 0)
      return "The selected file is empty.";

    if (f.size > MAX)
      return "The file is too large (" + (f.size / 1048576).toFixed(1) +
        " MB). Maximum is " + M.maxUploadMb + " MB.";

    return "";
  }

  function pick(f) {
    if (!f) return;

    const problem = validate(f);

    if (problem) {
      reset();
      setError(problem);
      return;
    }

    reset();
    file = f;
    previewUrl = URL.createObjectURL(f);

    const img = $("previewImg");

    img.onload = () => {
      $("previewMeta").textContent =
        f.name + " · " + img.naturalWidth + "×" +
        img.naturalHeight + " px · " +
        (f.size / 1024).toFixed(0) + " KB";
    };

    img.onerror = () => {
      reset();
      setError("This file could not be displayed as an image. It may be corrupt.");
    };

    img.src = previewUrl;
    show($("previewBox"), true);

    // Enable analysis when a valid image is selected.
    // The model will load when the prediction request is submitted.
    analyze.disabled = !file;
  }

  $("browseBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    input.click();
  });

  dz.addEventListener("click", () => input.click());

  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });

  input.addEventListener("change", () => pick(input.files[0]));

  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
    });
  });

  dz.addEventListener("drop", (e) => {
    const fs = e.dataTransfer.files;

    if (fs.length > 1)
      setError("Please drop one image at a time.");

    pick(fs[0]);
  });

  $("removeBtn").addEventListener("click", reset);

  // Submit image and load the model on the first prediction request.
  analyze.addEventListener("click", async () => {
    if (!file || busy) return;

    busy = true;
    analyze.disabled = true;
    setError("");

    show($("resultEmpty"), false);
    show($("resultBody"), false);
    show($("resultError"), false);
    show($("resultLoading"), true);

    const fd = new FormData();
    fd.append("ct_image", file);
    fd.append("patient_id", $("patientId").value.trim());

    try {
      record = await M.api("/predict", {
        method: "POST",
        body: fd
      });

      try {
        sessionStorage.setItem(KEY, String(record.id));
      } catch (e) {}

      render(record);

    } catch (err) {
      const e = $("resultError");
      e.textContent = err.message;
      show(e, true);
      M.toast(err.message, "error");

    } finally {
      busy = false;
      show($("resultLoading"), false);

      // Keep the button enabled if an image is still selected.
      analyze.disabled = !file;
    }
  });

  function render(r) {
    const col = M.color(r.predicted_class);
    const classes = M.classes;

    show($("resultBody"), true);

    $("resultTop").style.setProperty("--c", col);
    $("confRing").style.setProperty("--p", r.confidence);
    $("confText").textContent = r.confidence.toFixed(1) + "%";

    $("predName").textContent = r.predicted_class;

    $("predNote").textContent =
      "Confidence " + r.confidence.toFixed(2) + "% · " +
      (r.is_abnormal ? "an abnormal class" : "normal class");

    $("probRows").innerHTML = classes.map((k) => {
      const v = r.probabilities[k];

      return '<div class="prob-row" style="--c:' + M.color(k) +
        '"><span><span class="legend-dot"></span>' + M.esc(k) +
        '</span><div class="prob-bar"><span style="width:' +
        v + '%"></span></div><span class="v">' +
        v.toFixed(2) + '%</span></div>';
    }).join("");

    M.chart("probChart", {
      type: "bar",
      data: {
        labels: classes,
        datasets: [{
          label: "Probability (%)",
          data: classes.map((k) => r.probabilities[k]),
          backgroundColor: classes.map(M.color),
          borderRadius: 8
        }]
      },
      options: {
        scales: M.barScales(100, "Probability (%)"),
        plugins: {
          legend: {
            display: false
          }
        }
      }
    });

    const slug = r.slugs[r.predicted_class];

    $("camOrig").src = r.urls.original;

    $("camOverlay").src =
      r.urls.gradcam + slug + "?kind=overlay&opacity=0.45";

    $("detailsBtn").href =
      r.detail_url || (r.id ? "/history/" + encodeURIComponent(r.id) : "#");

    $("caseReportBtn").href = "/case-report/" + r.id;

    const save = $("saveBtn");

    if (!save.dataset.label)
      save.dataset.label = save.innerHTML;

    save.innerHTML = r.saved ? "Saved ✓" : save.dataset.label;
    save.disabled = !!r.saved;

    $("saveNote").textContent = r.saved
      ? "Saved in Prediction History as #" + r.id + "."
      : "This result is temporary until you press “Save Prediction”.";
  }

  /* Restore the previous result after returning from the Case Report. */
  (async function restore() {
    let id = null;

    try {
      id = sessionStorage.getItem(KEY);
    } catch (e) {}

    if (!id) return;

    try {
      const r = await M.api("/api/predictions/" + id);

      record = r;
      render(r);

      show($("resultEmpty"), false);

      $("previewImg").src = r.urls.original;

      $("previewMeta").textContent =
        r.filename + " · previous analysis (upload a new image to analyse again)";

      show($("previewBox"), true);

    } catch (e) {
      try {
        sessionStorage.removeItem(KEY);
      } catch (e2) {}
    }
  })();

  $("saveBtn").addEventListener("click", async () => {
    if (!record) return;

    const btn = $("saveBtn");
    btn.disabled = true;

    try {
      await M.api("/history/save/" + record.id, {
        method: "POST"
      });

      $("saveNote").textContent =
        "Saved to Prediction History as #" + record.id + ".";

      btn.textContent = "Saved ✓";

      M.toast(
        "Prediction #" + record.id + " saved to history.",
        "success"
      );

    } catch (err) {
      btn.disabled = false;
      M.toast(err.message, "error");
    }
  });

})();
