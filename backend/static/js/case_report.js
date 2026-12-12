(function () {
  const M = window.MLD;
  ["printBtn", "printBtn2"].forEach((id) => { const b = document.getElementById(id); if (b) b.addEventListener("click", () => window.print()); });
  /* Images that cannot be loaded (e.g. Grad-CAM not available) are replaced by a note instead of a broken picture. */
  function missing(img) {
    const fig = img.closest("figure"); if (!fig || fig.dataset.missing) return;
    fig.dataset.missing = "1"; img.hidden = true;
    const n = document.createElement("div"); n.className = "rpt-missing"; n.textContent = "Not available"; fig.insertBefore(n, fig.firstChild);
  }
  document.querySelectorAll("img[data-optional]").forEach((img) => {
    img.addEventListener("error", () => missing(img));
    if (img.complete && img.naturalWidth === 0) missing(img);
  });
})();
