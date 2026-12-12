(function () {
  const M = window.MLD;
  const form = document.getElementById("filterForm");
  if (form) form.querySelectorAll("select, input[type=date]").forEach((el) => el.addEventListener("change", () => form.requestSubmit()));

  async function del(body) { return M.api("/history/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }

  document.querySelectorAll(".js-delete").forEach((btn) => btn.addEventListener("click", async () => {
    const id = Number(btn.dataset.id);
    if (!(await M.confirm("Delete prediction #" + id + "?", "The record and its stored images will be permanently removed.", "Delete"))) return;
    try { await del({ id }); M.toast("Prediction #" + id + " deleted.", "success"); setTimeout(() => location.reload(), 500); }
    catch (e) { M.toast(e.message, "error"); }
  }));

  const all = document.getElementById("clearAllBtn");
  if (all) all.addEventListener("click", async () => {
    if (!(await M.confirm("Clear the entire history?", "Every saved prediction and its images will be permanently deleted. This cannot be undone.", "Clear history"))) return;
    try { const r = await del({ all: true, confirm: "yes" }); M.toast(r.deleted + " prediction(s) deleted.", "success"); setTimeout(() => location.reload(), 500); }
    catch (e) { M.toast(e.message, "error"); }
  });
})();
