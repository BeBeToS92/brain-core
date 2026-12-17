// Small behaviours that would otherwise need inline handlers (blocked by the CSP).
(function () {
  "use strict";

  // Clear quick-append inputs once the server accepted the line.
  document.addEventListener("htmx:afterRequest", function (e) {
    var form = e.target.closest && e.target.closest("form[data-reset]");
    if (form && e.detail.successful) {
      form.reset();
      var input = form.querySelector("input[type=text]");
      if (input) input.focus();
    }
  });

  // Editor: Ctrl/Cmd+S saves, and leaving with unsaved changes asks first.
  var editor = document.querySelector("form.editor");
  if (!editor) return;
  var area = editor.querySelector("textarea");
  var dirty = false;
  area.addEventListener("input", function () { dirty = true; });
  editor.addEventListener("htmx:afterRequest", function (e) {
    if (e.detail.successful) dirty = false;
  });
  document.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "s") {
      e.preventDefault();
      htmx.trigger(editor, "submit");
    }
  });
  window.addEventListener("beforeunload", function (e) {
    if (dirty) { e.preventDefault(); e.returnValue = ""; }
  });
})();
