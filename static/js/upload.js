(function () {
  "use strict";
  var form = document.getElementById("upload-form");
  if (!form) return;

  var input = document.getElementById("id_image");
  var zone = document.getElementById("drop-zone");
  var prompt = document.getElementById("drop-prompt");
  var previewWrap = document.getElementById("preview-wrap");
  var preview = document.getElementById("preview");
  var fileName = document.getElementById("file-name");
  var submitBtn = document.getElementById("submit-btn");
  var clearBtn = document.getElementById("clear-btn");
  var errorBox = document.getElementById("client-error");
  var maxBytes = parseFloat(form.dataset.maxMb) * 1024 * 1024;
  var allowed = [".jpg", ".jpeg", ".png", ".webp"];
  var objectUrl = null;

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("d-none");
  }

  function reset() {
    input.value = "";
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    preview.removeAttribute("src");
    previewWrap.classList.add("d-none");
    prompt.classList.remove("d-none");
    submitBtn.disabled = true;
    clearBtn.classList.add("d-none");
  }

  function handleFile(file) {
    errorBox.classList.add("d-none");
    if (!file) { reset(); return; }
    var name = file.name.toLowerCase();
    var ok = allowed.some(function (ext) { return name.endsWith(ext); });
    if (!ok) { reset(); showError("Unsupported file type. Please choose a JPG, JPEG, PNG or WEBP image."); return; }
    if (file.size > maxBytes) { reset(); showError("The file is too large. Maximum size is " + form.dataset.maxMb + " MB."); return; }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    preview.src = objectUrl;
    fileName.textContent = file.name + " (" + (file.size / 1024).toFixed(0) + " KB)";
    prompt.classList.add("d-none");
    previewWrap.classList.remove("d-none");
    submitBtn.disabled = false;
    clearBtn.classList.remove("d-none");
  }

  zone.addEventListener("click", function () { input.click(); });
  zone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  input.addEventListener("click", function (e) { e.stopPropagation(); });
  input.addEventListener("change", function () { handleFile(input.files[0]); });

  ["dragenter", "dragover"].forEach(function (evt) {
    zone.addEventListener(evt, function (e) { e.preventDefault(); zone.classList.add("dragover"); });
  });
  ["dragleave", "drop"].forEach(function (evt) {
    zone.addEventListener(evt, function (e) { e.preventDefault(); zone.classList.remove("dragover"); });
  });
  zone.addEventListener("drop", function (e) {
    var files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) {
      input.files = files;           // keep the real <input> in sync for the form post
      handleFile(files[0]);
    }
  });

  clearBtn.addEventListener("click", reset);

  form.addEventListener("submit", function () {
    submitBtn.disabled = true;
    document.getElementById("submit-label").classList.add("d-none");
    document.getElementById("submit-loading").classList.remove("d-none");
    document.getElementById("loading-note").classList.remove("d-none");
    clearBtn.disabled = true;
  });
})();
