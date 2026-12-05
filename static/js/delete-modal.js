(function () {
  "use strict";
  var modal = document.getElementById("deleteModal");
  if (!modal) return;
  var form = document.getElementById("deleteForm");
  // Point the confirmation form at the prediction whose button opened the modal.
  modal.addEventListener("show.bs.modal", function (event) {
    var trigger = event.relatedTarget;
    if (trigger && trigger.dataset.deleteUrl) form.action = trigger.dataset.deleteUrl;
  });
})();
