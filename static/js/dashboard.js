(function () {
  "use strict";
  var dataEl = document.getElementById("chart-data");
  if (!dataEl || typeof Chart === "undefined") return;
  var data = JSON.parse(dataEl.textContent);

  var GREEN = "#16a34a", RED = "#dc2626";
  Chart.defaults.font.family = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

  new Chart(document.getElementById("conditionChart"), {
    type: "doughnut",
    data: {
      labels: data.condition.labels,
      datasets: [{ data: data.condition.values, backgroundColor: [GREEN, RED], borderWidth: 0 }]
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: "62%",
               plugins: { legend: { position: "bottom" } } }
  });

  new Chart(document.getElementById("activityChart"), {
    type: "line",
    data: {
      labels: data.activity.labels,
      datasets: [{ label: "Predictions", data: data.activity.values, borderColor: GREEN,
                   backgroundColor: "rgba(22,163,74,.12)", fill: true, tension: 0.3, pointRadius: 2 }]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
               scales: { y: { beginAtZero: true, ticks: { precision: 0 } },
                         x: { ticks: { maxTicksLimit: 8 } } } }
  });

  new Chart(document.getElementById("categoryChart"), {
    type: "bar",
    data: {
      labels: data.categories.labels,
      datasets: [{ label: "Predictions", data: data.categories.values, backgroundColor: GREEN, borderRadius: 6 }]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
               scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
  });
})();
