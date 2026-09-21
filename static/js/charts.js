/*
  charts.js - draws every chart on the "Compare models" and "Data analysis"
  pages using Chart.js (bundled in static/js/vendor, so no internet is needed).

  The numbers come from models/model_report.json, which the Flask page embeds
  in a <script id="report-data"> tag.
*/
(function () {
  "use strict";

  var dataElement = document.getElementById("report-data");
  if (!dataElement || typeof Chart === "undefined") { return; }
  var report = JSON.parse(dataElement.textContent);

  // ---- Colours and fonts come from the same tokens as the CSS ----
  var styles = getComputedStyle(document.documentElement);
  function token(name) { return styles.getPropertyValue(name).trim(); }

  var INK = token("--ink");
  var SLATE = token("--slate");
  var RULE = token("--rule");
  var LEVEL_COLORS = { Low: token("--low"), Medium: token("--medium"), High: token("--high") };

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  Chart.defaults.font.family = token("--font");
  Chart.defaults.font.size = 13;
  Chart.defaults.color = SLATE;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.animation = reduceMotion ? false : { duration: 500 };

  function canvas(id) { return document.getElementById(id); }

  function axisTitle(text) {
    return { display: true, text: text, color: SLATE };
  }

  // Draws the number at the end of each horizontal bar.
  var barEndLabels = {
    id: "barEndLabels",
    afterDatasetsDraw: function (chart) {
      var ctx = chart.ctx;
      ctx.save();
      ctx.fillStyle = INK;
      ctx.font = "600 12px " + token("--font");
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      chart.getDatasetMeta(0).data.forEach(function (bar, index) {
        var value = chart.data.datasets[0].data[index];
        var x = value >= 0 ? bar.x : bar.base;
        ctx.fillText(value.toFixed(3), x + 6, bar.y);
      });
      ctx.restore();
    }
  };

  // ======================================================================
  // Compare models page
  // ======================================================================
  var models = report.models;

  // Grouped bars: four test-set metrics for each algorithm.
  if (canvas("chart-metrics")) {
    // Four shades of the ink colour so the legend stays readable.
    var metricSets = [
      { label: "Accuracy",  key: "accuracy",  color: "#1A2040" },
      { label: "Precision", key: "precision", color: "#4A5A9C" },
      { label: "Recall",    key: "recall",    color: "#8FA0D6" },
      { label: "F1 score",  key: "f1",        color: "#D5DCF3" }
    ];
    new Chart(canvas("chart-metrics"), {
      type: "bar",
      data: {
        // Splitting on spaces lets long names wrap onto several lines.
        labels: models.map(function (m) { return m.name.split(" "); }),
        datasets: metricSets.map(function (metric) {
          return {
            label: metric.label,
            data: models.map(function (m) { return m[metric.key]; }),
            backgroundColor: metric.color,
            borderColor: INK,
            borderWidth: 1
          };
        })
      },
      options: {
        scales: {
          y: { min: 0, max: 1, ticks: { stepSize: 0.2 }, grid: { color: RULE }, title: axisTitle("Score (0 to 1)") },
          x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: false, font: { size: 12 } } }
        },
        plugins: {
          legend: { position: "top", align: "start", labels: { boxWidth: 14, boxHeight: 14 } },
          tooltip: {
            callbacks: {
              title: function (items) { return models[items[0].dataIndex].name; },
              label: function (item) { return item.dataset.label + ": " + item.parsed.y.toFixed(3); }
            }
          }
        }
      }
    });
  }

  // Horizontal bars: cross-validation F1, highest first. The selected model is dark.
  if (canvas("chart-cv")) {
    var ranked = models.slice().sort(function (a, b) { return b.cv_f1_mean - a.cv_f1_mean; });
    var selectedName = report.selected_model.name;
    new Chart(canvas("chart-cv"), {
      type: "bar",
      plugins: [barEndLabels],
      data: {
        labels: ranked.map(function (m) { return m.name; }),
        datasets: [{
          label: "Cross-validation F1",
          data: ranked.map(function (m) { return m.cv_f1_mean; }),
          backgroundColor: ranked.map(function (m) { return m.name === selectedName ? INK : "#A9B1C6"; })
        }]
      },
      options: {
        indexAxis: "y",
        layout: { padding: { right: 46 } },
        scales: {
          x: { min: 0, max: 1, ticks: { stepSize: 0.2 }, grid: { color: RULE }, title: axisTitle("Mean macro F1 across folds (dark bar = selected model)") },
          y: { grid: { display: false } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  // ======================================================================
  // Data analysis page
  // ======================================================================
  var analysis = report.analysis;
  var levels = report.levels;

  // Number of students at each level.
  if (canvas("chart-classes")) {
    new Chart(canvas("chart-classes"), {
      type: "bar",
      data: {
        labels: levels,
        datasets: [{
          label: "Students",
          data: levels.map(function (level) { return analysis.class_counts[level]; }),
          backgroundColor: levels.map(function (level) { return LEVEL_COLORS[level]; })
        }]
      },
      options: {
        scales: {
          y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: RULE }, title: axisTitle("Students") },
          x: { grid: { display: false } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  // One grouped-bar histogram per input, split by distraction level.
  report.features.forEach(function (feature) {
    var element = canvas("chart-hist-" + feature.key);
    if (!element) { return; }
    var histogram = analysis.histograms[feature.key];
    new Chart(element, {
      type: "bar",
      data: {
        labels: histogram.bins,
        datasets: levels.map(function (level) {
          return { label: level, data: histogram.counts[level], backgroundColor: LEVEL_COLORS[level] };
        })
      },
      options: {
        scales: {
          y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: RULE }, title: axisTitle("Students") },
          x: { grid: { display: false }, title: axisTitle(feature.label + " (hours per day)"), ticks: { maxRotation: 0, autoSkip: true } }
        },
        plugins: {
          legend: { position: "top", align: "start", labels: { boxWidth: 14, boxHeight: 14 } },
          tooltip: {
            callbacks: {
              title: function (items) { return items[0].label + " hours"; }
            }
          }
        }
      }
    });
  });

  // Permutation importance of the selected model.
  if (canvas("chart-importance")) {
    var importance = analysis.permutation_importance;
    new Chart(canvas("chart-importance"), {
      type: "bar",
      plugins: [barEndLabels],
      data: {
        labels: importance.map(function (item) { return item.label; }),
        datasets: [{
          label: "Drop in accuracy",
          data: importance.map(function (item) { return item.importance; }),
          backgroundColor: INK
        }]
      },
      options: {
        indexAxis: "y",
        layout: { padding: { right: 46 } },
        scales: {
          x: { beginAtZero: true, grid: { color: RULE }, title: axisTitle("Drop in test accuracy when the input is shuffled") },
          y: { grid: { display: false } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }
})();
