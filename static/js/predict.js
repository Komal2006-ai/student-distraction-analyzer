/*
  predict.js - small helpers for the prediction page.

  1. Keeps each slider and its number box in sync.
  2. After a prediction, moves the reader to the result (useful on phones,
     where the result appears below the form).
*/
(function () {
  "use strict";

  // 1) Slider <-> number box ------------------------------------------------
  document.querySelectorAll("[data-field]").forEach(function (field) {
    var slider = field.querySelector('input[type="range"]');
    var box = field.querySelector('input[type="number"]');
    if (!slider || !box) { return; }

    // Moving the slider updates the number box.
    slider.addEventListener("input", function () {
      box.value = slider.value;
    });

    // Typing in the number box moves the slider (it stops at its own maximum).
    box.addEventListener("input", function () {
      var value = parseFloat(box.value);
      if (!isNaN(value)) {
        slider.value = Math.min(value, parseFloat(slider.max));
      }
    });
  });

  // 2) Move to the result after submitting -----------------------------------
  var result = document.getElementById("result");
  var hasResult = result && result.querySelector(".result-title, .error-box");
  if (hasResult) {
    var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    result.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    result.focus({ preventScroll: true });
  }
})();
