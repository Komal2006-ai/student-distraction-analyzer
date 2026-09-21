"""
app.py - the Flask website for the Student Distraction Analyzer.

Start it from the project folder with:

    python app.py

then open http://127.0.0.1:5000 in your browser.

The website does NOT train anything. It only loads the files that
train_models.py created:
    models/trained_model.pkl   - the final trained model
    models/model_report.json   - metrics, feature ranges and chart data
"""

import json
import math
from itertools import product

import joblib
import pandas as pd
from flask import Flask, render_template, request

import config

app = Flask(__name__)


# ==========================================================================
# Loading the trained model and the report
# ==========================================================================
# We remember what we loaded, and reload automatically if train_models.py is
# run again while the website is running.
_cache = {"stamp": None, "model": None, "report": None, "problem": None}


def load_artifacts():
    """
    Return (model, report, problem).

    `problem` is None when everything loaded fine, otherwise a plain-English
    message that the website shows instead of crashing.
    """
    if not (config.MODEL_FILE.exists() and config.REPORT_FILE.exists()):
        return None, None, "The model has not been trained yet."

    stamp = (config.MODEL_FILE.stat().st_mtime, config.REPORT_FILE.stat().st_mtime)
    if _cache["stamp"] != stamp:
        try:
            _cache["model"] = joblib.load(config.MODEL_FILE)
            with open(config.REPORT_FILE, encoding="utf-8") as file:
                _cache["report"] = json.load(file)
            _cache["problem"] = None
        except Exception as error:  # e.g. the file was saved by a different scikit-learn version
            _cache["model"], _cache["report"] = None, None
            _cache["problem"] = (
                "The saved model could not be loaded. This usually means it was trained with a "
                f"different scikit-learn version. Run train_models.py again. ({error})"
            )
        _cache["stamp"] = stamp

    return _cache["model"], _cache["report"], _cache["problem"]


def selected_model_scores(report):
    """Return the results row of the selected model (or None)."""
    if not report:
        return None
    name = report["selected_model"]["name"]
    return next((m for m in report["models"] if m["name"] == name), None)


def setup_needed_page(problem):
    """Page shown when the model files are missing or unreadable."""
    return render_template("setup_needed.html", problem=problem), 503


# ==========================================================================
# Prediction helpers
# ==========================================================================
def read_form(features):
    """
    Read and validate the five numbers from the submitted form.

    Returns (values, raw_text, errors):
      values   - {feature_key: float} for inputs that were valid
      raw_text - what the person typed, so the form can show it again
      errors   - list of messages to show, empty if everything is fine
    """
    values, raw_text, errors = {}, {}, []

    for feature in features:
        text = request.form.get(feature["key"], "").strip().replace(",", ".")
        raw_text[feature["key"]] = text

        try:
            number = float(text)
        except ValueError:
            errors.append(f"{feature['label']}: enter a number of hours, for example 3.5.")
            continue

        if not math.isfinite(number) or number < 0 or number > config.MAX_HOURS:
            errors.append(f"{feature['label']}: enter a value between 0 and {config.MAX_HOURS} hours.")
            continue

        values[feature["key"]] = number

    return values, raw_text, errors


def shapley_contributions(model, class_index, values, baseline):
    """
    Share out the model's confidence between the five inputs (exact Shapley values).

    Idea in plain English
    ---------------------
    Start from a reference student whose five inputs are all the dataset
    average. Then ask: how much of the change in the model's confidence in the
    predicted level comes from each of YOUR values?

    Every possible mix of "your value" / "average value" for the five inputs
    (2 x 2 x 2 x 2 x 2 = 32 mixes) is sent to the model in one batch. Each
    input is then credited with its average effect over all the orders in which
    the inputs could be switched from "average" to "yours".

    A nice property: the contributions always add up exactly to
    (confidence for your inputs) - (confidence for the average student).

    Returns (contributions, baseline_probability, full_probability).
    """
    keys = config.FEATURE_KEYS
    n = len(keys)

    # Each mix is a tuple of 0/1 flags: 1 = use your value, 0 = use the average.
    mixes = list(product([0, 1], repeat=n))
    rows = [
        {key: (values[key] if flag else baseline[key]) for key, flag in zip(keys, mix)}
        for mix in mixes
    ]
    probabilities = model.predict_proba(pd.DataFrame(rows, columns=keys))[:, class_index]
    probability_of = dict(zip(mixes, probabilities))

    contributions = {}
    for i, key in enumerate(keys):
        total = 0.0
        for mix in mixes:
            if mix[i] == 1:
                continue                       # only look at mixes WITHOUT input i
            size = sum(mix)
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            with_input = mix[:i] + (1,) + mix[i + 1:]
            total += weight * (probability_of[with_input] - probability_of[mix])
        contributions[key] = total

    return contributions, probability_of[(0,) * n], probability_of[(1,) * n]


def make_prediction(model, report, values):
    """Predict the level and build a simple, honest explanation."""
    features = report["features"]
    row = pd.DataFrame([values], columns=config.FEATURE_KEYS)

    classes = list(model.classes_)
    probabilities = model.predict_proba(row)[0]
    probability_by_level = dict(zip(classes, probabilities))
    predicted = str(model.predict(row)[0])

    top_probability_level = max(probability_by_level, key=probability_by_level.get)
    probabilities_agree = top_probability_level == predicted

    # ------------------------------------------------------------------
    # Explanation: how much did each input move the model's confidence in
    # the predicted level, compared with an "average student"?
    #
    # This describes how the MODEL responds. It does not say why a real
    # student is distracted, and it makes no psychological claims.
    # ------------------------------------------------------------------
    baseline = {feature["key"]: feature["mean"] for feature in features}
    contributions, baseline_probability, full_probability = shapley_contributions(
        model, classes.index(predicted), values, baseline
    )
    before, after = round(baseline_probability * 100), round(full_probability * 100)

    factors = []
    for feature in features:
        value = values[feature["key"]]
        change = contributions[feature["key"]]           # positive = pushes towards the prediction
        points = round(change * 100)
        name = feature["label"].lower()

        if feature["std"]:
            z_score = (value - feature["mean"]) / feature["std"]
        else:
            z_score = 0
        position = "above" if z_score > 0.5 else "below" if z_score < -0.5 else "near"

        if change >= 0.03:
            effect = "supports"
            effect_label = f"Supports this result (+{points} points)"
            sentence = f"Compared with the average {name}, your value raises the model's confidence in {predicted}."
        elif change <= -0.03:
            effect = "opposes"
            effect_label = f"Works against this result (\u2212{abs(points)} points)"
            sentence = f"Compared with the average {name}, your value lowers the model's confidence in {predicted}."
        else:
            effect = "little"
            effect_label = "Little effect"
            sentence = "Changes the model's confidence by fewer than 3 points."

        factors.append({
            "label": feature["label"],
            "value": value,
            "average": feature["mean"],
            "position": position,
            "effect": effect,
            "effect_label": effect_label,
            "change": change,
            "sentence": sentence,
            "outside_range": value < feature["min"] or value > feature["max"],
        })

    factors.sort(key=lambda item: -abs(item["change"]))

    strongest = [f["label"] for f in factors if f["effect"] != "little"][:2]
    if abs(full_probability - baseline_probability) < 0.03:
        summary = (
            f"Your inputs are close to the dataset average, so they barely move the model's "
            f"confidence in {predicted} ({before}% for an average student, {after}% for your inputs)."
        )
    else:
        summary = (
            f"Compared with a student whose five inputs are all at the dataset average, your inputs move the "
            f"model's confidence in {predicted} from {before}% to {after}%."
        )
        if strongest:
            summary += " Largest contributions: " + " and ".join(strongest) + "."

    return {
        "predicted": predicted,
        "probabilities": [
            {"level": level, "percent": round(float(probability_by_level.get(level, 0)) * 100)}
            for level in config.LEVELS
        ],
        "probabilities_agree": probabilities_agree,
        "factors": factors,
        "summary": summary,
        "outside_range": [f["label"] for f in factors if f["outside_range"]],
    }


# ==========================================================================
# Pages
# ==========================================================================
@app.route("/")
def index():
    """Home page."""
    _, report, _ = load_artifacts()
    return render_template(
        "index.html",
        report=report,
        best=selected_model_scores(report),
        features=config.FEATURES,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Prediction form. GET shows the empty form, POST shows the result."""
    model, report, problem = load_artifacts()
    if model is None:
        return setup_needed_page(problem)

    raw_text, errors, result = None, [], None

    if request.method == "POST":
        values, raw_text, errors = read_form(report["features"])
        if not errors:
            result = make_prediction(model, report, values)

    # Build the form fields. First visit: start at the dataset averages
    # (rounded to the nearest half hour). After a submit: keep what was typed.
    fields = []
    for feature in report["features"]:
        default = round(feature["mean"] * 2) / 2
        value = raw_text[feature["key"]] if raw_text else f"{default:g}"
        fields.append({**feature, "value": value})

    return render_template(
        "predict.html",
        report=report,
        fields=fields,
        errors=errors,
        result=result,
        max_hours=config.MAX_HOURS,
    )


@app.route("/models")
def models_page():
    """Model comparison table, charts and confusion matrices."""
    _, report, problem = load_artifacts()
    if report is None:
        return setup_needed_page(problem)
    return render_template("models.html", report=report, best=selected_model_scores(report))


@app.route("/analysis")
def analysis():
    """Data analysis dashboard."""
    _, report, problem = load_artifacts()
    if report is None:
        return setup_needed_page(problem)
    return render_template("analysis.html", report=report)


@app.route("/about")
def about():
    """About the project."""
    _, report, _ = load_artifacts()
    return render_template(
        "about.html",
        report=report,
        best=selected_model_scores(report),
        features=config.FEATURES,
        algorithm_notes=config.ALGORITHM_NOTES,
    )


# ==========================================================================
# Run the development server
# ==========================================================================
if __name__ == "__main__":
    # debug=True reloads the site when you edit code. It is fine for local
    # use; never use it on a public server.
    app.run(debug=True)
