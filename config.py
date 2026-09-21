"""
config.py - shared settings for the Student Distraction Analyzer.

Both train_models.py and app.py import this file, so paths, feature names and
settings only need to be changed in ONE place.

All paths are built with pathlib, which works the same on Windows, macOS and
Linux (no hard-coded "\\" or "/" separators).
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Folders and files
# --------------------------------------------------------------------------
# BASE_DIR is the folder that contains this file (the project root).
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_FILE = DATA_DIR / "student_distraction_data.csv"   # your existing dataset
MODEL_FILE = MODELS_DIR / "trained_model.pkl"           # written by train_models.py
REPORT_FILE = MODELS_DIR / "model_report.json"          # written by train_models.py

# --------------------------------------------------------------------------
# Machine learning settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42     # fixed seed, so every run gives the same results
TEST_SIZE = 0.20      # 20% of the rows are held back for the final test
CV_FOLDS = 5          # cross-validation folds (used on the training data only)
DROP_DUPLICATES = True  # remove exact duplicate rows before splitting

# --------------------------------------------------------------------------
# Target column and its classes
# --------------------------------------------------------------------------
TARGET = "distraction_level"
LEVELS = ["Low", "Medium", "High"]   # ordered from least to most distraction

# --------------------------------------------------------------------------
# Input features
# --------------------------------------------------------------------------
# "key"       - the clean internal column name used for training and prediction
# "label"     - the name shown on the website
# "keywords"  - words used to find the matching column in your CSV, in case
#               your column names are slightly different (for example
#               "Study_Hours" or "study hours").
FEATURES = [
    {
        "key": "study_hours",
        "label": "Study hours",
        "keywords": ["study"],
        "hint": "Hours spent studying on a typical day.",
    },
    {
        "key": "phone_usage_hours",
        "label": "Phone usage",
        "keywords": ["phone", "mobile", "screen"],
        "hint": "Total hours on the phone on a typical day.",
    },
    {
        "key": "social_media_hours",
        "label": "Social media usage",
        "keywords": ["social"],
        "hint": "Hours spent on social media on a typical day.",
    },
    {
        "key": "gaming_hours",
        "label": "Gaming hours",
        "keywords": ["gam"],
        "hint": "Hours spent playing games on a typical day.",
    },
    {
        "key": "sleep_hours",
        "label": "Sleep hours",
        "keywords": ["sleep"],
        "hint": "Hours of sleep on a typical night.",
    },
]

FEATURE_KEYS = [f["key"] for f in FEATURES]

# Highest value the website accepts for any "hours per day" input.
MAX_HOURS = 24

# --------------------------------------------------------------------------
# Short plain-language descriptions of the six algorithms (shown on the site)
# --------------------------------------------------------------------------
ALGORITHM_NOTES = {
    "Logistic Regression": "Learns a weighted sum of the inputs and turns it into class probabilities. Simple and easy to interpret.",
    "Decision Tree": "Asks a series of yes/no questions about the inputs, such as 'is phone usage above 5 hours?'.",
    "Random Forest": "Trains many decision trees on random samples of the data and lets them vote.",
    "K-Nearest Neighbors": "Finds the most similar students in the training data and copies the most common level among them.",
    "Support Vector Machine": "Finds a boundary that separates the levels with the widest possible margin.",
    "Naive Bayes": "Uses probability rules and assumes the inputs are independent of each other. Very fast.",
}
