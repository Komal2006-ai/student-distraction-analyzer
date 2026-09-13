import numpy as np
import pandas as pd

np.random.seed(42)
N = 1500

study_hours = np.random.uniform(0, 8, N)
phone_usage = np.random.uniform(0, 10, N)
social_media = np.random.uniform(0, 8, N)
gaming_hours = np.random.uniform(0, 6, N)
sleep_hours = np.random.uniform(3, 10, N)

distraction_score = (
    -1.5 * study_hours
    + 1.3 * phone_usage
    + 1.4 * social_media
    + 1.2 * gaming_hours
    - 0.8 * sleep_hours
    + np.random.normal(0, 2, N)
)

low_thresh, high_thresh = np.percentile(distraction_score, [33, 66])

def label_it(score):
    if score <= low_thresh:
        return "Low"
    elif score <= high_thresh:
        return "Medium"
    else:
        return "High"

labels = [label_it(s) for s in distraction_score]

df = pd.DataFrame({
    "study_hours": study_hours.round(2),
    "phone_usage": phone_usage.round(2),
    "social_media": social_media.round(2),
    "gaming_hours": gaming_hours.round(2),
    "sleep_hours": sleep_hours.round(2),
    "distraction_level": labels
})

df.to_csv("data/student_distraction_data.csv", index=False)
print("Saved:", df.shape)
print(df["distraction_level"].value_counts())
