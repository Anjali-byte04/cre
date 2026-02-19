import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

# -------------------------------
# Create Synthetic Dataset
# -------------------------------

states = [
    "Maharashtra","Delhi","Tamil Nadu","Karnataka",
    "Uttar Pradesh","Bihar","Rajasthan","Gujarat"
]

dates = pd.date_range("2020-01-01","2025-01-01",freq="W")

data = []

for state in states:
    baseline = np.random.randint(50,120)
    for date in dates:
        rainfall = np.random.uniform(10,300)
        contamination = np.random.uniform(0.1,5.0)

        spike = 0
        # Inject synthetic outbreak spike
        if np.random.rand() < 0.05:
            spike = np.random.randint(200,500)

        cases = baseline + rainfall*0.2 + contamination*30 + spike
        data.append([state,date,rainfall,contamination,int(cases)])

df = pd.DataFrame(data,columns=[
    "state","date","rainfall","contamination","cases"
])

# -------------------------------
# Risk Classification Labels
# -------------------------------

df["risk"] = df["cases"].apply(
    lambda x: 2 if x > 300 else 1 if x > 150 else 0
)

# -------------------------------
# Anomaly Detection
# -------------------------------

iso = IsolationForest(contamination=0.05, random_state=42)
df["anomaly"] = iso.fit_predict(df[["cases"]])

# -------------------------------
# Train XGBoost Model
# -------------------------------

X = df[["rainfall","contamination","cases"]]
y = df["risk"]

clf = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="mlogloss"
)

clf.fit(X, y)

# -------------------------------
# SAFE SAVE SECTION (FIXED)
# -------------------------------

# Get absolute path to backend folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Create data directory if not exists
os.makedirs(DATA_DIR, exist_ok=True)

model_path = os.path.join(DATA_DIR, "pretrained_model.pkl")
data_path = os.path.join(DATA_DIR, "synthetic_dataset.csv")

joblib.dump(clf, model_path)
df.to_csv(data_path, index=False)

print("✅ Model and dataset saved successfully in backend/data/")
