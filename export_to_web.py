# Paste this as the LAST cell of Network__Intrusion.ipynb (after the model is trained).
# It saves everything the web app needs and downloads it as models.zip.
import os, json, joblib
os.makedirs("models", exist_ok=True)
model.save("models/nids_lstm.keras")
joblib.dump(scaler, "models/scaler.joblib")
json.dump([str(c) for c in label_encoder.classes_], open("models/labels.json", "w"))
json.dump([str(c) for c in X.columns], open("models/feature_columns.json", "w"))
os.system("zip -r models.zip models")
from google.colab import files
files.download("models.zip")
