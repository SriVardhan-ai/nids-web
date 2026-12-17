"""Train the improved detector: LightGBM + residual MLP, blended on a validation set.
Usage:  python train_advanced.py /path/to/csv_folder [--max-benign 0] [--epochs 25]
Needs:  pip install lightgbm tensorflow scikit-learn pandas  (all preinstalled on Colab)"""
import argparse, glob, json, os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from flowdata import canon_cols, load
from nids_common import prep

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--max-benign", type=int, default=0, help="cap BENIGN rows (0 = keep all)")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--extra", help="folder of CSE-CIC-IDS2018 CSVs to train on as well")
ap.add_argument("--benign-frac", type=float, default=0.05, help="share of 2018 BENIGN rows to keep")
ap.add_argument("--cap", type=int, default=150000, help="max rows per class from 2018")
a = ap.parse_args()
os.makedirs("models", exist_ok=True)

# 1. Load (one or two datasets on a shared feature set) and drop duplicate rows
canon = canon_cols(a.folder)
df = load(a.folder, 2017, canon)
if a.extra:
    df = pd.concat([df, load(a.extra, 2018, canon, a.benign_frac, a.cap)], ignore_index=True)
df = df.drop_duplicates()
if a.max_benign:
    b = df[df.Label == "BENIGN"]
    df = pd.concat([df[df.Label != "BENIGN"], b.sample(min(len(b), a.max_benign), random_state=42)])
cols = canon
names = sorted(df.Label.unique())
y = df.Label.map({n: i for i, n in enumerate(names)}).to_numpy()
src = df.src.to_numpy()
X = df[cols].to_numpy("float32")
k = len(names)
print(pd.crosstab(df.Label, df.src.map({0: "CICIDS2017", 1: "CSE-CIC-IDS2018"})))

if a.extra:  # honest generalisation check: a model that never saw 2018 is tested on 2018
    q = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, verbose=-1).fit(X[src == 0], y[src == 0])
    t = src == 1
    seen = sorted(set(y[t]) & set(q.classes_))
    print(f"CICIDS2017-only model on unseen 2018 traffic: macro-F1 = "
          f"{f1_score(y[t], q.predict(X[t]), labels=seen, average='macro'):.3f}  <- the gap the combined model closes")

# 2. Stratified 70 / 15 / 15 split on the real class mix
idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)
va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=42)
Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
cw = np.clip((len(ytr) / (k * np.bincount(ytr, minlength=k))) ** 0.5, 1, 50)  # softened class weights

# 3a. Gradient-boosted trees (strongest single model on tabular flow data)
gb = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.08, num_leaves=63, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, verbose=-1)
gb.fit(Xtr, ytr, sample_weight=cw[ytr], eval_set=[(Xva, yva)],
       callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
gb.booster_.save_model("models/lgbm.txt")

# 3b. Residual MLP on log-scaled features (replaces the LSTM, which saw features as a fake sequence)
L = tf.keras.layers
T = np.sign(Xtr) * np.log1p(np.abs(Xtr))
mean, std = T.mean(0), T.std(0) + 1e-6
fx = lambda M: prep(M, mean, std)
inp = tf.keras.Input((len(cols),))
x = L.Dense(256, activation="swish")(inp)
for _ in range(3):
    x = L.Add()([x, L.Dropout(0.2)(L.Dense(256, activation="swish")(L.BatchNormalization()(x)))])
mlp = tf.keras.Model(inp, L.Dense(k, activation="softmax")(L.BatchNormalization()(x)))
mlp.compile(tf.keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
mlp.fit(fx(Xtr), ytr, validation_data=(fx(Xva), yva), epochs=a.epochs, batch_size=2048,
        class_weight=dict(enumerate(cw)),
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)])
mlp.save("models/mlp.keras")

# 4. Blend weight chosen on validation macro-F1, then one honest pass over the untouched test split
mix = lambda M, w: w * gb.predict_proba(M) + (1 - w) * mlp.predict(fx(M), batch_size=4096, verbose=0)
w = max(np.arange(0, 1.01, 0.1), key=lambda w: f1_score(yva, mix(Xva, w).argmax(1), average="macro"))
pred = mix(Xte, w).argmax(1)
rep = classification_report(yte, pred, labels=range(k), target_names=names, zero_division=0, output_dict=True)
print(pd.DataFrame(rep).T.round(3))
print(f"blend weight (LightGBM) = {w:.1f}  accuracy = {accuracy_score(yte, pred):.4f}  macro-F1 = {rep['macro avg']['f1-score']:.4f}")

for s, nm in enumerate(("CICIDS2017", "CSE-CIC-IDS2018")):
    t = src[te] == s
    if t.any():
        print(f"{nm} test split: accuracy {accuracy_score(yte[t], pred[t]):.4f}, macro-F1 "
              f"{f1_score(yte[t], pred[t], labels=sorted(set(yte[t])), average='macro'):.4f}")

# 5. Novelty detector: learns what normal traffic looks like so unfamiliar traffic can be flagged "unknown"
bi = names.index("BENIGN")
iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=42, n_jobs=-1).fit(fx(Xtr[ytr == bi][:300000]))
strange = lambda M: -iso.score_samples(fx(M))  # higher = stranger
qs = np.quantile(strange(Xva[yva == bi]), [0.995, 0.99, 0.98])  # allow 0.5% / 1% / 2% benign false alarms
anomaly = {s: {"thr": float(q), "conf": c} for s, q, c in zip(("low", "medium", "high"), qs, (0.5, 0.7, 0.85))}
joblib.dump(iso, "models/anomaly.joblib")
json.dump(anomaly, open("models/anomaly.json", "w"))
st = strange(Xte)
print("\nShare of test flows the novelty detector finds unusual (medium sensitivity):")
for i, n in enumerate(names):
    if (yte == i).any():
        print(f"  {n:34s}{100 * (st[yte == i] > anomaly['medium']['thr']).mean():6.1f}%" + ("   <- benign false alarms" if i == bi else ""))

json.dump(names, open("models/labels.json", "w"))
json.dump(cols, open("models/feature_columns.json", "w"))
json.dump({"mean": mean.tolist(), "std": std.tolist()}, open("models/preproc.json", "w"))
json.dump({"weight_lgbm": float(w)}, open("models/ensemble.json", "w"))
json.dump({"accuracy": float(accuracy_score(yte, pred)), "report": rep}, open("models/metrics.json", "w"))
print("Saved to ./models  (on Colab: !zip -r models.zip models)")
