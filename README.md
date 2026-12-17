# NIDS web console

[Open the interactive sample dashboard](https://srivardhan-ai.github.io/nids-web/). GitHub Pages serves synthetic data from docs/. For real inference, run the Python app locally with your model files. Keep the capture service private.

Browser front end and API for the LSTM intrusion detector in `Network__Intrusion.ipynb`
(CICIDS2017, 15 classes). Upload a flow CSV and get per-class counts and a ranked list of flagged flows.

## 1. Export your trained model (once)
In Colab, run your notebook to the end, then add `export_to_web.py` as a final cell.
Unzip the downloaded `models.zip` so this folder holds:

    models/nids_lstm.keras  scaler.joblib  labels.json  feature_columns.json

## 2. Run
    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:8000

Use the same scikit-learn version as Colab if the scaler fails to load (`pip install scikit-learn==<colab version>`).

## Using it
- Drop any CICIDS2017 `*.csv` (the 78-feature "MachineLearningCVE" format). Up to 100,000 rows are read.
- If the CSV has a `Label` column, accuracy against the true labels is shown too.
- API: `POST /api/predict/csv` (multipart `file`) or `POST /api/predict` (JSON list of flows). Docs at `/docs`.

## Notebook fix
Cell 17 has a typo, `moni tor="val_loss"`; it must be `monitor="val_loss"`.

## Better accuracy: train the ensemble (recommended)
The LSTM reads 78 unordered features as if they were a time series, which is a poor fit. `train_advanced.py`
trains a LightGBM model plus a residual MLP on log-scaled features, uses all data with class weights
(no 5,000-per-class cut), removes duplicate rows, keeps a real held-out test split, and blends the two
models by validation macro-F1.

    python train_advanced.py /path/to/Intrusion_dataset     # on Colab: !python train_advanced.py /content/drive/MyDrive/Intrusion_dataset
    # then copy ./models (lgbm.txt, mlp.keras, preproc.json, ensemble.json, labels.json, feature_columns.json) here

The app switches to the ensemble automatically when `models/ensemble.json` exists. Judge it by the macro-F1 and
per-class table it prints (also saved in `models/metrics.json`), not by overall accuracy alone.

## Analyst briefing (LLM)
Set `ANTHROPIC_API_KEY` (and optionally `ANTHROPIC_MODEL`) before `python app.py`. The "Ask the analyst" button sends
class counts and the top 20 flagged flows' summary features (no IPs) to Claude, which writes a triage briefing.
It explains the results; it does not change them.

## More data: add CSE-CIC-IDS2018
A model trained on one testbed tends to look great on that testbed and worse on anything else. CSE-CIC-IDS2018 is
made with the same CICFlowMeter tool, the same attack families, but a different network and year, so training on both
gives the model more variety. `flowdata.py` renames its columns and attack labels to the CICIDS2017 scheme (it stops with a
clear message if a column can't be matched).

    pip install awscli
    aws s3 sync --no-sign-request --region us-east-1 "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" ./CSE2018
    python train_advanced.py /path/to/Intrusion_dataset --extra ./CSE2018

Besides the usual report it prints (a) how a 2017-only model scores on unseen 2018 traffic, and (b) accuracy and macro-F1
for each dataset's test split. The app also accepts 2018-format CSVs directly.

Keep in mind: both datasets are lab-generated, and a 2022 study (*Error Prevalence in NIDS datasets*) found labelling errors
in both. Test on a sample of your own network's traffic before relying on any score. UNSW-NB15, NSL-KDD and CIC-DDoS2019 use different
features or labels, so they are not merged here.

## Packet captures and live traffic
Install `pip install cicflowmeter` (Python 3.10+; scapy is included). Then:
- **.pcap / .pcapng:** drop the capture on the page (up to 300 MB). Flows are extracted, then classified. Alerts show source and destination IPs.
- **Live capture:** open the *Live capture* tab, pick an interface, press Start. Run `python app.py` as administrator/root
  (Windows also needs Npcap). Flows are reported when they end or time out, so alerts lag the traffic.

**Accuracy caveat:** the model was trained on flows made by the original Java CICFlowMeter. The Python extractor is a close
port, not an identical one (the page converts its seconds to microseconds and renames its columns, but subtle differences remain),
so expect lower accuracy on pcap/live traffic than on dataset CSVs. The reliable fix is to record some of your own traffic,
label it, and retrain with it included.

## Unknown (new) attacks
`train_advanced.py` also fits a novelty detector on BENIGN traffic only and saves `models/anomaly.*`. A flow is labelled
*Unknown (possible new attack)* when (a) the classifier says benign but the flow looks unusual for normal traffic, or
(b) it looks like an attack but no known class fits with enough confidence. The *sensitivity* menu trades missed new attacks
against false alarms (low / medium / high allow roughly 0.5% / 1% / 2% unusual-looking benign flows; the confidence cut-offs
0.5 / 0.7 / 0.85 are starting points, tune them on your traffic). Training prints how many flows of each known attack the
detector finds unusual, which is only a proxy for new attacks. The real test is to hold one attack class out of training.
