"""Web API + UI for the network intrusion detector (CICIDS2017)."""
import io, json, os, tempfile, threading, time
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib, numpy as np, pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from starlette.concurrency import run_in_threadpool

from flowdata import M18, norm_label
from nids_common import clean, prep
from pcap_flows import LiveCapture, available as pcap_ok, frame_from_raw, list_ifaces, pcap_to_raw

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
MAX_ROWS = 100_000
KEY = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s",
       "Flow Packets/s", "SYN Flag Count", "RST Flag Count", "Average Packet Size"]
state = {}


def load_json(name):
    return json.loads((MODELS / name).read_text())


@asynccontextmanager
async def lifespan(_):
    try:
        import tensorflow as tf
        state["labels"] = [clean(l) for l in load_json("labels.json")]
        state["cols"] = load_json("feature_columns.json")
        if (MODELS / "ensemble.json").exists():  # improved model from train_advanced.py
            import lightgbm as lgb
            state["lgbm"] = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))
            state["mlp"] = tf.keras.models.load_model(MODELS / "mlp.keras")
            state["pre"] = {k: np.array(v) for k, v in load_json("preproc.json").items()}
            state["w"] = load_json("ensemble.json")["weight_lgbm"]
            if (MODELS / "anomaly.joblib").exists():  # novelty detector from train_advanced.py
                state["iso"] = joblib.load(MODELS / "anomaly.joblib")
                state["sens"] = load_json("anomaly.json")
            state["kind"] = "LightGBM + deep MLP ensemble"
        else:  # original LSTM exported from the notebook
            state["model"] = tf.keras.models.load_model(MODELS / "nids_lstm.keras")
            state["scaler"] = joblib.load(MODELS / "scaler.joblib")
            state["kind"] = "LSTM"
    except Exception as e:
        state["error"] = f"{type(e).__name__}: {e}"
    yield


app = FastAPI(title="NIDS", lifespan=lifespan)


def proba(X: pd.DataFrame):
    if "lgbm" in state:
        pl = state["lgbm"].predict(X.to_numpy())
        pm = state["mlp"].predict(prep(X.to_numpy(), **state["pre"]), batch_size=4096, verbose=0)
        return state["w"] * pl + (1 - state["w"]) * pm
    Xs = state["scaler"].transform(X).astype("float32")[..., None]
    return state["model"].predict(Xs, batch_size=512, verbose=0)


UNKNOWN = "Unknown (possible new attack)"
MAX_PCAP_MB = 300
live = {"cap": None, "stop": None, "events": deque(maxlen=2000), "n": 0, "flows": 0, "counts": Counter()}
live_lock = threading.Lock()


def classify(df: pd.DataFrame, sens="medium"):
    """Shared scoring for CSV, pcap and live traffic. Returns (df, X, labels, conf, why)."""
    if "kind" not in state:
        raise HTTPException(503, "Model not loaded. See README: put the model files into ./models")
    df.columns = df.columns.str.strip()
    df = df.rename(columns=M18)  # accepts CSE-CIC-IDS2018 headers too
    missing = [c for c in state["cols"] if c not in df.columns]
    if missing:
        raise HTTPException(422, f"CSV is missing {len(missing)} feature columns, e.g. {missing[:4]}")
    X = df[state["cols"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if X.empty:
        raise HTTPException(422, "No valid rows after removing NaN/infinite values.")
    p = proba(X)
    labels = np.array(state["labels"], dtype=object)[p.argmax(1)]
    conf = p.max(1)
    why = np.full(len(X), "", dtype=object)
    if "iso" in state:  # novelty check: flag traffic that matches no known class
        cfg = state["sens"].get(sens) or state["sens"]["medium"]
        strange = -state["iso"].score_samples(prep(X.to_numpy(), **state["pre"]))
        benign = labels == "BENIGN"
        odd, low = benign & (strange > cfg["thr"]), ~benign & (conf < cfg["conf"])
        labels[odd], why[odd] = UNKNOWN, "unusual traffic that the classifier calls benign"
        labels[low], why[low] = UNKNOWN, "attack-like, but no known attack type fits well"
    return df, X, labels, conf, why


def summarize(df, X, labels, conf, why):
    res = {"total": int(len(df)), "analysed": int(len(X)), "skipped": int(len(df) - len(X)),
           "counts": {k: int(v) for k, v in pd.Series(labels).value_counts().items()}}
    atk = np.where(labels != "BENIGN")[0]
    res["attacks"] = int(len(atk))
    actual = None
    if "Label" in df.columns:
        actual = df.loc[X.index, "Label"].map(norm_label).to_numpy()
        res["accuracy"] = float((actual == labels).mean())
    src = df.loc[X.index, "src_ip"].astype(str).to_numpy() if "src_ip" in df else None
    dst = df.loc[X.index, "dst_ip"].astype(str).to_numpy() if "dst_ip" in df else None
    top = atk[np.argsort(-(conf[atk] + (labels[atk] == UNKNOWN)))][:500]  # unknown types first
    res["flagged"] = [
        {"row": int(X.index[i]) + 1, "label": labels[i], "conf": float(conf[i]), "why": why[i],
         "port": int(X["Destination Port"].iloc[i]) if "Destination Port" in X else None,
         "src": None if src is None else src[i], "dst": None if dst is None else dst[i],
         "actual": None if actual is None else actual[i],
         "feat": {k: float(X[k].iloc[i]) for k in KEY if k in X} if n < 20 else None}
        for n, i in enumerate(top)
    ]
    return res


def analyze(df: pd.DataFrame, sens="medium"):
    return summarize(*classify(df, sens))


@app.get("/api/status")
def status():
    return {"ready": "kind" in state, "kind": state.get("kind"), "error": state.get("error"),
            "classes": state.get("labels", []), "max_rows": MAX_ROWS, "analyst": bool(os.getenv("ANTHROPIC_API_KEY")),
            "novelty": "iso" in state, "pcap": pcap_ok(), "max_pcap_mb": MAX_PCAP_MB}


@app.post("/api/predict/csv")
async def predict_csv(file: UploadFile = File(...), sens: str = "medium"):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), nrows=MAX_ROWS, low_memory=False, encoding="latin-1")
    except Exception as e:
        raise HTTPException(400, f"Could not read CSV: {e}")
    return analyze(df, sens)


@app.post("/api/predict/pcap")
async def predict_pcap(file: UploadFile = File(...), sens: str = "medium"):
    """Raw packet capture -> flows -> predictions."""
    if not pcap_ok():
        raise HTTPException(503, "Packet-capture support is not installed. Run: pip install cicflowmeter")
    suffix = Path(file.filename or "x.pcap").suffix.lower()
    if suffix not in (".pcap", ".pcapng", ".cap"):
        raise HTTPException(400, "Upload a .pcap or .pcapng file.")
    fd, path = tempfile.mkstemp(suffix=suffix)
    size, too_big = 0, False
    with os.fdopen(fd, "wb") as t:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_PCAP_MB << 20:
                too_big = True
                break
            t.write(chunk)
    try:
        if too_big:
            raise HTTPException(413, f"Capture is larger than {MAX_PCAP_MB} MB. Split it first (e.g. with editcap).")
        raw = await run_in_threadpool(pcap_to_raw, path)
    finally:
        os.unlink(path)
    if raw.empty:
        raise HTTPException(422, "No TCP/UDP flows found in this capture.")
    res = analyze(frame_from_raw(raw.head(MAX_ROWS), state.get("cols", [])), sens)
    res["source"] = f"{len(raw)} flows extracted from {file.filename}"
    return res


@app.post("/api/predict")
def predict_json(flows: list[dict] = Body(...)):
    """JSON API: POST a list of flow objects keyed by CICIDS2017 feature names."""
    return analyze(pd.DataFrame(flows))


# ---------- live capture ----------
def live_loop(cap, stop, sens):
    while True:
        stopped = stop.wait(2)
        raw = cap.drain()
        if not raw.empty:
            try:
                df, X, labels, conf, why = classify(frame_from_raw(raw, state["cols"]), sens)
                n = len(X)
                src = df.loc[X.index, "src_ip"].astype(str).to_numpy() if "src_ip" in df else [""] * n
                dst = df.loc[X.index, "dst_ip"].astype(str).to_numpy() if "dst_ip" in df else [""] * n
                ts = df.loc[X.index, "timestamp"].astype(str).to_numpy() if "timestamp" in df else [""] * n
                port = X["Destination Port"].to_numpy()
                with live_lock:
                    live["flows"] += n
                    for i in range(n):
                        live["counts"][labels[i]] += 1
                        if labels[i] != "BENIGN":
                            live["events"].append({"id": live["n"], "time": ts[i], "src": src[i], "dst": dst[i],
                                                   "port": int(port[i]), "label": labels[i],
                                                   "conf": float(conf[i]), "why": why[i]})
                            live["n"] += 1
            except Exception:
                pass
        if stopped:
            break


@app.get("/api/live/interfaces")
def live_interfaces():
    return list_ifaces()


@app.post("/api/live/start")
def live_start(iface: str, sens: str = "medium"):
    if "kind" not in state:
        raise HTTPException(503, "Model not loaded.")
    if not pcap_ok():
        raise HTTPException(503, "Live capture is not installed. Run: pip install cicflowmeter")
    with live_lock:
        if live["cap"]:
            raise HTTPException(409, "A capture is already running.")
    try:
        cap = LiveCapture(iface)
        cap.start()
        time.sleep(1)
        ok = cap.running()
    except Exception as e:
        raise HTTPException(400, f"Could not start capture: {e}")
    if not ok:
        cap.stop()
        raise HTTPException(400, "Could not start capturing. It needs administrator/root rights and a valid interface.")
    stop = threading.Event()
    with live_lock:
        live.update(cap=cap, stop=stop, events=deque(maxlen=2000), n=0, flows=0, counts=Counter())
    threading.Thread(target=live_loop, args=(cap, stop, sens), daemon=True).start()
    return {"running": True}


@app.post("/api/live/stop")
def live_stop():
    with live_lock:
        cap, stop = live["cap"], live["stop"]
        live["cap"] = None
    if cap:
        cap.stop()
        stop.set()
    return {"running": False}


@app.get("/api/live/events")
def live_events(since: int = -1):
    with live_lock:
        return {"running": live["cap"] is not None, "flows": live["flows"], "counts": dict(live["counts"]),
                "events": [e for e in live["events"] if e["id"] > since]}


class Brief(BaseModel):
    counts: dict[str, int]
    flagged: list[dict]


SYSTEM = ("You are a SOC analyst assistant. A trained classifier flagged network flows (CICIDS2017 classes). "
          "Write a plain-text briefing, no markdown: what is probably happening, severity (low/medium/high) "
          "and why, three concrete next steps, and relevant MITRE ATT&CK technique IDs. The classifier can be "
          "wrong, so say what to verify. Use only the data given; do not invent IP addresses or hosts.")


@app.post("/api/explain")
def explain(b: Brief):
    """LLM analyst: explains and triages what the classifier found. It never changes the classification."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise HTTPException(503, "Set the ANTHROPIC_API_KEY environment variable to enable the analyst.")
    known = state.get("labels", [])
    payload = {"class_counts": {k: v for k, v in b.counts.items() if k in known},
               "top_flagged_flows": [{k: f.get(k) for k in ("label", "conf", "port", "feat")}
                                     for f in b.flagged[:20] if f.get("label") in known]}
    try:
        import anthropic
        msg = anthropic.Anthropic(api_key=key).messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), max_tokens=900, system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(payload)}])
        return {"text": msg.content[0].text}
    except Exception as e:
        raise HTTPException(502, f"Analyst request failed: {e}")


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
