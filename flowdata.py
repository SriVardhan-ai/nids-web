"""Loads CICIDS2017 and CSE-CIC-IDS2018 (both CICFlowMeter) onto one shared feature set and label scheme."""
import glob

import numpy as np
import pandas as pd

from nids_common import clean

SKIP = {"Label", "Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Protocol"}

# CSE-CIC-IDS2018 abbreviated headers -> CICIDS2017 names
M18 = {
    "Dst Port": "Destination Port", "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s", "Fwd IAT Tot": "Fwd IAT Total",
    "Bwd IAT Tot": "Bwd IAT Total", "Fwd Header Len": "Fwd Header Length", "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s", "Bwd Pkts/s": "Bwd Packets/s", "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length", "Pkt Len Mean": "Packet Length Mean", "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance", "ECE Flag Cnt": "ECE Flag Count", "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size", "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk", "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk", "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk", "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk", "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    "Subflow Fwd Pkts": "Subflow Fwd Packets", "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets", "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward", "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd", "Fwd Seg Size Min": "min_seg_size_forward",
}
for d in ("Fwd", "Bwd"):
    for s in ("Max", "Min", "Mean", "Std"):
        M18[f"{d} Pkt Len {s}"] = f"{d} Packet Length {s}"
for f in ("FIN", "SYN", "RST", "PSH", "ACK", "URG"):
    M18[f"{f} Flag Cnt"] = f"{f} Flag Count"

# 2018 attack names -> the 2017 names used by the model
L18 = {
    "Benign": "BENIGN", "FTP-BruteForce": "FTP-Patator", "SSH-Bruteforce": "SSH-Patator", "Bot": "Bot",
    "DoS attacks-GoldenEye": "DoS GoldenEye", "DoS attacks-Slowloris": "DoS slowloris",
    "DoS attacks-SlowHTTPTest": "DoS Slowhttptest", "DoS attacks-Hulk": "DoS Hulk",
    "DDoS attacks-LOIC-HTTP": "DDoS", "DDOS attack-HOIC": "DDoS", "DDOS attack-LOIC-UDP": "DDoS",
    "Brute Force -Web": "Web Attack - Brute Force", "Brute Force -XSS": "Web Attack - XSS",
    "SQL Injection": "Web Attack - Sql Injection", "Infilteration": "Infiltration",
}


def norm_label(s):
    s = str(s).strip()
    return L18.get(s, clean(s))


def canon_cols(folder):
    """The shared feature list, read from the first CICIDS2017 file (minus its duplicated header column)."""
    first = sorted(glob.glob(f"{folder}/*.csv"))[0]
    cols = pd.read_csv(first, nrows=1, encoding="latin-1").columns.str.strip()
    return [c for c in cols if c not in SKIP and not c.endswith(".1")]


def load(folder, year, canon, benign_frac=1.0, cap=0):
    """Read a folder of CSVs in chunks; keep every attack row, a fraction of BENIGN, at most `cap` rows per class."""
    rng, parts = np.random.default_rng(42), []
    for path in sorted(glob.glob(f"{folder}/*.csv")):
        for ch in pd.read_csv(path, encoding="latin-1", low_memory=False, chunksize=500_000):
            ch.columns = ch.columns.str.strip()
            if year == 2018:
                ch = ch.rename(columns=M18)
            missing = [c for c in canon if c not in ch.columns]
            if missing:
                raise SystemExit(f"{path}: {len(missing)} expected columns not found, e.g. {missing[:5]}")
            lab = ch["Label"].map(norm_label)
            keep = (lab != "BENIGN") | (rng.random(len(ch)) < benign_frac)
            X = ch.loc[keep, canon].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            out = X.astype("float32")  # repeated header rows inside 2018 files become NaN and drop out here
            out["Label"] = lab[X.index].to_numpy()
            out["src"] = int(year == 2018)
            parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    if cap:
        df = df.sample(frac=1, random_state=42).groupby("Label").head(cap)
    return df.reset_index(drop=True)
