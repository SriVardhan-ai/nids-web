import re
import numpy as np


def clean(s):  # "Web Attack \ufffd XSS" -> "Web Attack - XSS"
    return re.sub(r"[^\x20-\x7e]", "-", str(s)).strip()


def prep(X, mean, std):
    """Signed log transform tames heavy-tailed flow features, then standardise."""
    X = np.asarray(X, dtype="float64")
    return ((np.sign(X) * np.log1p(np.abs(X)) - mean) / std).astype("float32")
