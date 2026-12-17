"""Raw packets -> CICFlowMeter-style flow features the model understands.
Uses the `cicflowmeter` Python package (scapy underneath) for offline .pcap files and live capture."""
import os, re, tempfile, threading
from importlib.util import find_spec

import pandas as pd

from flowdata import M18


def available():
    return find_spec("cicflowmeter") is not None


def list_ifaces():
    try:
        from scapy.arch import get_if_list
        return list(get_if_list())
    except Exception:
        return []


_n = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def frame_from_raw(raw, cols):
    """Rename the extractor's columns to the model's names and convert seconds to microseconds
    (the training datasets store durations, IATs, active and idle times in microseconds)."""
    ren = {_n(k): v for k, v in M18.items()}
    ren.update({_n(c): c for c in cols})
    ren["cwr_flag_count"] = "CWE Flag Count"
    df = raw.rename(columns=lambda c: ren.get(c, c))
    for c in cols:
        if c in df.columns and re.search(r"IAT|Duration|Active|Idle", c):
            df[c] = pd.to_numeric(df[c], errors="coerce") * 1e6
    return df


def pcap_to_raw(path):
    from cicflowmeter.sniffer import create_sniffer
    fd, out = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    sniffer, session = create_sniffer(path, None, "csv", out)
    try:
        sniffer.start()
        sniffer.join()
    finally:
        session._gc_stop.set()
        session.flush_flows()
    try:
        return pd.read_csv(out)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass


class _ListWriter:
    def __init__(self):
        self.rows, self.lock = [], threading.Lock()

    def write(self, data):
        with self.lock:
            self.rows.append(data)


class LiveCapture:
    """Sniffs an interface; finished flows are collected in memory and handed out by drain()."""

    def __init__(self, iface):
        from cicflowmeter.sniffer import create_sniffer
        self.sniffer, self.session = create_sniffer(None, iface, "url", "http://127.0.0.1")
        self.writer = self.session.output_writer = _ListWriter()

    def start(self):
        self.sniffer.start()

    def running(self):
        return bool(getattr(self.sniffer, "running", False))

    def drain(self):
        with self.writer.lock:
            rows, self.writer.rows = self.writer.rows, []
        return pd.DataFrame(rows)

    def stop(self):
        try:
            self.sniffer.stop()
        except Exception:
            pass
        self.session._gc_stop.set()
        try:
            self.session.flush_flows()
        except Exception:
            pass
