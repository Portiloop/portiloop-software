"""Portiloop sleep lab app: the analysis and the click-through panel of stage.ipynb.
In examples/sleep_staging/ of portiloop-software, stage.ipynb imports it and the Portiloop code is the repository's
own (two folders up). Pasted into a notebook instead, it uses the copy of the code in the folder named CODE.

One recording at a time, chosen in the panel: a Portiloop CSV, a PSG EDF, or both from the same night, with or without
the expert scoring of the PSG (RemLogic Events.txt). Steps: data checks, time alignment of the two devices, causal
staging (TinySleepNet and NanoSleepNet, as on the Portiloop), sleep measures, agreement with the expert, figures,
and every result saved under results/<recording>/.

Alignment of the two devices (step by step in align.ipynb): Fpz - Cz of both, 0.5-20 Hz; per 5-min Portiloop
window, the offset PSG time - Portiloop time with the best normalized correlation; a window counts only inside a
run of >= 3 adjacent windows whose offsets agree within 0.5 s (under 1 % of windows pass on unrelated nights); an
epoch is trusted when the windows around it pass and agree.
"""
import glob
import json
import logging
import os
import re
import sys
import traceback
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil import tz
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's start-up messages
warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated")
if "CODE" not in globals():  # imported from examples/sleep_staging/ of the repository
    CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(CODE).resolve()))  # CODE: set by the notebook that pastes this file
import portiloop.src.simulator  # noqa: E402,F401  (stands in for the Portiloop hardware on a PC)
from portiloop.src.custom.sleep_staging import (FS_IN, LFS_POINTER, NanoSleepNetStep, Preprocessor,  # noqa: E402
                                                 STAGES, TinySleepNetStep)

import matplotlib.pyplot as plt  # noqa: E402
logging.getLogger("fontTools").setLevel(logging.WARNING)  # the Portiloop code logs at INFO: keep PDF saving quiet
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

FS = FS_IN  # 250 Hz: the Portiloop rate; the PSG is resampled to it
EPOCH_S = 30
EP = EPOCH_S * FS
SLEEP_STAGES = ["N1", "N2", "N3", "REM"]
TRIGGERS = ["detection", "stimulation", "stimulation_on"]
HEADER = [f"raw_ch{i}" for i in range(1, 9)] + TRIGGERS
MONTAGES = {  # column (from 0) -> electrode, as in the lab's analysis notebook
    "zambia": {0: "ECG1", 1: "ECG2", 2: "EOG1", 3: "EOG2", 4: "EMG", 5: "Cz", 6: "Fz", 7: "Fpz"},
    "zambia_pz": {0: "ECG1", 1: "ECG2", 2: "EOG1", 3: "EOG2", 4: "Pz", 5: "Cz", 6: "Fz", 7: "Fpz"},
    "psg": {0: "EMG1", 1: "EMG2", 2: "EOG1", 3: "EOG2", 4: "Pz", 5: "Cz", 6: "Fz", 7: "Fpz"},
    "earlier": {0: "Fpz", 1: "Cz", 2: "Fz", 3: "Pz", 4: "EOG1", 5: "EOG2", 6: "EMG1", 7: "EMG2"},
}
CURRENT_LAYOUT_FROM = datetime(2026, 10, 15, tzinfo=tz.UTC)
SCORING_LABELS = {"W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "R": "REM", "REM": "REM"}
IMPEDANCE_KOHM = (1, 50)  # as the lab's analysis notebook
AMPLITUDE_UV = (5, 150)   # plausible median 30-s standard deviation of Fpz - Cz, 0.5-30 Hz
BAND = butter(4, (0.5, 20), btype="bandpass", fs=FS, output="sos")  # alignment
WIN_S, WIDE_S, SEARCH_S, DEC = 300, 60, 20 * 60, 5
TOL_S, MIN_RUN, MAX_GAP_S = 0.5, 3, 1800
TIME_ZONES = ["America/Toronto", "Africa/Lusaka", "Europe/London", "Europe/Paris", "UTC"]


class Problem(Exception):
    """A problem with the data, said in words for the user."""


# ---------------------------------------------------------------- reading
def read_json(path):
    """A companion .json file; tolerates a byte-order mark and UTF-16 (both appear after copying on some computers)."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    return {}


def companion(csv_path, name, kind):
    """<name>_<kind>.json next to the CSV (also when a download added a date to its name), or {}."""
    for path in sorted(csv_path.parent.glob(glob.escape(name) + f"_{kind}.json*")):
        if path.suffix == ".json":
            return read_json(path)
    return {}


def recording_name(path):
    return Path(path).name.split(".csv")[0] if ".csv" in Path(path).name else Path(path).stem


def same_participant(name, psg_path):
    """Whether the PSG's file or folder name has the participant of the Portiloop recording (P01 of P01_SHAM_<date>).
    Several participants can be recorded the same night, so the time alone does not tell whose PSG it is."""
    before_date = re.split(r"_?\d{4}-\d{2}-\d{2}_", name)[0]
    participant = (re.match(r"\D*\d+", before_date) or [before_date])[0]
    pattern = rf"(?<![A-Za-z0-9]){re.escape(participant)}(?!\d)"
    return bool(participant) and any(re.search(pattern, n, re.I) for n in (psg_path.name, psg_path.parent.name))


def portiloop_start(name, local):
    """Local start (naive) from the file name, which the Portiloop writes in UTC; and the UTC time; or (None, None)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", name)
    if not m:
        return None, None
    utc = datetime.strptime(" ".join(m.groups()), "%Y-%m-%d %H-%M-%S").replace(tzinfo=tz.UTC)
    return utc.astimezone(local).replace(tzinfo=None), utc


def read_portiloop(path, montage_choice, local):
    """Fpz, Cz (uV), triggers, metadata, lead-off events, layout, start, and what was repaired."""
    name = recording_name(path)
    meta = companion(path, name, "metadata")
    start, utc = portiloop_start(name, local)
    montage = montage_choice
    if montage == "auto":
        if utc is None:
            raise Problem("The file name has no date, so the electrode layout is unknown: choose it under Options.")
        montage = "zambia" if utc >= CURRENT_LAYOUT_FROM else "earlier"
    columns = {electrode: column for column, electrode in MONTAGES[montage].items()}
    with open(path) as f:
        first = f.readline().strip().split(",")
    try:
        [float(v) for v in first]
        names, skip = HEADER[:len(first)], 0
    except ValueError:
        names, skip = first, 1
    wanted = {"Fpz": columns["Fpz"], "Cz": columns["Cz"], **{t: names.index(t) for t in TRIGGERS if t in names}}
    options = dict(header=None, skiprows=skip, usecols=sorted(set(wanted.values())))
    try:
        table = pd.read_csv(path, dtype=np.float64, **options)
    except (ValueError, pd.errors.ParserError):  # text in a number column, or too many fields on a line
        table = pd.read_csv(path, engine="python", on_bad_lines=lambda fields: [""] * len(names), **options)
        table = table.apply(pd.to_numeric, errors="coerce")  # a damaged line becomes an empty row: times stay right
    data = {key: table[column].to_numpy(np.float64) for key, column in wanted.items()}
    damaged = int((np.isnan(data["Fpz"]) | np.isnan(data["Cz"])).sum())
    for key in ("Fpz", "Cz"):
        data[key] = pd.Series(data[key]).interpolate(limit_direction="both").to_numpy()
    for key in TRIGGERS:
        if key in data:
            data[key] = np.nan_to_num(data[key]) > 0.5
    first_row = int(np.argmax((data["Fpz"] != 0) | (data["Cz"] != 0)))  # the first row is often all zeros
    return {"name": name, "data": data, "meta": meta, "leadoff": companion(path, name, "leadoff"), "start": start,
            "montage": montage, "columns": columns, "damaged": damaged, "first_row": first_row,
            "n": len(data["Fpz"])}


def edf_header(path):
    """Labels, samples per record, record duration, number of records, start (naive local) of an EDF file."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns = int(head[252:256])
        sig = f.read(256 * ns).decode("latin1")
    field = lambda off, w: [sig[off * ns + i * w: off * ns + (i + 1) * w].strip() for i in range(ns)]  # noqa: E731
    d, mo, y = (int(v) for v in head[168:176].decode().split("."))
    hh, mi, ss = (int(v) for v in head[176:184].decode().split("."))
    offsets = np.cumsum([0, 16, 80, 8, 8, 8, 8, 8, 80])  # label, transducer, dim, pmin, pmax, dmin, dmax, prefilt, spr
    return {"labels": field(0, 16), "ns": ns, "nrec": int(head[236:244]), "dur": float(head[244:252]),
            "pmin": np.array(field(offsets[3], 8), float), "pmax": np.array(field(offsets[4], 8), float),
            "dmin": np.array(field(offsets[5], 8), float), "dmax": np.array(field(offsets[6], 8), float),
            "spr": np.array(field(offsets[8], 8), int), "units": field(offsets[2], 8),
            "start": datetime(2000 + y if y < 85 else 1900 + y, mo, d, hh, mi, ss)}


def edf_channel(path, head, label):
    """One EDF channel in uV and its sampling rate."""
    i = head["labels"].index(label)
    data = np.memmap(path, dtype="<i2", mode="r", offset=256 * (head["ns"] + 1),
                     shape=(head["nrec"], head["spr"].sum()))
    starts = np.r_[0, np.cumsum(head["spr"])]
    d = np.asarray(data[:, starts[i]:starts[i + 1]], dtype=np.float64).ravel()
    x = (d - head["dmin"][i]) * (head["pmax"][i] - head["pmin"][i]) / (head["dmax"][i] - head["dmin"][i]) \
        + head["pmin"][i]
    scale = {"V": 1e6, "mV": 1e3, "nV": 1e-3}.get(head["units"][i], 1.0)  # to uV (uV and unknown units kept)
    return x * scale, head["spr"][i] / head["dur"]


def find_psg_channels(labels):
    """(Fpz, Cz) labels, or (Fpz-Cz, None) for a channel already Fpz - Cz, or (None, None)."""
    simple = {re.sub(r"^EEG", "", label.upper().replace(" ", "")).strip("-_"): label for label in labels}
    if "FPZ" in simple and "CZ" in simple:
        return simple["FPZ"], simple["CZ"]
    for key, label in simple.items():  # e.g. Fpz-M2 and Cz-M2: the same reference cancels
        ref = key.split("-", 1)[1] if key.startswith("FPZ-") else None
        if ref and ref != "CZ" and f"CZ-{ref}" in simple:
            return label, simple[f"CZ-{ref}"]
    for key in ("FPZ-CZ", "FPZCZ"):
        if key in simple:
            return simple[key], None
    return None, None


def read_psg(path, fpz_label, cz_label):
    head = edf_header(path)
    if fpz_label is None:
        raise Problem(f"No Fpz and Cz channels found in the PSG; choose them under Options. Channels: {head['labels']}")
    fpz, fs = edf_channel(path, head, fpz_label)
    if cz_label:
        cz, fs_cz = edf_channel(path, head, cz_label)
        if fs_cz != fs:
            raise Problem(f"{fpz_label} and {cz_label} have different sampling rates ({fs} and {fs_cz} Hz).")
        x = fpz - cz
    else:
        x = fpz
    return {"name": Path(path).stem, "x": x, "fs": fs, "start": head["start"], "labels": (fpz_label, cz_label)}


def clock_seconds(text):
    m = re.fullmatch(r"(\d+):(\d+):(\d+)(?: (AM|PM))?(?:\.(\d+))?", text.strip())
    if not m:
        raise Problem(f"Unreadable time '{text}' in the scoring file.")
    h = int(m[1]) % 12 + (12 if m[4] == "PM" else 0) if m[4] else int(m[1])
    return h * 3600 + int(m[2]) * 60 + int(m[3])


def read_scoring(path):
    """Expert stages (RemLogic event export) and the clock time (s of day) of the first epoch."""
    lines = Path(path).read_text(encoding="latin1").splitlines()
    i = next((k for k, line in enumerate(lines) if line.startswith("Sleep Stage\t")), None)
    if i is None:
        raise Problem(f"{Path(path).name} is not a RemLogic event export (no 'Sleep Stage' table).")
    header = lines[i].split("\t")
    t_col = next(k for k, h in enumerate(header) if h.startswith("Time"))
    e_col = header.index("Event")
    rows = [line.split("\t") for line in lines[i + 1:] if line.strip()]
    epochs = [r for r in rows if r[e_col] in SCORING_LABELS]
    if not epochs:
        raise Problem(f"No sleep stages in {Path(path).name}.")
    times = np.array([clock_seconds(r[t_col]) for r in epochs])
    if not np.all(np.diff(times) % 86400 == EPOCH_S):
        raise Problem(f"The scored epochs in {Path(path).name} are not consecutive 30-s epochs.")
    return np.array([SCORING_LABELS[r[e_col]] for r in epochs]), int(times[0])


# ---------------------------------------------------------------- checks
def check(rows, group, item, value, status, note=""):
    rows.append({"group": group, "item": item, "value": value, "status": status, "note": note})


def flat_share(x, fs):
    """Share of 1-s windows in which the signal does not change (electrode off or amplifier saturated)."""
    n = int(fs)
    w = x[:len(x) // n * n].reshape(-1, n)
    return float(np.mean(w.std(axis=1) < 0.1)) if len(w) else 1.0


def amplitude(x, fs):
    """Median over 30-s epochs of the standard deviation of the signal band-passed 0.5-30 Hz (uV)."""
    y = sosfiltfilt(butter(4, (0.5, 30), btype="bandpass", fs=fs, output="sos"), x - np.median(x))
    n = int(EPOCH_S * fs)
    return float(np.median(y[:len(y) // n * n].reshape(-1, n).std(axis=1)))


def amplitude_status(a):
    return "ok" if AMPLITUDE_UV[0] <= a <= AMPLITUDE_UV[1] else "warn"


def lost_periods(leadoff, channels, n_rows):
    """Row ranges when Fpz or Cz (numbers from 1), the reference or the bias had no contact, or files were joined.
    Same reading of the lead-off file as the lab's analysis notebook."""
    periods, open_ = [], {}
    for event in sorted(leadoff.get("events", []), key=lambda e: e["sample"]):
        kind, row = event["event"], int(event["sample"])
        shared = any(word in kind for word in ("gap", "reference", "bias"))
        keys = ["all"] if shared else [c for c in event.get("channels", []) if c in channels]
        starts = kind == "disabled" or kind.endswith("_off") or "not_connected" in kind
        ends = kind == "enabled" or kind.endswith("_recovered") or kind.endswith("_on")
        for key in keys:
            if starts and key not in open_:
                open_[key] = row
            elif ends and key in open_:
                periods.append((open_.pop(key), row))
    return periods + [(row, n_rows) for row in open_.values()]


def check_portiloop(rows, p):
    g = "Portiloop"
    d, meta = p["data"], p["meta"]
    check(rows, g, "Recording", f"{p['n'] / FS / 3600:.2f} h" + (f", starts {p['start']:%Y-%m-%d %H:%M}" if p["start"]
                                                                  else ""), "ok" if p["n"] > EP else "fail",
          "" if p["start"] else "no date in the file name: no clock time")
    fs = meta.get("frequency", FS)
    check(rows, g, "Sampling rate", f"{fs} Hz", "ok" if fs == FS else "fail",
          "" if meta else "no metadata file: assumed 250 Hz")
    check(rows, g, "Electrode layout", f"{p['montage']}: Fpz = ch{p['columns']['Fpz'] + 1}, "
                                       f"Cz = ch{p['columns']['Cz'] + 1}", "info")
    detection = meta.get("channel_detection")
    electrode = MONTAGES[p["montage"]].get(detection - 1, "") if isinstance(detection, int) else ""
    if electrode.startswith(("EOG", "ECG")):
        check(rows, g, "Detection channel", f"ch{detection} = {electrode}", "warn",
              "the Portiloop detected on a non-EEG channel in this layout: is the layout right?")
    if p["damaged"]:
        check(rows, g, "Damaged lines", str(p["damaged"]), "warn", "filled in from their neighbours")
    for key in ("Fpz", "Cz"):
        share = flat_share(d[key][p["first_row"]:], FS)
        check(rows, g, f"{key} without signal", f"{100 * share:.1f} % of the time",
              "ok" if share < 0.05 else "warn" if share < 0.5 else "fail", "flat or saturated 1-s stretches")
    a = amplitude(d["Fpz"][p["first_row"]:] - d["Cz"][p["first_row"]:], FS)
    check(rows, g, "Fpz − Cz amplitude", f"{a:.1f} µV", amplitude_status(a),
          f"median per 30 s, 0.5-30 Hz; EEG is usually {AMPLITUDE_UV[0]}-{AMPLITUDE_UV[1]} µV")
    imp = meta.get("impedances_kohm", {})
    for key in ("Fpz", "Cz"):
        v = imp.get(f"ch{p['columns'][key] + 1}")
        if isinstance(v, (int, float)):
            check(rows, g, f"{key} impedance", f"{v:.1f} kΩ",
                  "ok" if IMPEDANCE_KOHM[0] <= v <= IMPEDANCE_KOHM[1] else "warn",
                  f"measured {meta.get('impedance_check_time', '')}".strip())
    lost = lost_periods(p["leadoff"], {p["columns"]["Fpz"] + 1, p["columns"]["Cz"] + 1}, p["n"])
    minutes = sum(b - a for a, b in lost) / FS / 60
    check(rows, g, "Contact lost", f"{minutes:.1f} min" if p["leadoff"] else "no lead-off file",
          ("ok" if minutes == 0 else "warn") if p["leadoff"] else "info", "Fpz, Cz, reference or bias")
    for kind in ("stimulation", "detection"):
        if kind in d:
            check(rows, g, kind.capitalize() + "s", str(len(onsets(d[kind]))), "info")
    return lost


def check_psg(rows, s):
    g = "PSG"
    check(rows, g, "Recording", f"{len(s['x']) / s['fs'] / 3600:.2f} h, starts {s['start']:%Y-%m-%d %H:%M}", "ok")
    check(rows, g, "Channels", " − ".join(c for c in s["labels"] if c), "ok")
    check(rows, g, "Sampling rate", f"{s['fs']:g} Hz", "ok" if s["fs"] >= 100 else "fail",
          "" if s["fs"] >= 100 else "too low for the staging (needs 100 Hz or more)")
    share = flat_share(s["x"], s["fs"])
    check(rows, g, "Fpz − Cz without signal", f"{100 * share:.1f} % of the time",
          "ok" if share < 0.05 else "warn" if share < 0.5 else "fail", "flat 1-s stretches (amplifier disconnected)")
    a = amplitude(s["x"], s["fs"])
    check(rows, g, "Fpz − Cz amplitude", f"{a:.1f} µV", amplitude_status(a),
          f"median per 30 s, 0.5-30 Hz; EEG is usually {AMPLITUDE_UV[0]}-{AMPLITUDE_UV[1]} µV")


# ---------------------------------------------------------------- alignment
def ncc(a, b):
    """Normalized cross-correlation of a (short) against every position in b; index = start of a in b."""
    n = len(a)
    a = (a - a.mean()) / (a.std() * n + 1e-12)
    full = np.fft.irfft(np.fft.rfft(b, len(b) + n) * np.conj(np.fft.rfft(a, len(b) + n)), len(b) + n)[:len(b) - n + 1]
    c = np.r_[0, np.cumsum(b)]
    c2 = np.r_[0, np.cumsum(b * b)]
    mean = (c[n:] - c[:-n]) / n
    std = np.sqrt(np.maximum((c2[n:] - c2[:-n]) / n - mean ** 2, 1e-12))
    return full / std


def best(a, b, lo, step):
    c = ncc(a, b)
    k = int(np.argmax(c))
    return lo + step * k, float(c[k]), k in (0, len(c) - 1)


def align(port, psg, expected_s):
    """Per 5-min Portiloop window: start (Portiloop s), offset PSG - Portiloop (s), r, locked. Both signals band-passed
    Fpz - Cz at 250 Hz. expected_s: offset from the two clocks, or None to search the whole PSG."""
    coarse = []
    for frac in (0.25, 0.5, 0.75):
        w0 = int(len(port) * frac) - 600 * FS
        lo = 0 if expected_s is None else max(int((expected_s - SEARCH_S) * FS) + w0, 0)
        hi = len(psg) if expected_s is None else min(int((expected_s + SEARCH_S) * FS) + w0 + 1200 * FS, len(psg))
        if w0 < 0 or hi - lo <= 1200 * FS:
            continue
        pos, r, _ = best(port[w0:w0 + 1200 * FS:DEC], psg[lo:hi:DEC], lo, DEC)
        coarse.append((pos - w0, r))
    if not coarse:
        return None
    lag0 = max(coarse, key=lambda c: c[1])[0]
    rows = []
    for t in range(0, len(port) - WIN_S * FS + 1, WIN_S * FS):
        a = port[t:t + WIN_S * FS]
        lo, hi = max(t + lag0 - WIDE_S * FS, 0), min(t + lag0 + (WIDE_S + WIN_S) * FS, len(psg))
        if hi - lo <= WIN_S * FS:
            continue
        pos, _, edge_wide = best(a[::DEC], psg[lo:hi:DEC], lo, DEC)
        lo2, hi2 = max(pos - FS // 5, 0), min(pos + FS // 5 + WIN_S * FS, len(psg))
        if hi2 - lo2 <= WIN_S * FS:
            continue
        pos, r, edge_fine = best(a, psg[lo2:hi2], lo2, 1)
        rows.append((t / FS, (pos - t) / FS, r, edge_wide or edge_fine))
    if not rows:
        return None
    t, lag, r, edge = (np.array(c) for c in zip(*rows))
    informative = np.isfinite(r) & ~edge
    link = (np.diff(t) == WIN_S) & (np.abs(np.diff(lag)) < TOL_S) & informative[1:] & informative[:-1]
    locked = np.zeros(len(t), bool)
    start = 0
    for i in range(len(link) + 1):  # runs of windows joined by links
        if i == len(link) or not link[i]:
            if i - start + 1 >= MIN_RUN:
                locked[start:i + 1] = True
            start = i + 1
    return {"t": t, "lag": lag, "r": r, "locked": locked}


def trusted_epochs(w, lo, hi):
    """Epochs (Portiloop start lo, end hi, s) whose time mapping is trusted: the locked windows around them agree."""
    g = np.flatnonzero(w["locked"])
    t0, t1, lag = w["t"][g], w["t"][g] + WIN_S, w["lag"][g]
    agree = np.abs(np.diff(lag)) < TOL_S
    ok = np.ones(len(g), bool)
    ok[1:] &= agree
    ok[:-1] &= agree
    out = np.zeros(len(lo), bool)
    for e in range(len(lo)):
        a = np.searchsorted(t0, lo[e], side="right") - 1
        b = np.searchsorted(t1, hi[e], side="left")
        if a >= 0 and b < len(g) and b >= a:
            out[e] = ok[a:b + 1].all() and t0[b] - t1[a] <= MAX_GAP_S
    return out


# ---------------------------------------------------------------- staging and measures
def stage(fpz_cz):
    """Logits of both models for consecutive 30-s epochs from the first sample, causally, as on the Portiloop."""
    for step in (TinySleepNetStep, NanoSleepNetStep):
        model = step.FOLDER / step.FILES[0]
        with open(model, "rb") as f:
            if f.read(len(LFS_POINTER)) == LFS_POINTER:
                raise Problem(f"{model} is a Git LFS placeholder, not the model: install git-lfs, then run "
                              "'git lfs pull' in the portiloop-software folder.")
    preprocessor = Preprocessor(fpz=0, cz=1)
    tiny, nano = TinySleepNetStep(TinySleepNetStep.FOLDER), NanoSleepNetStep(NanoSleepNetStep.FOLDER)
    points = np.column_stack([fpz_cz, np.zeros(len(fpz_cz))])
    out = [(tiny.step(e), nano.step(e)) for e in preprocessor.add_datapoints(points)]
    return np.array([t for t, _ in out]).reshape(-1, 5), np.array([n for _, n in out]).reshape(-1, 5)


def names(logits):
    return np.array([STAGES[i] for i in logits.argmax(axis=1)], dtype=object)


def onsets(flag):
    rows = np.flatnonzero(flag[1:] & ~flag[:-1]) + 1
    return np.r_[0, rows] if flag[0] else rows


def longest_constant_run(x):
    change = np.flatnonzero(np.diff(x) != 0)
    return int(np.diff(np.r_[-1, change, len(x) - 1]).max())


def sleep_measures(hypnogram):
    """Standard sleep measures (AASM definitions) of a 30-s hypnogram running from lights off to lights on."""
    m = EPOCH_S / 60
    asleep = hypnogram != "W"
    out = {"epochs": len(hypnogram), "TIB_min": len(hypnogram) * m, "TST_min": asleep.sum() * m}
    out["sleep_efficiency_pct"] = 100 * out["TST_min"] / out["TIB_min"] if len(hypnogram) else np.nan
    out.update(dict.fromkeys(["sleep_onset_latency_min", "SPT_min", "WASO_min", "awakenings", "stage_shifts",
                              "N3_latency_from_onset_min", "REM_latency_from_onset_min"], np.nan))
    if asleep.any():
        onset, end = int(np.argmax(asleep)), len(hypnogram) - int(np.argmax(asleep[::-1]))
        period = hypnogram[onset:end]
        wake = period == "W"
        out.update(sleep_onset_latency_min=onset * m, SPT_min=len(period) * m, WASO_min=wake.sum() * m,
                   awakenings=int((wake[1:] & ~wake[:-1]).sum()), stage_shifts=int((period[1:] != period[:-1]).sum()))
        for s in ("N3", "REM"):
            hits = np.flatnonzero(period == s)
            out[f"{s}_latency_from_onset_min"] = hits[0] * m if len(hits) else np.nan
    out["W_min"] = (~asleep).sum() * m
    for s in SLEEP_STAGES:
        out[f"{s}_min"] = (hypnogram == s).sum() * m
        out[f"{s}_pct_TST"] = 100 * (hypnogram == s).sum() / asleep.sum() if asleep.any() else np.nan
    return out


def agreement(y, p):
    """Cohen's kappa, accuracy and per-stage F1 of predicted stages p against expert stages y."""
    yi = np.array([STAGES.index(s) for s in y])
    pi = np.array([STAGES.index(s) for s in p])
    conf = np.bincount(yi * 5 + pi, minlength=25).reshape(5, 5)
    n = conf.sum()
    po, pe = np.trace(conf) / n, (conf.sum(0) * conf.sum(1)).sum() / n ** 2
    out = {"epochs": int(n), "kappa": (po - pe) / (1 - pe), "accuracy_pct": 100 * po}
    for k, s in enumerate(STAGES):
        tp, fp, fn = conf[k, k], conf[:, k].sum() - conf[k, k], conf[k, :].sum() - conf[k, k]
        out[f"F1_{s}"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return out


# ---------------------------------------------------------------- figures
NAVY, ACCENT, PSG_GREY, ORANGE = "#102844", "#3B76A8", "#8491A0", "#E08A3C"
GRID, INNER_FACE, INNER_EDGE, HATCH, TEXT = "#E6EBF0", "#F8FAFC", "#DCE3EA", "#C3CCD7", "#1E293B"
STIM_COLOUR = "#D55E00"
LEVEL = {"W": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}
CM = 1 / 2.54
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 7,
         "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": "#7A8696", "xtick.color": "#7A8696",
         "ytick.color": "#7A8696", "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "axes.linewidth": 0.6,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
         "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42}


def cm_axes(fig, rect):
    """Invisible axes at rect (figure fraction) whose units are cm."""
    ax = fig.add_axes(rect)
    ax.axis("off")
    w = fig.get_figwidth() * 2.54 * rect[2]
    h = fig.get_figheight() * 2.54 * rect[3]
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    return ax, w, h


def rounded(ax, x, y, w, h, face, edge, radius, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc=face, ec=edge, lw=lw, boxstyle=f"round,pad=0,rounding_size={radius}"))


def framed(size_cm, title, detail=""):
    """A figure framed as a grey rounded card with a navy header bar. Returns the figure and the content
    area (left, bottom, right, top) in figure fractions."""
    W, H = size_cm
    fig = plt.figure(figsize=(W * CM, H * CM), dpi=150)
    card, w, h = cm_axes(fig, (0, 0, 1, 1))
    rounded(card, 0.05, 0.05, w - 0.1, h - 0.45, "white", "#ADADAD", 0.3)
    bar, bw, bh = cm_axes(fig, (0.3 / W, 1 - 0.75 / H, 1 - 0.6 / W, 0.65 / H))
    rounded(bar, 0, 0, bw, bh, NAVY, "none", 0.08)
    bar.text(0.3, bh / 2, title, ha="left", va="center", color="white", fontsize=8, fontweight="bold")
    bar.text(bw - 0.3, bh / 2, detail, ha="right", va="center", color="white", fontsize=7)
    return fig, (0.5 / W, 0.35 / H, 1 - 0.4 / W, 1 - 1.0 / H)


def label_card(fig, text, centre, size_cm, bold=True, fontsize=7):
    W, H = fig.get_figwidth() * 2.54, fig.get_figheight() * 2.54
    ax, w, h = cm_axes(fig, (centre[0] - size_cm[0] / W / 2, centre[1] - size_cm[1] / H / 2, size_cm[0] / W,
                             size_cm[1] / H))
    rounded(ax, 0.01, 0.01, w - 0.02, h - 0.02, INNER_FACE, INNER_EDGE, 0.1)
    ax.text(w / 2, h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold else "normal",
            color=NAVY)


def hypnogram(ax, t, stages):
    """One horizontal segment per run of a stage (REM in blue), joined by thin verticals; missing epochs blank."""
    previous = None
    edges = np.r_[0, np.flatnonzero(stages[1:] != stages[:-1]) + 1, len(stages)]
    for a, b in zip(edges[:-1], edges[1:]):
        s = stages[a]
        if s not in LEVEL:
            previous = None
            continue
        if previous is not None:
            ax.plot([t[a], t[a]], [previous, LEVEL[s]], color="#8B97A8", lw=0.35, zorder=1)
        ax.plot([t[a], t[b]], [LEVEL[s]] * 2, color=ACCENT if s == "REM" else NAVY, lw=1.5 if s == "REM" else 1.1,
                solid_capstyle="butt", zorder=2)
        previous = LEVEL[s]


def figure_staging(r):
    """a. Full-night staging: expert (if any) and the model on each device, disagreement strips, kappa cards,
    stimulations above."""
    table = r["epochs"]
    rows = [(label, column) for label, column in (("Expert", "expert"), ("Portiloop signal", "portiloop"),
                                                  ("PSG signal", "psg")) if column in table]
    events = r["events"]
    stims = events.loc[(events["event"] == "stimulation") & events["epoch"].ge(0), "grid_s"] if len(events) else []
    has_stims = len(stims) > 0
    W, H = 17.0, 1.6 + 1.75 * len(rows) + (0.8 if has_stims else 0)
    fig, (L, B, R, T) = framed((W, H), "Full-night staging", f"{r['model']} · automatic")
    with_expert = "expert" in table
    left, right = L + 3.4 / W, R - (2.6 / W if with_expert else 0.3 / W)
    bottom, top = B + 1.1 / H, T - 0.15 / H
    hours = r["grid_clock_h"] + np.arange(len(table) + 1) * EPOCH_S / 3600
    stack = (["stim"] if has_stims else []) + [c for _, c in rows]
    heights = [0.5 if c == "stim" else 1.45 for c in stack]
    unit = (top - bottom) / sum(heights)
    y, axes = top, []
    for c, hgt in zip(stack, heights):
        y -= hgt * unit
        ax = fig.add_axes((left, y + 0.06 * unit, right - left, (hgt - 0.12) * unit),
                          sharex=axes[0] if axes else None)
        axes.append(ax)
        if c == "stim":
            ax.eventplot([np.asarray(stims) / 3600 + r["grid_clock_h"]], colors=STIM_COLOUR, linelengths=0.8,
                         linewidths=0.3)
            ax.set_yticks([1], ["stim."])
            ax.tick_params(axis="y", length=0, labelsize=6)
            ax.spines[["left", "bottom"]].set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)
            label_card(fig, "Stimulations", (L + 1.4 / W, y + hgt * unit / 2), (2.4, 0.5), fontsize=6.3)
            continue
        label = dict((col, lab) for lab, col in rows)[c]
        stages = table[c].to_numpy(dtype=object)
        for level in range(5):
            ax.axhline(level, color=GRID, lw=0.5, zorder=0)
        hypnogram(ax, hours, stages)
        ticks, labels = [4, 3, 2, 1, 0], ["W", "REM", "N1", "N2", "N3"]
        if with_expert and c != "expert":
            scored = table[f"{c}_scored"].to_numpy()
            diff = scored & (stages != table["expert"].to_numpy(dtype=object))
            strip = (-1.05, 0.5)
            ax.broken_barh([(hours[j], hours[j + 1] - hours[j]) for j in np.flatnonzero(scored)], strip, color=GRID,
                           lw=0, zorder=0)
            ax.broken_barh([(hours[j], hours[j + 1] - hours[j]) for j in np.flatnonzero(diff)], strip, color=ORANGE,
                           lw=0, zorder=1)
            ticks, labels = ticks + [-0.8], labels + ["≠"]
            k = r["agreement"].get(label)
            if k:
                label_card(fig, f"κ = {k['kappa']:.2f}", (R - 1.3 / W, y + hgt * unit / 2), (2.2, 0.8), fontsize=7.5)
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="y", length=0, labelsize=6, pad=2)
        if ticks[-1] < 0:
            ax.get_yticklabels()[-1].set_color(ORANGE)
        ax.set_ylim(-1.15 if ticks[-1] < 0 else -0.4, 4.4)
        ax.spines["left"].set_visible(False)
        label_card(fig, label, (L + 1.4 / W, y + hgt * unit / 2), (2.4, 0.6))
        if c != stack[-1]:
            ax.tick_params(axis="x", length=0, labelbottom=False)
            ax.spines["bottom"].set_visible(False)
        inside = np.flatnonzero(table["lights_off_to_on"].to_numpy())
        for a, b in ((hours[0], hours[inside[0]]), (hours[inside[-1] + 1], hours[-1])):
            if b > a:
                ax.axvspan(a, b, color="#EEF1F4", lw=0, zorder=-1)
    axes[0].set_xlim(hours[0], hours[-1])
    ticks = np.arange(np.ceil(hours[0]), hours[-1] + 1e-9, 1)
    axes[-1].set_xticks(ticks, [f"{int(h) % 24:02d}:00" if r["clock"] else f"{h:g} h" for h in ticks])
    axes[-1].set_xlabel(f"Clock time ({r['time_zone']})" if r["clock"] else "Hours", labelpad=1)
    legend, lw_, _ = cm_axes(fig, (left, B + 0.05 / H, right - left, 0.4 / H))
    x = 0
    if with_expert:
        legend.add_patch(Rectangle((x, 0.1), 0.45, 0.2, fc=ORANGE, ec="none"))
        legend.text(x + 0.6, 0.2, "≠ disagreement with the expert (grey: compared epochs)", va="center", fontsize=6)
        x += 6.6
    if (~table["lights_off_to_on"]).any():
        legend.add_patch(Rectangle((x, 0.1), 0.45, 0.2, fc="#EEF1F4", ec="none"))
        legend.text(x + 0.6, 0.2, "outside lights off to on", va="center", fontsize=6)
    return fig


def figure_spectra(r):
    """b. Signal quality: median power spectrum of Fpz - Cz per stage, for each device."""
    sp = r["spectra"]
    stages = [s for s in ("W", "N2", "N3", "REM") if sp["n"].get(s, 0) >= 3]
    if not stages:
        return None
    W, H = 8.6, 8.2
    fig, (L, B, R, T) = framed((W, H), "Signal quality", "Power spectra")
    left, bottom, right, top, gx, gy = L + 1.2 / W, B + 1.3 / H, R - 0.2 / W, T - 0.2 / H, 0.35 / W, 0.5 / H
    w, h = (right - left - gx) / 2, (top - bottom - gy) / 2
    f = sp["f"]
    band = (f >= 0.5) & (f <= 30)
    axes = []
    for i, s in enumerate(stages):
        col, row = i % 2, i // 2
        ax = fig.add_axes((left + col * (w + gx), bottom + (1 - row) * (h + gy), w, h),
                          sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        for device, colour in (("psg", PSG_GREY), ("portiloop", ACCENT)):
            if s in sp.get(device, {}):
                ax.semilogy(f[band], sp[device][s][band], color=colour, lw=1.0)
        ax.text(0.96, 0.92, f"{s}  (n = {sp['n'][s]})", transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
                fontweight="bold", color=NAVY)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(which="minor", length=0)
        if col:
            ax.tick_params(labelleft=False)
        if row == 0 and len(stages) > 2:
            ax.tick_params(labelbottom=False)
    axes[0].set_xlim(0.5, 30)
    axes[0].set_xticks([1, 10, 20, 30])
    fig.text((left + right) / 2, bottom - 0.75 / H, "Frequency (Hz)", ha="center", fontsize=7)
    fig.text(L + 0.25 / W, (bottom + top) / 2, "Power (µV²/Hz)", rotation=90, ha="center", va="center", fontsize=7)
    legend, _, _ = cm_axes(fig, (left, B + 0.05 / H, right - left, 0.35 / H))
    x = 0
    for device, colour, text in (("portiloop", ACCENT, "Portiloop"), ("psg", PSG_GREY, "PSG")):
        if device in sp:
            legend.plot([x, x + 0.5], [0.17, 0.17], color=colour, lw=1.3)
            legend.text(x + 0.65, 0.17, text, va="center", fontsize=6.3)
            x += 2.4
    legend.text(x + 0.3, 0.17, f"stages: {sp['reference']}", va="center", fontsize=6, color="#64748B")
    return fig


UV_PER_CM = 150  # c: one vertical scale for every trace


def figure_raw(r):
    """c. Raw signal: 10 s of Fpz - Cz per stage, for each device, all at UV_PER_CM."""
    ex = r["excerpts"]
    if not ex:
        return None
    devices = [d for d in ("portiloop", "psg") if any(d in e for e in ex.values())]
    gap_uv, row_cm = 110, 0.4 + 0.9 * len(devices)
    W, H = 8.6, 2.0 + row_cm * len(ex)
    fig, (L, B, R, T) = framed((W, H), "Raw signal", "10-s excerpts" + (", Portiloop vs. PSG" if len(devices) == 2
                                                                         else ""))
    left, right, bottom, top = L + 2.3 / W, R - 1.5 / W, B + 0.7 / H, T - 0.15 / H
    hrow = (top - bottom) / len(ex)
    span_uv = hrow * H * UV_PER_CM
    for i, (s, e) in enumerate(ex.items()):
        y0 = top - (i + 1) * hrow
        ax = fig.add_axes((left, y0, right - left, hrow))
        ax.axis("off")
        centre = (len(devices) - 1) * gap_uv / 2
        for k, device in enumerate(devices):
            if device in e:
                colour = ACCENT if device == "portiloop" else PSG_GREY
                t = np.arange(len(e[device])) / FS
                ax.plot(t, e[device] - k * gap_uv + centre, color=colour, lw=0.5)
                if i == 0:
                    ax.text(10.2, -k * gap_uv + centre, "Portiloop" if device == "portiloop" else "PSG",
                            color=colour, fontsize=6.3, va="center")
        ax.set_ylim(-span_uv / 2, span_uv / 2)
        ax.set_xlim(0, 10)
        label_card(fig, s, (L + 1.0 / W, y0 + hrow / 2 + 0.12 / H), (1.4, 0.5))
        fig.text(L + 1.0 / W, y0 + hrow / 2 - 0.3 / H, e["clock"], ha="center", fontsize=5.5, color="#64748B")
    bar, bw, _ = cm_axes(fig, (right - 1.6 / W, B + 0.05 / H, 1.6 / W, 0.6 / H))
    one_s = (right - left) * W / 10
    bar.plot([bw - one_s - 0.6, bw - 0.6, bw - 0.6], [0.05, 0.05, 0.05 + 50 / UV_PER_CM], color=TEXT, lw=0.7)
    bar.text(bw - one_s / 2 - 0.6, 0.0, "1 s", ha="center", va="top", fontsize=6)
    bar.text(bw - 0.5, 0.3, "50 µV", va="center", fontsize=6)
    return fig


# ---------------------------------------------------------------- one recording, all steps
def excerpt(x, fs_x, epoch_start_s, centre_s):
    """10 s of x around centre_s (s from the start of the epoch), display-filtered 0.3-35 Hz."""
    a = int((epoch_start_s + centre_s - 5) * fs_x)
    seg = x[max(a - int(5 * fs_x), 0):a + int(15 * fs_x)]
    seg = sosfiltfilt(butter(4, (0.3, 35), btype="bandpass", fs=fs_x, output="sos"), seg - seg.mean())
    seg = seg[int(5 * fs_x):int(15 * fs_x)]
    return resample_poly(seg, FS, int(fs_x)) if fs_x != FS else seg


def analyse(sel, log=print):
    """Everything for one selection (dict: portiloop, psg, scoring paths or None; psg_channels; montage; time_zone;
    lights; model). Returns the results dict; raises Problem with a message for the user."""
    local = tz.gettz(sel["time_zone"])
    checks = []
    r = {"checks": checks, "model": sel["model"], "time_zone": sel["time_zone"], "agreement": {}, "excerpts": {},
         "events": pd.DataFrame(), "aligned": None}
    port = psg = None
    if sel.get("portiloop"):
        log("Reading the Portiloop recording...")
        port = read_portiloop(sel["portiloop"], sel["montage"], local)
        lost = check_portiloop(checks, port)
    if sel.get("psg"):
        log("Reading the PSG...")
        psg = read_psg(sel["psg"], *sel["psg_channels"])
        check_psg(checks, psg)
    if port is None and psg is None:
        raise Problem("Choose a Portiloop recording, a PSG, or both.")
    r["name"] = port["name"] if port else psg["name"]

    # the 30-s grid: the PSG's (from the first scored epoch) when there is a PSG, otherwise the Portiloop's
    y = None
    if psg is not None:
        x250 = resample_poly(psg["x"], FS, int(psg["fs"])) if psg["fs"] != FS else psg["x"]
        begin_s = 0.0
        if sel.get("scoring"):
            y, first_clock = read_scoring(sel["scoring"])
            begin_s = (first_clock - (psg["start"].hour * 3600 + psg["start"].minute * 60 + psg["start"].second)) \
                % 86400
            fit = min(len(y), int((len(psg["x"]) / psg["fs"] - begin_s) // EPOCH_S))
            check(checks, "Expert scoring", "Scored epochs", f"{len(y)} ({len(y) * EPOCH_S / 3600:.2f} h)",
                  "ok" if fit >= len(y) - 3 else "warn",
                  f"starts {begin_s / 60:.1f} min into the PSG" + (f"; {len(y) - fit} epochs past its end, dropped"
                                                                   if fit < len(y) else ""))
            y = y[:fit]
            n_epochs = len(y)
        else:
            n_epochs = int(len(x250) / FS - begin_s) // EPOCH_S
        grid_start = psg["start"] + timedelta(seconds=begin_s)
        b = int(round(begin_s * psg["fs"]))
        raw = psg["x"][b:b + int(n_epochs * EPOCH_S * psg["fs"])]
        flat = np.array([longest_constant_run(e) >= psg["fs"] for e in raw.reshape(n_epochs, -1)])
        log("Staging the PSG signal...")
        psg_stream = x250[int(round(begin_s * FS)):int(round(begin_s * FS)) + n_epochs * EP]
        psg_tiny, psg_nano = stage(psg_stream - psg_stream[0])
    else:
        n_epochs = (port["n"] - port["first_row"]) // EP
        grid_start = port["start"] + timedelta(seconds=port["first_row"] / FS) if port["start"] else None
        flat = np.zeros(n_epochs, bool)
    table = pd.DataFrame({"epoch": np.arange(n_epochs), "grid_s": EPOCH_S * np.arange(n_epochs)})
    table["clock_time"] = [(grid_start + timedelta(seconds=float(s))).strftime("%Y-%m-%d %H:%M:%S")
                           for s in table["grid_s"]] if grid_start else ""
    if y is not None:
        table["expert"] = y
    if psg is not None:
        table["psg"], table["psg_nanosleepnet"] = names(psg_tiny if sel["model"] == "TinySleepNet" else psg_nano), \
            names(psg_nano if sel["model"] == "TinySleepNet" else psg_tiny)
        table["psg_no_signal"] = flat

    # the Portiloop on the grid
    port_stream = None
    if port is not None:
        d = port["data"]
        lost_rows = np.zeros(port["n"], bool)
        for a, b2 in lost:
            lost_rows[a:b2] = True
        if psg is not None:
            log("Aligning the two devices (a minute or two)...")
            fpz_cz = d["Fpz"] - d["Cz"]
            expected = (port["start"] - psg["start"]).total_seconds() if port["start"] else None
            w = align(sosfiltfilt(BAND, fpz_cz - fpz_cz[0]), sosfiltfilt(BAND, x250 - x250[0]), expected)
            n_locked = int(w["locked"].sum()) if w else 0
            if not n_locked:
                check(checks, "Alignment", "Portiloop ↔ PSG", "could not line up the two signals", "fail",
                      "different nights, wrong date in a file name, or a poor signal on one device; each device is "
                      "analysed on its own below")
            else:
                g = w["locked"]
                centre_psg = w["t"][g] + WIN_S / 2 + w["lag"][g]
                lag_at = lambda s: np.interp(s, centre_psg, w["lag"][g])  # noqa: E731
                starts = begin_s + EPOCH_S * np.arange(n_epochs)
                p0, p1 = starts - lag_at(starts), starts + EPOCH_S - lag_at(starts + EPOCH_S)
                inside = (p0 >= 0) & (p1 * FS < port["n"] - 1)
                if not inside.any():
                    check(checks, "Alignment", "Portiloop ↔ PSG", "the two recordings do not overlap", "fail")
                else:
                    first, last = np.flatnonzero(inside)[[0, -1]]
                    t_psg = starts[first] + np.arange((last - first + 1) * EP) / FS
                    idx = np.clip(np.round((t_psg - lag_at(t_psg)) * FS).astype(int), 0, port["n"] - 1)
                    port_stream = fpz_cz[idx]
                    trusted = np.zeros(n_epochs, bool)
                    trusted[first:last + 1] = trusted_epochs(w, idx[::EP] / FS, idx[EP - 1::EP] / FS)
                    in_span = np.zeros(n_epochs, bool)
                    in_span[first:last + 1] = True
                    lost_ep = np.zeros(n_epochs, bool)
                    lost_ep[first:last + 1] = lost_rows[idx].reshape(-1, EP).any(axis=1)
                    r["aligned"] = {"first": first, "trusted": trusted, "in_span": in_span, "lost": lost_ep,
                                    "lag_port": (w["t"][g] + WIN_S / 2, w["lag"][g])}
                    share = trusted[in_span].mean()
                    check(checks, "Alignment", "Portiloop ↔ PSG",
                          f"PSG = Portiloop {np.median(w['lag'][g]):+.1f} s; {g.sum()} of {len(g)} 5-min windows "
                          f"line up; {trusted.sum()} of {in_span.sum()} common epochs trusted",
                          "ok" if share >= 0.8 else "warn",
                          "" if share >= 0.8 else "epochs whose timing is not trusted are left out of comparisons")
        if r["aligned"]:
            log("Staging the Portiloop signal...")
            a = r["aligned"]
            tiny, nano = stage(port_stream - port_stream[0])
            for col, logits in (("portiloop", tiny if sel["model"] == "TinySleepNet" else nano),
                                ("portiloop_nanosleepnet", nano if sel["model"] == "TinySleepNet" else tiny)):
                table[col] = np.where(a["in_span"], "", "")
                table.loc[a["first"]:a["first"] + len(logits) - 1, col] = names(logits)
            table["portiloop_timing_trusted"] = a["trusted"]
            table["portiloop_contact_lost"] = a["lost"]
            port_rows = np.full(n_epochs, -1)
            port_rows[a["in_span"]] = idx[::EP][:a["in_span"].sum()]
        elif psg is None:
            log("Staging the Portiloop signal...")
            fpz_cz = d["Fpz"][port["first_row"]:] - d["Cz"][port["first_row"]:]
            tiny, nano = stage(fpz_cz)
            table["portiloop"] = names(tiny if sel["model"] == "TinySleepNet" else nano)
            table["portiloop_nanosleepnet"] = names(nano if sel["model"] == "TinySleepNet" else tiny)
            port_rows = port["first_row"] + EP * np.arange(n_epochs)
            table["portiloop_contact_lost"] = [lost_rows[a:a + EP].any() for a in port_rows]
            port_stream = fpz_cz[:n_epochs * EP]
        else:
            port_rows = None  # not aligned: analysed on its own grid in a second pass (see below)

        # stimulations and detections, with the stage at that time
        if port_rows is not None:
            events = []
            for kind in ("stimulation", "detection"):
                if kind not in d:
                    continue
                rows = onsets(d[kind])
                if psg is not None:
                    centre, lag = r["aligned"]["lag_port"]
                    grid_s = rows / FS + np.interp(rows / FS, centre, lag) - begin_s
                else:
                    grid_s = (rows - port["first_row"]) / FS
                epoch = np.floor(grid_s / EPOCH_S).astype(int)
                epoch[(epoch < 0) | (epoch >= n_epochs)] = -1
                ev = pd.DataFrame({"event": kind, "sample": rows, "time_s": np.round(rows / FS, 3),
                                   "grid_s": np.round(grid_s, 3), "epoch": epoch})
                ev["clock_time"] = [(grid_start + timedelta(seconds=float(s))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                                    for s in grid_s] if grid_start else ""
                if kind == "stimulation" and "stimulation_on" in d:
                    ev["sound_on"] = d["stimulation_on"][rows]
                for col in ("expert", "portiloop", "psg"):
                    if col in table:
                        ev[f"stage_{col}"] = np.where(epoch >= 0, table[col].to_numpy(dtype=object)[epoch], "")
                events.append(ev)
            r["events"] = pd.concat(events, ignore_index=True) if events else pd.DataFrame()

    # lights off / on
    inside = np.ones(n_epochs, bool)
    if sel.get("lights") and grid_start:
        clock = grid_start + timedelta(seconds=0)

        def nearest(text, ref):
            h, m = map(int, text.split(":"))
            options = [datetime(d.year, d.month, d.day, h, m) for d in
                       (ref.date() + timedelta(days=k) for k in (-1, 0, 1))]
            return min(options, key=lambda t: abs(t - ref))
        off = nearest(sel["lights"][0], clock)
        on = nearest(sel["lights"][1], clock + timedelta(seconds=n_epochs * EPOCH_S))
        s = table["grid_s"].to_numpy()
        inside = (s >= (off - grid_start).total_seconds()) & (s + EPOCH_S <= (on - grid_start).total_seconds())
        if not inside.any():
            raise Problem(f"No epoch between lights off {off:%H:%M} and lights on {on:%H:%M}.")
    elif sel.get("lights"):
        check(checks, "Lights", "Lights off / on", "not used", "warn", "no clock time (no date in the file name)")
    table["lights_off_to_on"] = inside

    # comparisons with the expert: the same epochs for both devices
    if y is not None:
        common = ~flat & inside
        if "portiloop" in table:
            common &= table["portiloop_timing_trusted"].to_numpy()
        for col, label in (("portiloop", "Portiloop signal"), ("psg", "PSG signal")):
            if col in table:
                table[f"{col}_scored"] = common
                if common.sum():
                    r["agreement"][label] = agreement(table.loc[common, "expert"].to_numpy(),
                                                      table.loc[common, col].to_numpy())
        check(checks, "Expert scoring", "Compared epochs", f"{common.sum()} of {n_epochs}",
              "ok" if common.mean() > 0.6 else "warn",
              "with PSG signal" + (", trusted timing" if "portiloop" in table else "") + ", lights off to on")

    # sleep measures for each stage source
    measures = {}
    for col, label in (("expert", "Expert"), ("portiloop", "Portiloop signal"), ("psg", "PSG signal")):
        if col in table:
            stages = table[col].to_numpy(dtype=object)
            measures[label] = sleep_measures(stages[inside & (stages != "")])
            if len(r["events"]):
                stims = r["events"][(r["events"]["event"] == "stimulation") & (r["events"]["epoch"] >= 0)]
                stims = stims[inside[stims["epoch"].to_numpy()]]
                m = measures[label]
                m["stimulations"] = len(stims)
                for s in STAGES:
                    m[f"stimulations_{s}"] = int((stims[f"stage_{col}"] == s).sum())
                for s in STAGES:
                    minutes = m["W_min"] if s == "W" else m[f"{s}_min"]
                    m[f"stimulations_per_min_{s}"] = m[f"stimulations_{s}"] / minutes if minutes else np.nan
                m["stimulations_in_N2_N3_pct"] = 100 * stims[f"stage_{col}"].isin(["N2", "N3"]).mean() \
                    if len(stims) else np.nan
    r["measures"] = pd.DataFrame(measures)

    # spectra and raw excerpts per stage, on epochs every source agrees to use
    reference = "expert" if y is not None else ("portiloop" if "portiloop" in table else "psg")
    usable = inside & ~flat & (table[reference].to_numpy(dtype=object) != "")
    if "portiloop_timing_trusted" in table:
        usable &= table["portiloop_timing_trusted"].to_numpy()
    if "portiloop_contact_lost" in table:
        usable &= ~table["portiloop_contact_lost"].to_numpy()
    streams = {}
    if port_stream is not None:
        streams["portiloop"] = (port_stream, r["aligned"]["first"] if r["aligned"] else 0)
    if psg is not None:
        streams["psg"] = (psg_stream, 0)
    sp = {"reference": {"expert": "expert", "portiloop": "Portiloop model", "psg": "PSG model"}[reference], "n": {}}
    for device, (x, first) in streams.items():
        sp[device] = {}
        for s in STAGES:
            ep = np.flatnonzero(usable & (table[reference] == s).to_numpy())
            ep = ep[(ep >= first) & ((ep - first + 1) * EP <= len(x))]
            sp["n"][s] = len(ep)
            if len(ep) >= 3:
                f, p = welch(np.stack([x[(e - first) * EP:(e - first + 1) * EP] for e in ep]), fs=FS, nperseg=4 * FS,
                             axis=1)
                sp[device][s], sp["f"] = np.median(p, axis=0), f
    if "f" in sp:
        r["spectra"] = sp
    agree = usable.copy()
    display_band = butter(4, (0.3, 35), btype="bandpass", fs=FS, output="sos")
    for x, first in streams.values():  # no artefact (> 300 uV peak to peak, 0.3-35 Hz) in the epoch, on any device
        n_in = min(len(x) // EP, n_epochs - first)
        ptp = np.full(n_epochs, np.inf)
        ptp[first:first + n_in] = np.ptp(sosfiltfilt(display_band, x[:n_in * EP] - x[0]).reshape(n_in, EP), axis=1)
        agree &= ptp < 300
    for col in ("expert", "portiloop", "psg"):
        if col in table and col != reference:
            agree &= table[col].to_numpy(dtype=object) == table[reference].to_numpy(dtype=object)
    rng = np.random.default_rng(0)
    for s in ("W", "N2", "N3", "REM"):
        ep = np.flatnonzero(agree & (table[reference] == s).to_numpy())
        ep = [e for e in ep if all(e - first >= 1 and (e - first + 2) * EP <= len(x)  # 5 s margins for the filter
                                   for x, first in streams.values())]
        if not ep:
            continue
        x0, f0 = next(iter(streams.values()))
        if s in ("N2", "N3"):  # the epoch with the median sigma (N2) or slow-wave (N3) strength; centred on its peak
            lo, hi = (11, 16) if s == "N2" else (0.5, 2)
            sos = butter(4, (lo, hi), btype="bandpass", fs=FS, output="sos")
            strength, centre = [], []
            for e in ep:
                seg = sosfiltfilt(sos, x0[(e - f0) * EP:(e - f0 + 1) * EP])
                strength.append(np.abs(seg).max() if s == "N2" else -seg.min())
                centre.append(np.clip((np.argmax(np.abs(seg)) if s == "N2" else np.argmin(seg)) / FS, 5, 25))
            k = int(np.argsort(strength)[len(strength) // 2])
            e, c = ep[k], centre[k]
        else:
            e, c = ep[int(rng.integers(len(ep)))], 15.0
        r["excerpts"][s] = {dev: excerpt(x, FS, (e - first) * EPOCH_S, c) for dev, (x, first) in streams.items()}
        r["excerpts"][s]["clock"] = str(table.loc[e, "clock_time"])[11:19]

    r["epochs"] = table
    r["streams"] = streams  # for the EXPLORE tab
    r["clock"] = grid_start is not None
    r["grid_clock_h"] = (grid_start.hour + grid_start.minute / 60 + grid_start.second / 3600) if grid_start else 0.0

    # a Portiloop recording that could not be aligned: analyse it on its own as well
    if port is not None and psg is not None and not r["aligned"]:
        log("Analysing the Portiloop recording on its own...")
        r["name"] = psg["name"]  # the PSG result; the Portiloop one keeps the Portiloop name
        r["portiloop_alone"] = analyse({**sel, "psg": None, "scoring": None}, log)
    return r


def save(r, results_folder):
    """Every result of one recording in results/<name>/; returns the folder."""
    out = Path(results_folder) / r["name"]
    out.mkdir(parents=True, exist_ok=True)
    n = r["name"]
    r["epochs"].to_csv(out / f"{n}_epochs.csv", index=False)
    if len(r["events"]):
        r["events"].to_csv(out / f"{n}_events_with_stage.csv", index=False)
    r["measures"].round(3).to_csv(out / f"{n}_sleep_measures.csv", index_label="measure")
    pd.DataFrame(r["checks"]).to_csv(out / f"{n}_data_checks.csv", index=False)
    if r["agreement"]:
        pd.DataFrame(r["agreement"]).round(3).to_csv(out / f"{n}_agreement_with_expert.csv", index_label="measure")
    for key, fig in r.get("figures", {}).items():
        for suffix in (".png", ".pdf", ".svg"):
            fig.savefig(out / f"{n}_{key}{suffix}", dpi=300)
    return out


# ---------------------------------------------------------------- the panel
STATUS = {"ok": ("✔", "#2E7D32"), "warn": ("⚠", "#B26A00"), "fail": ("✖", "#C62828"), "info": ("ℹ", "#546E7A")}


def checks_html(rows):
    html = ["<table style='border-collapse:collapse;font-size:13px'>"]
    group = None
    for c in rows:
        if c["group"] != group:
            group = c["group"]
            html.append(f"<tr><td colspan=4 style='padding:10px 4px 2px;font-weight:bold;color:{NAVY}'>{group}</td></tr>")
        mark, colour = STATUS[c["status"]]
        html.append(f"<tr><td style='padding:2px 8px;color:{colour};font-size:15px'>{mark}</td>"
                    f"<td style='padding:2px 8px'>{c['item']}</td><td style='padding:2px 8px'><b>{c['value']}</b></td>"
                    f"<td style='padding:2px 8px;color:#666'>{c['note']}</td></tr>")
    return "".join(html) + "</table>"


def explorer(r, results_folder):
    """The EXPLORE tab: any epoch of the night, both devices' Fpz − Cz on the PSG's time axis, with the stages."""
    import ipywidgets as wd
    from IPython.display import display

    table, streams = r["epochs"], r["streams"]
    n = len(table)
    sources = {c: name for c, name in (("expert", "Expert"), ("portiloop", "Portiloop model"),
                                       ("psg", "PSG model")) if c in table}
    reference = next(iter(sources))
    filters = {"0.3-35 Hz": butter(4, (0.3, 35), btype="bandpass", fs=FS, output="sos"),
               "0.5-20 Hz (used for the alignment)": BAND, "none (raw)": None}
    around = "2 min around it"
    spans = {"whole epoch (30 s)": (0, 30), "0-10 s": (0, 10), "10-20 s": (10, 20), "20-30 s": (20, 30),
             around: (-45, 75)}  # s from the start of the epoch
    device = {"portiloop": ("Portiloop", ACCENT), "psg": ("PSG", PSG_GREY)}

    if "expert" in table:  # compared epochs where a model and the expert differ
        disagree = np.zeros(n, bool)
        for col in ("portiloop", "psg"):
            if f"{col}_scored" in table:
                disagree |= table[f"{col}_scored"].to_numpy() & (table[col] != table["expert"]).to_numpy()
    elif {"portiloop", "psg"} <= set(table):  # no expert: the two devices differ
        disagree = ((table["portiloop"] != "") & (table["psg"] != "") & (table["portiloop"] != table["psg"])).to_numpy()
    else:
        disagree = np.zeros(n, bool)
    untrusted = ((table["portiloop"] != "") & ~table["portiloop_timing_trusted"]).to_numpy() \
        if "portiloop_timing_trusted" in table else np.zeros(n, bool)

    def segment(dev, e, a_s, b_s, sos):
        """(start in s from the epoch start, signal) of one device, or None where it did not record."""
        x, first = streams[dev]
        e0 = (e - first) * EP
        a, b = max(e0 + int(a_s * FS), 0), min(e0 + int(b_s * FS), len(x))
        if b - a < FS:
            return None
        lo, hi = max(a - 5 * FS, 0), min(b + 5 * FS, len(x))  # 5-s margins for the filter
        y = x[lo:hi] - np.median(x[lo:hi])
        y = sosfiltfilt(sos, y) if sos is not None else y
        return (a - e0) / FS, y[a - lo:b - lo]

    def correlation(e):
        parts = [segment(dev, e, 0, EPOCH_S, BAND) for dev in ("portiloop", "psg") if dev in streams]
        if len(parts) < 2 or None in parts or len(parts[0][1]) != len(parts[1][1]):
            return None
        return np.corrcoef(parts[0][1], parts[1][1])[0, 1]

    def info(e):
        red = "<span style='color:#C62828'>{}</span>"
        bits = [f"<b>Epoch {e}</b> of {n - 1}"] + ([f"clock {table['clock_time'].iat[e][11:19]}"] if r["clock"] else [])
        bits += [f"{name}: <b>{table[c].iat[e] or '—'}</b>" for c, name in sources.items()]
        if "portiloop_timing_trusted" in table and table["portiloop"].iat[e]:
            trusted = table["portiloop_timing_trusted"].iat[e]
            bits.append("timing trusted" if trusted else red.format("timing not trusted"))
        if "portiloop_contact_lost" in table and table["portiloop_contact_lost"].iat[e]:
            bits.append(red.format("Portiloop contact lost"))
        if "psg_no_signal" in table and table["psg_no_signal"].iat[e]:
            bits.append(red.format("PSG without signal"))
        if not table["lights_off_to_on"].iat[e]:
            bits.append("outside lights off to on")
        c = correlation(e)
        if c is not None:
            bits.append(f"correlation of the two devices (0.5-20 Hz): {c:.2f}")
        return " · ".join(bits)

    def draw(e):
        a_s, b_s = spans[length.value]
        parts = {dev: p for dev in ("psg", "portiloop")  # the Portiloop drawn last, on top
                 if dev in streams and (p := segment(dev, e, a_s, b_s, filters[band.value])) is not None}
        rows = 1 if overlay.value or len(parts) < 2 else len(parts)
        fig = plt.figure(figsize=(18 * CM, (2.2 + 3.6 * rows) * CM))
        grid = fig.add_gridspec(rows + 1, 1, height_ratios=[1] + [3] * rows, hspace=0.6)
        night = fig.add_subplot(grid[0])
        night.step(np.arange(n), [LEVEL.get(s, np.nan) for s in table[reference]], where="post", color=NAVY, lw=0.6)
        night.axvspan(e, e + 1, color=ORANGE, lw=1.5)
        night.set(xlim=(0, n), xticks=[], yticks=[0, 2, 4], yticklabels=["N3", "N1", "W"])
        night.set_title(f"{sources[reference]} over the night (orange: this epoch)", loc="left")
        axes = []
        for i in range(rows):
            axes.append(fig.add_subplot(grid[i + 1], sharex=axes[0] if axes else None))
        for k, (dev, (t0, y)) in enumerate(parts.items()):
            name, colour = device[dev]
            axes[0 if rows == 1 else k].plot(t0 + np.arange(len(y)) / FS, y, color=colour, lw=0.6, label=name)
        for ax in axes:
            if length.value == around:
                ax.axvspan(0, EPOCH_S, color=GRID, zorder=0)
            if scale.value:
                ax.set_ylim(-scale.value, scale.value)
            ax.set_ylabel("Fpz − Cz (µV)")
            ax.legend(loc="upper right", frameon=False, ncol=2)
        if not parts:
            axes[0].text(0.5, 0.5, "no signal recorded at this time", ha="center", transform=axes[0].transAxes)
        axes[-1].set_xlabel("s from the start of the epoch" + (" (grey: the epoch)" if length.value == around else ""))
        return fig

    start = max(first for _, first in streams.values())
    epoch = wd.IntSlider(value=start, min=0, max=n - 1, description="Epoch", continuous_update=False,
                         layout=wd.Layout(width="560px"))
    previous, following = wd.Button(description="◀ Previous"), wd.Button(description="Next ▶")
    goto = wd.Text(description="Go to time", placeholder="HH:MM", continuous_update=False, disabled=not r["clock"])
    to_disagree = wd.Button(description="Next disagreement ▶", disabled=not disagree.any(),
                            tooltip="next epoch where a model and the expert (or the two devices) differ",
                            layout=wd.Layout(width="200px"))
    to_untrusted = wd.Button(description="Next untrusted timing ▶", disabled=not untrusted.any(),
                             layout=wd.Layout(width="200px"))
    length = wd.ToggleButtons(options=list(spans), description="Show", style={"button_width": "auto"})
    band = wd.ToggleButtons(options=list(filters), value="0.3-35 Hz", description="Filter",
                            style={"button_width": "auto"})
    scale = wd.ToggleButtons(options=[("auto", 0), ("±50 µV", 50), ("±100 µV", 100), ("±200 µV", 200)], value=0,
                             description="Scale")
    overlay = wd.Checkbox(value=True, description="Both devices on one plot", disabled=len(streams) < 2)
    save_figure = wd.Button(description="Save this figure", icon="download")
    text, out, note = wd.HTML(), wd.Output(), wd.HTML()

    def update(_=None):
        text.value, note.value = info(epoch.value), ""
        with out:
            out.clear_output(wait=True)
            fig = draw(epoch.value)
            display(fig)
            plt.close(fig)

    def step(k):
        def go(_):
            epoch.value = int(np.clip(epoch.value + k, 0, n - 1))
        return go

    def next_of(mask):
        def go(_):
            after = np.flatnonzero(mask[epoch.value + 1:])
            epoch.value = int(epoch.value + 1 + after[0] if len(after) else np.flatnonzero(mask)[0])  # wraps around
        return go

    def on_goto(change):
        m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", change["new"].strip())
        if not m:
            note.value = "Go to time: HH:MM or HH:MM:SS."
            return
        s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3] or 0)
        e = int(round((s - r["grid_clock_h"] * 3600) % 86400) // EPOCH_S)
        if e >= n:
            note.value = f"{change['new']} is not in this recording."
            return
        epoch.value = e

    def on_save(_):
        folder = Path(results_folder) / r["name"] / "explore"
        folder.mkdir(parents=True, exist_ok=True)
        a_s, b_s = spans[length.value]
        path = folder / f"{r['name']}_epoch{epoch.value:04d}_{a_s}to{b_s}s.png"
        fig = draw(epoch.value)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        note.value = f"Saved <code>{path.resolve()}</code>"

    for w in (epoch, length, band, scale, overlay):
        w.observe(update, names="value")
    previous.on_click(step(-1))
    following.on_click(step(1))
    to_disagree.on_click(next_of(disagree))
    to_untrusted.on_click(next_of(untrusted))
    goto.observe(on_goto, names="value")
    save_figure.on_click(on_save)
    update()
    aligned = len(streams) == 2
    return wd.VBox([
        wd.HTML("Move through the night epoch by epoch (30 s). "
                + ("Both devices are on the PSG's time axis, the Portiloop shifted by the alignment: if it is right, "
                   "the waves fall on top of each other. " if aligned else "")
                + "Nothing here changes the results."),
        wd.HBox([epoch, previous, following]), wd.HBox([goto, to_disagree, to_untrusted]),
        length, band, scale, wd.HBox([overlay, save_figure]), text, out, note])


def app(data_folder="data", results_folder="results"):
    """The panel. data_folder: the folder looked in first; any other can be browsed to."""
    import ipywidgets as wd
    from IPython.display import HTML, display

    plt.rcParams.update(STYLE)
    Path(data_folder).mkdir(exist_ok=True)
    none = ("— none —", "")  # not None: ipywidgets shows an option whose value is None as a blank box
    already = ("— none (Fpz channel is already Fpz − Cz) —", "")
    wide = wd.Layout(width="640px")
    label_style = {"description_width": "170px"}
    up = "⬆ up one level"
    folder = wd.Text(value=str(Path(data_folder).resolve()), description="Folder", continuous_update=False,
                     layout=wide, style=label_style)
    subfolders = wd.Select(description="Open a subfolder", rows=7, layout=wide, style=label_style)
    use = wd.Button(description="Use this folder", icon="check", button_style="primary",
                    layout=wd.Layout(width="200px"))
    listing = [False]  # True while the subfolder list is being refilled: its changes are not clicks

    def list_subfolders(_=None):
        try:
            names = sorted(p.name for p in Path(folder.value).expanduser().iterdir()
                           if p.is_dir() and not p.name.startswith("."))
        except OSError:  # not a folder, or not readable
            names = []
        listing[0] = True
        subfolders.options = [up] + names
        subfolders.value = None
        listing[0] = False

    def on_subfolder(change):
        if listing[0] or change["new"] is None:
            return
        here = Path(folder.value).expanduser()
        folder.value = str(here.parent if change["new"] == up else here / change["new"])  # refills the list

    def found():
        data = Path(folder.value).expanduser()
        files = sorted(p for p in data.rglob("*") if p.is_file())
        csv = [p for p in files if p.suffix.lower() == ".csv"]
        edf = [p for p in files if p.suffix.lower() == ".edf"]
        txt = [p for p in files if p.suffix.lower() == ".txt"]
        rel = lambda p: str(p.relative_to(data))  # noqa: E731
        return ([none] + [(rel(p), p) for p in csv], [none] + [(rel(p), p) for p in edf],
                [none] + [(rel(p), p) for p in txt])

    port_pick = wd.Dropdown(options=[none], description="Portiloop recording", layout=wide, style=label_style)
    psg = wd.Dropdown(options=[none], description="PSG (EDF)", layout=wide, style=label_style)
    scoring = wd.Dropdown(options=[none], description="Expert scoring", layout=wide, style=label_style)
    refresh = wd.Button(description="Look again", icon="refresh", layout=wd.Layout(width="200px"))
    time_zone = wd.Dropdown(options=TIME_ZONES, value=TIME_ZONES[0], description="Time zone", style=label_style,
                            layout=wd.Layout(width="400px"))
    lights_off = wd.Text(placeholder="e.g. 22:30 (optional)", description="Lights off", style=label_style)
    lights_on = wd.Text(placeholder="e.g. 06:45 (optional)", description="Lights on", style=label_style)
    model = wd.ToggleButtons(options=["TinySleepNet", "NanoSleepNet"], description="Model", style=label_style)
    montage = wd.Dropdown(options=["auto"] + list(MONTAGES), description="Portiloop layout", style=label_style)
    psg_fpz = wd.Dropdown(options=[none], description="PSG Fpz channel", style=label_style)
    psg_cz = wd.Dropdown(options=[already], description="PSG Cz channel", style=label_style)
    run = wd.Button(description="RUN ▶", button_style="success", layout=wd.Layout(width="160px", height="44px"))
    status = wd.HTML()
    check_out, result_out = wd.Output(), wd.Output()
    not_yet = wd.HTML("Click RUN first: then every epoch of the night can be looked at here.")
    explore_box = wd.VBox([not_yet])

    def fill(_=None):
        status.value = f"<b>Working:</b> looking in <code>{folder.value}</code>..."
        csv, edf, txt = found()
        port_pick.options, psg.options, scoring.options = csv, edf, txt
        status.value = (f"Found in <code>{folder.value}</code>: {len(csv) - 1} Portiloop CSV, {len(edf) - 1} EDF, "
                        f"{len(txt) - 1} scoring files." if len(csv) + len(edf) > 2 else
                        f"<span style='color:#C62828'>No recordings in <code>{folder.value}</code>: open the folder "
                        f"with your recordings, then click 'Use this folder'.</span>")

    def on_psg(change):
        path = change["new"]
        labels = edf_header(path)["labels"] if path else []
        fpz, cz = find_psg_channels(labels)
        psg_fpz.options = [none] + [(c, c) for c in labels]
        psg_cz.options = [already] + [(c, c) for c in labels]
        psg_fpz.value, psg_cz.value = fpz or "", cz or ""
        if path:  # the scoring next to the EDF
            same = [v for _, v in scoring.options if v and v.parent == path.parent]
            scoring.value = same[0] if len(same) == 1 else scoring.value
        else:
            scoring.value = ""

    def on_portiloop(change):  # suggest this participant's PSG, if it starts within 6 h of the Portiloop recording
        path = change["new"]  # on every change, so that the PSG of the night run before is not kept
        if not path:
            return
        name = recording_name(path)
        start, _ = portiloop_start(name, tz.gettz(time_zone.value))
        psg.value = "" if start is None else min(
            ((gap, p) for _, p in psg.options if p and same_participant(name, p)
             and (gap := abs((edf_header(p)["start"] - start).total_seconds())) < 6 * 3600),
            default=(0, ""), key=lambda c: c[0])[1]
        status.value = "" if psg.value else (f"No PSG found for <code>{name}</code> (same participant in the name, "
                                             "same night). If there is one, choose it under PSG (EDF).")

    def on_run(_):
        run.disabled = True
        check_out.clear_output()
        result_out.clear_output()
        explore_box.children = [not_yet]
        lights = (lights_off.value.strip(), lights_on.value.strip())
        if any(lights) and not all(re.fullmatch(r"\d{1,2}:\d{2}", v) for v in lights):
            status.value = "<span style='color:#C62828'>Lights off and on: both as HH:MM, or both empty.</span>"
            run.disabled = False
            return
        sel = {"portiloop": port_pick.value, "psg": psg.value, "scoring": scoring.value if psg.value else None,
               "psg_channels": (psg_fpz.value or None, psg_cz.value or None), "montage": montage.value,
               "time_zone": time_zone.value, "lights": lights if all(lights) else None, "model": model.value}

        def log(text):
            status.value = f"<b>Working:</b> {text}"
        try:
            r = analyse(sel, log)
            log("Drawing the figures...")
            show(r)
            folder = save(r, results_folder)
            if "portiloop_alone" in r:
                save(r["portiloop_alone"], results_folder)
            failed = [c["item"] for c in r["checks"] if c["status"] == "fail"]
            status.value = (f"<span style='color:#B26A00'><b>Finished, but some checks failed</b> "
                            f"({', '.join(failed)}): see 2 · CHECK.</span> " if failed else
                            "<span style='color:#2E7D32'><b>Done.</b></span> ") + \
                f"Saved in <code>{folder.resolve()}</code>" + \
                (f" and <code>{(Path(results_folder) / r['portiloop_alone']['name']).resolve()}</code>"
                 if "portiloop_alone" in r else "")
            tabs.selected_index = 2
        except Problem as problem:
            status.value = f"<span style='color:#C62828'><b>Stopped:</b> {problem}</span>"
            tabs.selected_index = 1 if check_out.outputs else 0
        except Exception as error:  # an unexpected failure: show it all, for whoever maintains the notebook
            status.value = f"<span style='color:#C62828'><b>Failed:</b> {type(error).__name__}: {error}</span>"
            with result_out:
                print(traceback.format_exc())
        finally:
            run.disabled = False

    def show(r):
        r["figures"] = {}
        with check_out:
            display(HTML(checks_html(r["checks"])))
        with result_out:
            for key, make in (("a_staging", figure_staging), ("b_spectra", figure_spectra), ("c_raw", figure_raw)):
                fig = make(r)
                if fig is not None:
                    r["figures"][key] = fig
                    display(fig)
                    plt.close(fig)
            if r["agreement"]:
                display(HTML(f"<h4 style='color:{NAVY}'>Agreement with the expert</h4>"))
                display(pd.DataFrame(r["agreement"]).round(2))
            display(HTML(f"<h4 style='color:{NAVY}'>Sleep measures (lights off to lights on)</h4>"))
            display(r["measures"].round(1))
            if "portiloop_alone" in r:
                alone = r["portiloop_alone"]
                alone["figures"] = {}
                display(HTML(f"<h4 style='color:{NAVY}'>Portiloop recording on its own (not aligned with the PSG)"
                             "</h4>"))
                fig = figure_staging(alone)
                alone["figures"]["a_staging"] = fig
                display(fig)
                plt.close(fig)
                display(alone["measures"].round(1))
        explore_box.children = [explorer(r, results_folder)]

    refresh.on_click(fill)
    use.on_click(fill)
    folder.observe(list_subfolders, names="value")
    subfolders.observe(on_subfolder, names="value")
    list_subfolders()
    psg.observe(on_psg, names="value")
    port_pick.observe(on_portiloop, names="value")
    run.on_click(on_run)
    fill()

    options = wd.Accordion(children=[wd.VBox([montage, psg_fpz, psg_cz])], selected_index=None)
    options.set_title(0, "Options (only if not found automatically)")
    data_tab = wd.VBox([
        wd.HTML("<b>1.</b> Open the folder with your recordings (click a subfolder to go into it, or paste a path), "
                "then click 'Use this folder'. Its subfolders are searched too."),
        folder, subfolders, use,
        wd.HTML("Choose a Portiloop recording, a PSG, or both from the same night."),
        port_pick, psg, scoring, refresh,
        wd.HTML("<b>2.</b> Check the time zone. Lights off and on are optional."),
        time_zone, wd.HBox([lights_off, lights_on]), model, options,
        wd.HTML("<b>3.</b> Click RUN. Checks go to CHECK, figures and tables to RESULTS; look at any epoch in "
                "EXPLORE."),
        run])
    tabs = wd.Tab(children=[data_tab, check_out, result_out, explore_box])
    for i, title in enumerate(["1 · DATA", "2 · CHECK", "3 · RESULTS", "4 · EXPLORE"]):
        tabs.set_title(i, title)
    display(wd.VBox([wd.HTML(f"<h2 style='color:{NAVY};margin:0'>Portiloop sleep lab</h2>"
                             "<div style='color:#555'>Automatic sleep staging, as on the Portiloop</div>"),
                     tabs, status]))
