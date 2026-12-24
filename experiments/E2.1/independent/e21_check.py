"""R3 independent check of E2.1 (experiments/E2.1/E2_1_protocol.md).

Written from the protocol text alone: the E2.1 code and the E3.1 code are not
read, imported or diffed. From the E1.1 record and pcm_drift.model this script
recomputes every column of model_vs_data.csv of an E2.1 run, checks the row set,
checks that the per-array record reproduces the E1.1 summary rows (R2), and,
when the run log is found, recomputes the counts of its summary lines.

    python3 -B experiments/E2.1/independent/e21_check.py --run results/E2.1/<runstamp>
        [--source results/E1.1/<runstamp>] [--log logs/E2.1/E2.1_<runstamp>.log]

Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift import model  # noqa: E402  (the model under test)
from pcm_drift.provenance import same_version  # noqa: E402
from E2_1_config import E21Config  # noqa: E402  (plan values only)

# ---------------------------------------------------------------------------
# what the protocol fixes
# ---------------------------------------------------------------------------
ENCODINGS = ("a", "b")
SIGMA_NU = (0.005, 0.01, 0.02, 0.04)
M_GRID = (8, 16, 32)
READOUTS = (0, 1)  # 0 direct, 1 ratio
T_REL = tuple(10.0 ** k for k in range(9))
N_ROWS = 432
N_BOOT = 2000
SEED_BASE = 20260821
BRANCH = 12
CI_LEVEL = 0.95

REL_TOL = 1e-12

COLUMNS = (
    "encoding", "sigma_nu", "m", "ratio_norm", "t_rel", "theta", "n_arrays",
    "n_per_array", "mu_data", "mu_lo", "mu_hi", "mu_model", "mu_in", "sigma_data",
    "sigma_lo", "sigma_hi", "sigma_model", "sigma_rel_err", "sigma_rel_err_lo",
    "sigma_rel_err_hi", "sigma_in", "sigma_model_cond", "sigma_cond_rel_err",
    "sigma_cond_in", "fpr_data", "fpr_lo", "fpr_hi", "fpr_model", "fpr_abs_err",
    "fpr_in", "fpr_model_cond", "fpr_cond_in", "flag",
)
KEY_COLUMNS = ("encoding", "sigma_nu", "m", "ratio_norm", "t_rel")
INT_COLUMNS = ("n_arrays", "n_per_array", "mu_in", "sigma_in", "sigma_cond_in",
               "fpr_in", "fpr_cond_in")
FLOAT_COLUMNS = tuple(c for c in COLUMNS
                      if c not in KEY_COLUMNS + INT_COLUMNS + ("flag",))
RATIO_ONLY = ("sigma_model_cond", "sigma_cond_rel_err", "sigma_cond_in",
              "fpr_model_cond", "fpr_cond_in")
# sigma_model / sigma_data - 1 inherits the last-bit rounding of the pooled spread
# (summation order over arrays), and the subtraction of 1 magnifies it by
# 1 / |error| where the model is close (|error| down to 1e-5). For these two
# columns I compare the ratio itself, |a - b| / |1 + a|, at the same 1e-12; every
# other float is compared to plain relative 1e-12. The _lo/_hi errors use E1.1's
# copied bounds and the library value, so they stay on the plain rule.
RATIO_COLUMNS = ("sigma_rel_err", "sigma_cond_rel_err")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.lines = []
        self.ok = True

    def add(self, name: str, dev: str, ok: bool, where: str = ""):
        self.ok &= bool(ok)
        tail = "ok" if ok else "MISMATCH" + (f" ({where})" if where else "")
        line = f"{name:<66s} max dev {dev:>9s}  {tail}"
        self.lines.append(line)
        print(line, flush=True)


def rel_dev(a: float, b: float) -> float:
    if a == b:
        return 0.0
    if math.isnan(a) or math.isnan(b):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b))


def fmt(x: float) -> str:
    return "inf" if math.isinf(x) else f"{x:.2e}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key_str(k) -> str:
    enc, sn, m, ro, t = k
    return f"{enc}/{sn:g}/{m}/{'ratio' if ro else 'direct'}/t={t:g}"


def resolve(p: str) -> Path:
    q = Path(p)
    if q.exists() or q.is_absolute():
        return q
    return REPO / q


# ---------------------------------------------------------------------------
# BCa over arrays at the fixed theta (E2.1 Intervals, E3.1 Intervals)
# ---------------------------------------------------------------------------
def bootstrap_weights(enc_i: int, si: int, mi: int, ratio: int, n: int) -> np.ndarray:
    """(N_BOOT, n) resampling counts: n integers drawn per replicate."""
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED_BASE, BRANCH, enc_i, si, mi, ratio]))
    w = np.empty((N_BOOT, n), dtype=np.int64)
    for b in range(N_BOOT):
        w[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return w


def jackknife_acceleration(exceed: np.ndarray) -> float:
    """Leave-one-array-out acceleration for the pooled rate.

    With J_i = (E - e_i) / ((n - 1) k), U_i = (n - 1)(mean J - J_i) = (e_i - mean e) / k,
    and a = sum U^3 / n^3 / (6 (sum U^2 / n^2)^(3/2)) does not depend on the
    scale of U. I evaluate it on d_i = n e_i - E in exact integers, so the value
    carries no cancellation error.
    """
    e = [int(v) for v in exceed]
    n = len(e)
    tot = sum(e)
    d = [n * v - tot for v in e]
    s2 = sum(x * x for x in d)
    s3 = sum(x * x * x for x in d)
    if s2 == 0:
        # every array has the same count: no skewness to correct (my reading)
        return 0.0
    return float(s3) / (6.0 * float(s2) ** 1.5)


def bca_interval(rep_counts: np.ndarray, est_count: int, accel: float,
                 denom: int) -> tuple:
    """BCa bounds of the pooled rate from integer replicate counts."""
    B = rep_counts.size
    below = int(np.count_nonzero(rep_counts < est_count))
    ties = int(np.count_nonzero(rep_counts == est_count))
    share = (below + 0.5 * ties) / B
    share = min(max(share, 1.0 / (2 * B)), 1.0 - 1.0 / (2 * B))
    z0 = float(ndtri(share))
    reps = rep_counts / denom
    out = []
    for z in (float(ndtri((1 - CI_LEVEL) / 2)), float(ndtri(1 - (1 - CI_LEVEL) / 2))):
        alpha = float(ndtr(z0 + (z0 + z) / (1.0 - accel * (z0 + z))))
        out.append(float(np.quantile(reps, alpha)))
    return out[0], out[1]


# ---------------------------------------------------------------------------
# E2's tolerance flags
# ---------------------------------------------------------------------------
def mu_tol_ratio(enc: str, row, plan) -> float:
    """|mu_model / mu_data - 1| / tol_mu_rel where the MU flag applies, else 0.

    MU is defined for encoding a only and where |mu_data| > mu_floor.
    """
    mu_d = row["mu_data"]
    if enc != "a" or not abs(mu_d) > plan.mu_floor:
        return 0.0
    return abs(row["mu_model"] / mu_d - 1.0) / plan.tol_mu_rel


def e2_flags(enc: str, row, plan) -> str:
    """E2's tolerance flags as the protocol writes them: SIGMA, FPR, MU joined by '+'.

    I join them in the order the protocol lists them; every comparison is strict.
    """
    flags = []
    if abs(row["sigma_model"] / row["sigma_data"] - 1.0) > plan.tol_sigma_rel:
        flags.append("SIGMA")
    if abs(row["fpr_model"] - row["fpr_data"]) > plan.tol_fpr_abs:
        flags.append("FPR")
    if mu_tol_ratio(enc, row, plan) > 1.0:
        flags.append("MU")
    return "+".join(flags)


# ---------------------------------------------------------------------------
# recomputation
# ---------------------------------------------------------------------------
def load_source(src: Path):
    cfg = json.loads((src / "config.json").read_text())
    summary = {}
    with open(src / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["phase"] != "A" or r["encoding"] not in ENCODINGS:
                continue
            k = (r["encoding"], float(r["sigma_nu"]), int(r["m"]),
                 int(r["ratio_norm"]), float(r["t_rel"]))
            summary[k] = r
    thresholds = {}
    with open(src / "thresholds.csv", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["encoding"], float(r["sigma_nu"]), int(r["m"]), int(r["ratio_norm"]))
            thresholds[k] = float(r["theta"])
    npz = {e: np.load(src / f"per_array_{e}.npz") for e in ENCODINGS}
    return cfg, summary, thresholds, npz


def recompute(cfg, summary, thresholds, npz, rep: Report):
    """Expected rows keyed by (enc, sigma_nu, m, ratio_norm, t_rel), and the R2 deviations."""
    c = cfg["config"]
    p = model.ModelParams.from_run_config(cfg)
    plan = E21Config()
    sig_grid = list(c["sigma_nu_grid"])
    m_grid = list(c["m_grid"])
    t_grid = list(c["t_rel_grid"])
    grids_ok = (tuple(sig_grid) == SIGMA_NU and tuple(m_grid) == M_GRID
                and tuple(t_grid) == T_REL)
    for e in ENCODINGS:
        z = npz[e]
        grids_ok &= (tuple(z["sigma_nu_grid"].tolist()) == SIGMA_NU
                     and tuple(z["m_grid"].tolist()) == M_GRID
                     and tuple(z["t_rel_grid"].tolist()) == T_REL)
    rep.add("grids of the E1.1 record equal the protocol's", "-", grids_ok)

    moments = {}

    def r_mom(enc, m, L, sn, ratio):
        k = (enc, m, L, sn, ratio)
        if k not in moments:
            moments[k] = model.r_moments(enc, m, L, sn, p, bool(ratio))
        return moments[k]

    expected = {}
    r2 = {"n": 0, "n_exceed": 0, "rate": 0.0, "mean": 0.0, "sigma": 0.0, "missing": 0}
    r2_where = {}
    for ei, enc in enumerate(ENCODINGS):
        z = npz[enc]
        for si, sn in enumerate(sig_grid):
            for mi, m in enumerate(m_grid):
                s_ratio = np.asarray(z[f"s_ratio_s{si}_m{m}"], dtype=float)
                for ratio in READOUTS:
                    tag = f"norm{ratio}_s{si}_m{m}"
                    s1 = np.asarray(z[f"s1_{tag}"], dtype=float)
                    s2 = np.asarray(z[f"s2_{tag}"], dtype=float)
                    ex = np.asarray(z[f"exceed_{tag}"])
                    n_per = int(z[f"n_per_array_{tag}"])
                    n_arr = ex.shape[1]
                    N = n_arr * n_per
                    theta = thresholds[(enc, sn, m, ratio)]
                    W = bootstrap_weights(ei, si, mi, ratio, n_arr)
                    rep_counts = W @ ex.T.astype(np.int64)  # (N_BOOT, 9), exact integers
                    for ti, t in enumerate(t_grid):
                        key = (enc, sn, m, ratio, t)
                        srow = summary.get(key)
                        # data: pooled moments and rate over arrays x inferences x groups
                        S1 = math.fsum(s1[ti].tolist())
                        S2 = math.fsum(s2[ti].tolist())
                        E_tot = int(ex[ti].astype(np.int64).sum())
                        mu_d = S1 / N
                        sig_d = math.sqrt(S2 / N - mu_d * mu_d)
                        fpr_d = E_tot / N
                        # R2: the per-array record against the E1.1 row
                        if srow is None:
                            r2["missing"] += 1
                        else:
                            for name, dev in (
                                ("n", abs(int(srow["n"]) - N)),
                                ("n_exceed", abs(int(srow["n_exceed"]) - E_tot)),
                                ("rate", rel_dev(float(srow["rate"]), fpr_d)),
                                ("mean", rel_dev(float(srow["mean_r"]), mu_d)),
                                ("sigma", rel_dev(float(srow["sigma_r"]), sig_d)),
                            ):
                                if dev > r2[name]:
                                    r2[name] = dev
                                    r2_where[name] = key
                        # intervals: E1.1's for mean and spread, own BCa for the rate
                        mu_lo = float(srow["mean_boot_lo"]) if srow else math.nan
                        mu_hi = float(srow["mean_boot_hi"]) if srow else math.nan
                        sig_lo = float(srow["sigma_boot_lo"]) if srow else math.nan
                        sig_hi = float(srow["sigma_boot_hi"]) if srow else math.nan
                        accel = jackknife_acceleration(ex[ti])
                        fpr_lo, fpr_hi = bca_interval(rep_counts[:, ti], E_tot, accel, N)
                        # model
                        L = math.log(t)
                        mu_m, sig_m = r_mom(enc, m, L, sn, ratio)
                        fpr_m = model.predict_fpr(mu_m, sig_m, theta)
                        # verdicts: inside means within the interval, bounds included
                        row = {
                            "theta": theta, "n_arrays": n_arr, "n_per_array": n_per,
                            "mu_data": mu_d, "mu_lo": mu_lo, "mu_hi": mu_hi,
                            "mu_model": mu_m, "mu_in": int(mu_lo <= mu_m <= mu_hi),
                            "sigma_data": sig_d, "sigma_lo": sig_lo, "sigma_hi": sig_hi,
                            "sigma_model": sig_m,
                            "sigma_rel_err": sig_m / sig_d - 1.0,
                            "sigma_rel_err_lo": sig_m / sig_hi - 1.0,
                            "sigma_rel_err_hi": sig_m / sig_lo - 1.0,
                            "sigma_in": int(sig_lo <= sig_m <= sig_hi),
                            "fpr_data": fpr_d, "fpr_lo": fpr_lo, "fpr_hi": fpr_hi,
                            "fpr_model": fpr_m, "fpr_abs_err": fpr_m - fpr_d,
                            "fpr_in": int(fpr_lo <= fpr_m <= fpr_hi),
                        }
                        if ratio:
                            # spread conditional on the 500 realised reference scales
                            mu0, sig0 = r_mom(enc, m, L, sn, 0)
                            s = s_ratio[ti]
                            ms = math.fsum(s.tolist()) / s.size
                            ms2 = math.fsum((s * s).tolist()) / s.size
                            sig_c = math.sqrt(ms2 * (sig0 * sig0 + mu0 * mu0) - (ms * mu0) ** 2)
                            fpr_c = model.predict_fpr(ms * mu0, sig_c, theta)
                            row.update({
                                "sigma_model_cond": sig_c,
                                "sigma_cond_rel_err": sig_c / sig_d - 1.0,
                                "sigma_cond_in": int(sig_lo <= sig_c <= sig_hi),
                                "fpr_model_cond": fpr_c,
                                "fpr_cond_in": int(fpr_lo <= fpr_c <= fpr_hi),
                            })
                        else:
                            row.update({k: None for k in RATIO_ONLY})
                        row["flag"] = e2_flags(enc, row, plan)
                        expected[key] = row
    rep.add(f"R2 E1.1 rows present ({N_ROWS} phase-A rows of a and b)",
            str(r2["missing"]), r2["missing"] == 0 and len(summary) == N_ROWS)
    rep.add("R2 n and exceedances from the per-array record (exact)",
            str(max(r2["n"], r2["n_exceed"])), r2["n"] == 0 and r2["n_exceed"] == 0)
    for name in ("rate", "mean", "sigma"):
        rep.add(f"R2 {name} from the per-array record (rel {REL_TOL:g})", fmt(r2[name]),
                r2[name] <= REL_TOL,
                key_str(r2_where[name]) if name in r2_where else "")
    return expected


# ---------------------------------------------------------------------------
# comparison with the run
# ---------------------------------------------------------------------------
def compare_rows(run_rows, header, expected, rep: Report):
    rep.add("model_vs_data.csv columns", "-", tuple(header) == COLUMNS,
            "" if tuple(header) == COLUMNS else
            f"missing {sorted(set(COLUMNS) - set(header))}, "
            f"unexpected {sorted(set(header) - set(COLUMNS))}")
    got = {}
    dups = 0
    bad_keys = 0
    for r in run_rows:
        try:
            k = (r["encoding"], float(r["sigma_nu"]), int(r["m"]),
                 int(r["ratio_norm"]), float(r["t_rel"]))
        except (KeyError, ValueError, TypeError):
            bad_keys += 1
            continue
        if k in got:
            dups += 1
        got[k] = r
    want = set(expected)
    missing = sorted(want - set(got))
    extra = sorted(set(got) - want)
    nbad = len(missing) + len(extra) + dups + bad_keys
    where = ""
    if missing:
        where = f"missing {key_str(missing[0])}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else "")
    elif extra:
        where = f"unexpected {key_str(extra[0])}"
    elif dups or bad_keys:
        where = f"{dups} duplicate, {bad_keys} unparsable"
    rep.add(f"row set ({len(run_rows)} rows; {N_ROWS} expected)", str(nbad),
            nbad == 0 and len(run_rows) == N_ROWS == len(want), where)

    common = [k for k in sorted(want) if k in got]
    for col in FLOAT_COLUMNS + INT_COLUMNS + ("flag",):
        worst, worst_key, nmis = 0.0, None, 0
        for k in common:
            e = expected[k][col]
            s = got[k].get(col)
            if s is None:
                dev = math.inf
            elif col == "flag":
                dev = 0.0 if s == e else 1.0
            elif e is None:
                dev = 0.0 if s == "" else math.inf
            elif s == "":
                dev = math.inf
            elif col in INT_COLUMNS:
                try:
                    dev = float(abs(int(s) - e))
                except ValueError:
                    dev = math.inf
            else:
                try:
                    a = float(s)
                    if col in RATIO_COLUMNS:
                        dev = (0.0 if a == e else
                               abs(a - e) / max(abs(1.0 + a), abs(1.0 + e)))
                        if math.isnan(dev):
                            dev = math.inf
                    else:
                        dev = rel_dev(a, e)
                except ValueError:
                    dev = math.inf
            tol = REL_TOL if col in FLOAT_COLUMNS else 0.0
            if dev > tol:
                nmis += 1
            if dev > worst or (worst_key is None and dev > 0):
                worst, worst_key = dev, k
        kind = (f"rel {REL_TOL:g} of 1 + err" if col in RATIO_COLUMNS else
                f"rel {REL_TOL:g}" if col in FLOAT_COLUMNS else
                "exact" if col != "flag" else "exact string")
        dev_s = fmt(worst) if col in FLOAT_COLUMNS else (
            "inf" if math.isinf(worst) else str(int(worst)))
        rep.add(f"column {col} ({len(common)} rows, {kind})", dev_s, nmis == 0,
                f"{nmis} rows, worst {key_str(worst_key)}" if nmis else "")


# ---------------------------------------------------------------------------
# log summary lines
# ---------------------------------------------------------------------------
def check_log(log_path: Path, expected, n_csv_rows: int, rep: Report):
    text = log_path.read_text()

    def within(printed: str, value: float) -> bool:
        dec = len(printed.split(".")[1]) if "." in printed else 0
        return abs(float(printed) - value) <= 0.5 * 10.0 ** (-dec) + 1e-12

    m = re.search(r"written: model_vs_data\.csv \((\d+) rows\)", text)
    rep.add("log: rows written equal the rows in model_vs_data.csv",
            "-" if not m else str(abs(int(m.group(1)) - n_csv_rows)),
            bool(m) and int(m.group(1)) == n_csv_rows == N_ROWS,
            "" if m else "line not found")

    for enc in ENCODINGS:
        for ratio in READOUTS:
            rd = "ratio" if ratio else "direct"
            rows = [v for k, v in expected.items() if k[0] == enc and k[3] == ratio]
            late = [v for k, v in expected.items() if k[0] == enc and k[3] == ratio and k[4] > 1.0]
            name = f"log: encoding {enc}, {rd} readout"
            line = re.search(rf"encoding {enc}, {rd} readout: (.*)$", text, re.M)
            if not line:
                rep.add(name, "-", False, "summary line not found")
                continue
            body = line.group(1)
            counts = []    # (label, printed, recomputed): exact integers
            rounded = []   # (label, printed text, recomputed): to the printed digits
            missing = []
            ms = re.search(r"sigma_model inside the interval in (\d+) of (\d+) rows "
                           r"\(\|rel err\| median ([0-9.eE+-]+), max ([0-9.eE+-]+)\)", body)
            if ms:
                abs_rel = [abs(v["sigma_rel_err"]) for v in rows]
                counts += [("sigma inside", int(ms.group(1)), sum(v["sigma_in"] for v in rows)),
                           ("sigma rows", int(ms.group(2)), len(rows))]
                rounded += [("median", ms.group(3), float(np.median(abs_rel))),
                            ("max", ms.group(4), max(abs_rel))]
            else:
                missing.append("sigma phrase not found")
            mf = re.search(r"FPR model inside the fixed-theta interval in (\d+) of (\d+) rows "
                           r"with t > t0", body)
            if mf:
                counts += [("fpr inside", int(mf.group(1)), sum(v["fpr_in"] for v in late)),
                           ("fpr rows", int(mf.group(2)), len(late))]
            else:
                missing.append("FPR phrase not found")
            if ratio:
                mc = re.search(r"conditional on the realised reference scales: sigma inside in "
                               r"(\d+) of (\d+) \(\|rel err\| median ([0-9.eE+-]+), max "
                               r"([0-9.eE+-]+)\), FPR inside in (\d+) of (\d+)", body)
                if mc:
                    abs_c = [abs(v["sigma_cond_rel_err"]) for v in rows]
                    counts += [("cond sigma inside", int(mc.group(1)),
                                sum(v["sigma_cond_in"] for v in rows)),
                               ("cond sigma rows", int(mc.group(2)), len(rows)),
                               ("cond fpr inside", int(mc.group(5)),
                                sum(v["fpr_cond_in"] for v in late)),
                               ("cond fpr rows", int(mc.group(6)), len(late))]
                    rounded += [("cond median", mc.group(3), float(np.median(abs_c))),
                                ("cond max", mc.group(4), max(abs_c))]
                else:
                    missing.append("conditional phrase not found")
            # the log states the mean count for encoding a only; I check it wherever it appears
            mm = re.search(r"mean inside in (\d+) of (\d+)", body)
            if mm:
                counts += [("mean inside", int(mm.group(1)), sum(v["mu_in"] for v in rows)),
                           ("mean rows", int(mm.group(2)), len(rows))]
            bad = [f"{lab} {pr} vs {val}" for lab, pr, val in counts if pr != val]
            dev = max((abs(pr - val) for _, pr, val in counts), default=0)
            rep.add(f"{name}: {len(counts)} counts (exact)", str(dev),
                    not bad and not missing, "; ".join(missing + bad))
            bad = [f"{lab} {pr} vs {val:.6f}" for lab, pr, val in rounded if not within(pr, val)]
            dev = max((abs(float(pr) - val) for _, pr, val in rounded), default=0.0)
            rep.add(f"{name}: {len(rounded)} |rel err| to the printed digits", f"{dev:.2e}",
                    not bad and not missing, "; ".join(missing + bad))

    mfl = re.search(r"E2 tolerance flags: (\d+) of (\d+) rows", text)
    nflag = sum(1 for v in expected.values() if v["flag"])
    rep.add("log: E2 tolerance flag count",
            "-" if not mfl else str(abs(int(mfl.group(1)) - nflag)),
            bool(mfl) and int(mfl.group(1)) == nflag and int(mfl.group(2)) == len(expected),
            "" if mfl else "line not found")


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R3 independent check of E2.1")
    ap.add_argument("--run", required=True, help="E2.1 run directory, e.g. results/E2.1/<runstamp>")
    ap.add_argument("--source", default=None,
                    help="E1.1 run directory (default: results/E1.1/<source_runstamp of the run>)")
    ap.add_argument("--log", default=None, help="run log (default: logs/E2.1/E2.1_<runstamp>.log)")
    args = ap.parse_args(argv)

    run = Path(args.run)
    run_cfg = json.loads((run / "config.json").read_text())
    stamp = run_cfg.get("runstamp", run.name)
    src = Path(args.source) if args.source else resolve(
        str(Path("results") / "E1.1" / run_cfg["source_runstamp"]))
    print(f"E2.1 run {run}  (runstamp {stamp})")
    print(f"E1.1 source {src}")
    rep = Report()

    # the plan and the physics the run recorded
    plan = dataclasses.asdict(E21Config())
    plan_run = run_cfg.get("config", {})
    same_plan = {k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.items()} == plan_run
    proto = (plan["n_boot"] == N_BOOT and plan["seed_base"] == SEED_BASE
             and plan["branch_bootstrap"] == BRANCH and plan["ci_level"] == CI_LEVEL
             and tuple(plan["encodings"]) == ENCODINGS)
    rep.add("plan in the run's config.json equals E2_1_config and the protocol", "-",
            same_plan and proto)

    cfg, summary, thresholds, npz = load_source(src)
    if "source_runstamp" in run_cfg:
        rep.add("source runstamp matches the E1.1 record", "-",
                cfg.get("runstamp") == run_cfg["source_runstamp"])
    p = model.ModelParams.from_run_config(cfg)
    mp = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(p).items()}
    rep.add("model parameters in the run's config.json equal E1.1's", "-",
            mp == run_cfg.get("model_params"))

    # the inputs I read and the model I call are those the run recorded
    hashes = run_cfg.get("input_sha256", {})
    nh, bad = 0, []
    for rel, h in hashes.items():
        if h is None:
            continue
        if f"E1.1/{cfg.get('runstamp')}/" in rel:
            path = src / Path(rel).name
        elif rel.startswith("src/pcm_drift/") and Path(rel).name in ("model.py", "drift_model.py"):
            path = None
        else:
            continue
        nh += 1
        if not (same_version(REPO, rel, h) if path is None else path.exists() and sha256(path) == h):
            bad.append(rel)
    rep.add(f"E1.1 inputs and model modules match the run's hashes ({nh} files)",
            str(len(bad)), nh > 0 and not bad, ", ".join(bad))

    expected = recompute(cfg, summary, thresholds, npz, rep)

    with open(run / "model_vs_data.csv", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        run_rows = list(reader)
    compare_rows(run_rows, header, expected, rep)

    # E2's tolerances: how close the nearest row comes (reported, not a check)
    pl = E21Config()
    worst_s = max(abs(v["sigma_rel_err"]) / pl.tol_sigma_rel for v in expected.values())
    worst_f = max(abs(v["fpr_abs_err"]) / pl.tol_fpr_abs for v in expected.values())
    worst_m = max(mu_tol_ratio(k[0], v, pl) for k, v in expected.items())
    print(f"(info) largest error / E2 tolerance: sigma {worst_s:.3f}, "
          f"mu (encoding a) {worst_m:.3f}, fpr {worst_f:.3f}")

    log = Path(args.log) if args.log else None
    if log is None:
        name = f"E2.1_{stamp}.log"
        cands = []
        if run.resolve().parent.parent.name == "results":
            cands.append(run.resolve().parent.parent.parent / "logs" / "E2.1" / name)
        cands.append(run.resolve().parent.parent / "logs" / "E2.1" / name)
        log = next((c for c in cands if c.exists()), None)
    if log is not None and log.exists():
        print(f"log {log}")
        check_log(log, expected, len(run_rows), rep)
    elif args.log:
        rep.add("log given with --log exists", "-", False, str(args.log))
    else:
        print("log not found next to the run: log checks skipped")

    print("R3 independent check: " + ("PASS" if rep.ok else "FAIL"))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
