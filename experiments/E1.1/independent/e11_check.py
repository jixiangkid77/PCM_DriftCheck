#!/usr/bin/env python3
"""E1.1 check R3: independent rebuild of phase A configurations and intervals.

I wrote this check from E1_1_protocol.md and the histogram, quantile and BCa
definitions of E3_1_protocol.md alone, without reading the E1.1 run script.

Rebuilt configurations: I rebuild every array from the E1 seed policy and the
library (weights, inputs and device generator of index k, encodings.build,
effective_matrix with the readout flag, checksum.residuals stored as float32),
recompute the phase A rows, the per-array record and the ratio scales with
plain numpy, then build my own per-array histograms of |r| over theta e_j and
recompute every bootstrap replicate and jackknife value, and compare all of it
with the run.

Every configuration: from the stored replicates and jackknife values I
recompute the BCa intervals (rate, mean, spread, slope) and the percentile
intervals (conditional rate, theta), check that rate_cond_boot_undef counts the
undefined conditional-rate replicates and that the conditional interval is
given exactly when that count is 0, and check that every interval is ordered
and that the mean and spread intervals contain their point estimates.

Selection of the rebuilt configurations: the four named in R3 that are present
in the run's grids; if none is present, every (encoding, sigma_nu, m) of the
run; --all forces the latter.

    python experiments/E1.1/independent/e11_check.py --run results/E1.1/<runstamp>
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import statistics as pystats
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[3] / "src"))
sys.path[:0] = [str(d) for d in sorted((_HERE.parents[3] / "experiments").glob("E*"))]

from pcm_drift import checksum, encodings, metrics  # noqa: E402
from pcm_drift.crossbar import matmul  # noqa: E402
from E1_config import E1Config, make_inputs, make_weights, rng_device  # noqa: E402

R3_CONFIGS = [("b", 0.02, 16), ("a", 0.02, 16), ("c", 0.04, 8), ("b", 0.005, 32)]
ENC_ID = {"a": 0, "b": 1, "c": 2}
BOOT_SEED = (20260821, 11)
FULL = {"n_arrays": 500, "n_mvm": 1000, "n_boot": 2000}
ALPHA = (0.025, 0.975)
REL, ABS, REL_B = 1e-9, 1e-15, 1e-12
QCOLS = ["q01", "q05", "q25", "q50", "q75", "q95", "q99"]
PFLIP_COLS = ["p_flip_pcm_ref", "p_flip_fixed_raw", "p_flip_fixed_norm"]
NORMAL = pystats.NormalDist()

# histogram edges: 2049 values log-spaced on [1/4, 4], e_1024 = 1 exactly
EDGES = np.geomspace(0.25, 4.0, 2049)
EDGES[1024] = 1.0
LN_EDGES = np.log(EDGES)
N_CELLS = EDGES.size + 1


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def load_config(run: Path):
    """I rebuild E1Config from the snapshot the run actually used."""
    snap = json.loads((run / "config.json").read_text(encoding="utf-8"))
    raw = snap["config"]
    names = {f.name for f in dataclasses.fields(E1Config)}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise SystemExit(f"config.json has fields unknown to E1Config: {unknown}")
    cfg = E1Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    return cfg, snap


def read_csv(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(s) -> float:
    """CSV field as float; an empty field is NaN."""
    return float("nan") if s is None or s == "" else float(s)


def same(x: float, y: float) -> bool:
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=0.0)


def find(rows: list, **key) -> list:
    """Rows whose fields match key (floats compared to 1e-12, others as text)."""
    out = []
    for r in rows:
        ok = True
        for k, v in key.items():
            if isinstance(v, float):
                ok = r.get(k, "") != "" and same(float(r[k]), v)
            else:
                ok = r.get(k) == str(v)
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def configurations(cfg: E1Config) -> list:
    return [(e, si, mi) for e in cfg.encodings
            for si in range(len(cfg.sigma_nu_grid)) for mi in range(len(cfg.m_grid))]


def select(cfg: E1Config, force_all: bool) -> list:
    """(enc, si, mi) triples to rebuild, with si, mi indices in the run's grids."""

    def index(grid, v):
        return next((i for i, g in enumerate(grid) if same(float(g), float(v))), None)

    if force_all:
        return configurations(cfg)
    named = []
    for enc, sig, m in R3_CONFIGS:
        si, mi = index(cfg.sigma_nu_grid, sig), index(cfg.m_grid, m)
        if enc in cfg.encodings and si is not None and mi is not None:
            named.append((enc, si, mi))
    return named or configurations(cfg)


# ---------------------------------------------------------------------------
# rebuild and pooled statistics
# ---------------------------------------------------------------------------


def rebuild(cfg: E1Config, enc: str, si: int, mi: int, backend: str):
    """I rebuild all arrays of one configuration as E1 phase A does.

    Returns r [2, T, A, N, K] float32 (readout off, on), s [T, A] (ratio scale),
    and for encoding c the group flip flags [2, T, A, K] and the per-array
    sign-flip rates [T, A, 3] (pcm_ref, fixed_th raw, fixed_th norm).
    """
    sig, m = cfg.sigma_nu_grid[si], cfg.m_grid[mi]
    t_grid = [float(t) for t in cfg.t_rel_grid]
    T, A, N, K = len(t_grid), cfg.n_arrays, cfg.n_mvm, cfg.C // m
    r = np.empty((2, T, A, N, K), dtype=np.float32)
    s = np.empty((T, A), dtype=float)
    flips = np.zeros((2, T, A, K), dtype=bool) if enc == "c" else None
    pflip = np.zeros((T, A, 3), dtype=float) if enc == "c" else None
    for k in range(A):
        W = make_weights(cfg, k)
        X = make_inputs(cfg, k)
        st, lay = encodings.build(enc, W, m, sig, rng_device(cfg, k, enc, si, mi), cfg)
        for ti, t in enumerate(t_grid):
            s[ti, k] = encodings._ratio_scale(st, t, True)
            for nm in (0, 1):
                M, info = encodings.effective_matrix(st, lay, t, bool(nm), cfg)
                r[nm, ti, k] = checksum.residuals(matmul(X, M, backend), lay).astype(np.float32)
                if enc == "c":
                    flips[nm, ti, k] = checksum.group_flip_flags(info["flips"], lay)
            if enc == "c":
                fm = encodings.sign_flip_matrices(st, lay, t, cfg)
                pflip[ti, k] = [fm["pcm_ref"].mean(), fm["fixed_th_raw"].mean(), fm["fixed_th_norm"].mean()]
    return r, s, flips, pflip


def statistics(rn: np.ndarray, cfg: E1Config, flips_n) -> dict:
    """Phase A statistics, per-array record and histograms of one readout.

    rn [T, A, N, K] float32. theta is the (1 - FPR0) quantile of |r| at t0
    pooled over all arrays. I count exceedances on the stored float32 residuals
    with theta as a Python float, as E1 counts them (numpy then compares in
    float32). Mean and spread (population std) are computed in float64 from the
    residuals. The histogram of array a at t has cell i = the number of
    thresholds theta e_j strictly below |r|.
    """
    theta = float(np.quantile(np.abs(rn[0]).astype(np.float64).ravel(), 1.0 - cfg.fpr0))
    T, A, N, K = rn.shape
    thr = theta * EDGES
    out = {"theta": theta, "n": A * N * K, "n_arr": N * K,
           "k": np.empty(T, np.int64), "mean": np.empty(T), "std": np.empty(T),
           "q": np.empty((T, len(cfg.quantile_levels))),
           "s1": np.empty((T, A)), "s2": np.empty((T, A)), "exc": np.empty((T, A), np.int64),
           "hist": np.empty((T, A, N_CELLS), np.int64)}
    if flips_n is not None:
        out["kc"] = np.empty((T, A), np.int64)
        out["nc"] = np.empty((T, A), np.int64)
    offs = (np.arange(A) * N_CELLS)[:, None]
    for ti in range(T):
        big = np.abs(rn[ti]) > theta  # [A, N, K]
        x = rn[ti].astype(np.float64)
        mu = float(x.mean())
        out["exc"][ti] = big.sum(axis=(1, 2))
        out["k"][ti] = int(out["exc"][ti].sum())
        out["mean"][ti] = mu
        out["std"][ti] = math.sqrt(float(np.mean((x - mu) ** 2)))
        out["q"][ti] = np.percentile(x.ravel(), list(cfg.quantile_levels))
        out["s1"][ti] = x.sum(axis=(1, 2))
        out["s2"][ti] = (x * x).sum(axis=(1, 2))
        cells = np.searchsorted(thr, np.abs(x).reshape(A, N * K), side="left")
        out["hist"][ti] = np.bincount((cells + offs).ravel(), minlength=A * N_CELLS).reshape(A, N_CELLS)
        if flips_n is not None:
            keep = ~flips_n[ti]  # [A, K] groups with no flipped sign cell
            out["kc"][ti] = (big & keep[:, None, :]).sum(axis=(1, 2))
            out["nc"][ti] = N * keep.sum(axis=1)
    return out


# ---------------------------------------------------------------------------
# histograms, replicates, jackknife, intervals
# ---------------------------------------------------------------------------


def _pick(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.take_along_axis(a, idx[..., None], axis=-1)[..., 0]


def merged_quantile(H: np.ndarray, level: float) -> np.ndarray:
    """Quantile ratio q of merged histograms H [R, cells] (E3.1 definition)."""
    n = H.sum(axis=-1)
    p = level * (n - 1.0)
    cum = np.cumsum(H, axis=-1)
    i = np.argmax(cum >= (p + 1.0)[:, None], axis=-1)
    if np.any(i < 1) or np.any(i > EDGES.size - 1):
        raise ValueError("merged quantile outside the histogram edges")
    f = (p + 1.0 - _pick(cum, i - 1)) / _pick(H, i)
    return np.exp(LN_EDGES[i - 1] + f * (LN_EDGES[i] - LN_EDGES[i - 1]))


def exceed_at(H: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exceedances of q theta from histograms H [R, cells], e_j < q <= e_{j+1}."""
    j = np.searchsorted(EDGES, q, side="left") - 1
    if np.any(j < 0) or np.any(j > EDGES.size - 2):
        raise ValueError("threshold outside the histogram edges")
    cum = np.cumsum(H, axis=-1)
    tail = H.sum(axis=-1) - _pick(cum, j + 1)  # cells j+2 ... 2049
    frac = (LN_EDGES[j + 1] - np.log(q)) / (LN_EDGES[j + 1] - LN_EDGES[j])
    return tail + _pick(H, j + 1) * frac


def boot_weights(enc: str, si: int, mi: int, nm: int, A: int, B: int) -> np.ndarray:
    """Replicate weights [B, A]: n_arrays draws per replicate, counted per array."""
    rng = np.random.default_rng(np.random.SeedSequence([*BOOT_SEED, ENC_ID[enc], si, mi, nm]))
    W = np.empty((B, A))
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, A, size=A), minlength=A)
    return W


def weighted(W: np.ndarray, st: dict, cfg: E1Config) -> dict:
    """All replicate quantities for weight rows W [R, A] of one readout."""
    t_grid = np.asarray(cfg.t_rel_grid, dtype=float)
    T = t_grid.size
    hist = st["hist"].astype(np.float64)
    q = merged_quantile(W @ hist[0], 1.0 - cfg.fpr0)
    nw = W.sum(axis=1) * st["n_arr"]
    rate = np.stack([exceed_at(W @ hist[ti], q) for ti in range(T)], axis=1) / nw[:, None]
    mean = (W @ st["s1"].T) / nw[:, None]
    sigma = np.sqrt((W @ st["s2"].T) / nw[:, None] - mean ** 2)
    slope = np.array([metrics.late_slope(t_grid, sg, cfg.slope_t_min)[0] for sg in sigma])
    out = {"q": q, "rate": rate, "mean": mean, "sigma": sigma, "slope": slope}
    if "kc" in st:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["rate_cond"] = (W @ st["kc"].T.astype(float)) / (W @ st["nc"].T.astype(float))
    return out


def bca(reps, jk, est: float):
    """BCa bounds (E3.1 definition) from replicates, jackknife values and estimate."""
    reps = np.asarray(reps, dtype=float)
    jk = np.asarray(jk, dtype=float)
    if not (np.isfinite(est) and np.all(np.isfinite(reps)) and np.all(np.isfinite(jk))):
        return [float("nan"), float("nan")]
    B, n = reps.size, jk.size
    share = (np.sum(reps < est) + 0.5 * np.sum(reps == est)) / B
    z0 = NORMAL.inv_cdf(min(max(share, 1.0 / (2 * B)), 1.0 - 1.0 / (2 * B)))
    U = (n - 1) * (jk.mean() - jk)
    den = 6.0 * (np.sum(U ** 2) / n ** 2) ** 1.5
    a = float(np.sum(U ** 3) / n ** 3 / den) if den > 0 else 0.0
    out = []
    for p in ALPHA:
        z = NORMAL.inv_cdf(p)
        out.append(float(np.quantile(reps, NORMAL.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z))))))
    return out


def percentile(reps):
    """Percentile bounds; NaN when any replicate is undefined."""
    return [float(v) for v in np.quantile(np.asarray(reps, dtype=float), ALPHA)]


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


class Tally:
    """Collects failures and the largest relative deviation per quantity."""

    def __init__(self):
        self.fail = []
        self.dev = {}

    def close(self, what: str, mine, theirs, where: str = "", rel: float = REL, nan_ok: bool = False) -> None:
        a = np.asarray(mine, dtype=float)
        b = np.asarray(theirs, dtype=float)
        if a.shape != b.shape:
            self.fail.append(f"{what}{where}: shape {b.shape} in run, {a.shape} rebuilt")
            return
        d = np.abs(a - b)
        ok = (d <= np.maximum(rel * np.abs(b), ABS)) & np.isfinite(a) & np.isfinite(b)
        if nan_ok:
            ok |= np.isnan(a) & np.isnan(b)
        fin = np.isfinite(a) & np.isfinite(b)
        if fin.any():
            rd = d[fin] / np.where(np.abs(b[fin]) > 0, np.abs(b[fin]), 1.0)
            self.dev[what] = max(self.dev.get(what, 0.0), float(rd.max()))
        else:
            self.dev.setdefault(what, 0.0)
        if not ok.all():
            i = tuple(int(j) for j in np.argwhere(~ok)[0])
            self.fail.append(f"{what}{where}{list(i) if i else ''}: run {b[i].item()!r}, "
                             f"rebuilt {a[i].item()!r} ({int((~ok).sum())} of {ok.size} off)")

    def exact(self, what: str, mine, theirs, where: str = "") -> None:
        a = np.asarray(mine)
        b = np.asarray(theirs)
        if a.shape != b.shape:
            self.fail.append(f"{what}{where}: shape {b.shape} in run, {a.shape} rebuilt")
            return
        ok = a == b
        if not ok.all():
            i = tuple(int(j) for j in np.argwhere(~ok)[0])
            self.fail.append(f"{what}{where}{list(i) if i else ''}: run {b[i].item()!r}, "
                             f"rebuilt {a[i].item()!r} ({int((~ok).sum())} of {ok.size} off)")

    def devs(self, keys) -> str:
        return ", ".join(f"{k} {self.dev[k]:.1e}" for k in keys if k in self.dev)


ROW_KEYS = ["theta", "rate", "mean", "spread", "quantiles", "p_flip rows", "slope", "per-array s1", "per-array s2"]
REP_KEYS = ["q_boot", "rate_boot", "mean_boot", "sigma_boot", "rate_cond_boot", "slope_boot",
            "jk_rate", "jk_mean", "jk_sigma", "jk_slope"]


def compare_rebuilt(cfg, enc, si, mi, rebuilt, tabs, npz, B) -> Tally:
    r, s, flips, pflip = rebuilt
    summary, thresholds, slopes = tabs
    sig, m = float(cfg.sigma_nu_grid[si]), int(cfg.m_grid[mi])
    t_grid = [float(t) for t in cfg.t_rel_grid]
    A = cfg.n_arrays
    tl = Tally()
    key = f"s{si}_m{m}"

    def stored(name):
        if name not in npz:
            tl.fail.append(f"{name} missing in per_array_{enc}.npz")
            return None
        return npz[name]

    v = stored(f"s_ratio_{key}")
    if v is not None:
        tl.exact("s(t)", s, v)
    if enc == "c":
        v = stored(f"p_flip_{key}")
        if v is not None:
            tl.exact("per-array p_flip", pflip, v)

    for nm in (0, 1):
        st = statistics(r[nm], cfg, flips[nm] if enc == "c" else None)
        tag = f" [norm {nm}]"
        th = find(thresholds, encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm)
        if len(th) != 1:
            tl.fail.append(f"thresholds.csv{tag}: {len(th)} matching rows")
        else:
            tl.close("theta", st["theta"], num(th[0]["theta"]), tag)

        for ti, t in enumerate(t_grid):
            rows = find(summary, phase="A", encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm, t_rel=t)
            where = f" [norm {nm}, t/t0 {t:g}]"
            if len(rows) != 1:
                tl.fail.append(f"summary.csv{where}: {len(rows)} matching rows")
                continue
            row = rows[0]
            tl.exact("n", st["n"], int(row["n"]), where)
            tl.exact("n_exceed", int(st["k"][ti]), int(row["n_exceed"]), where)
            tl.close("rate", st["k"][ti] / st["n"], num(row["rate"]), where)
            tl.close("mean", st["mean"][ti], num(row["mean_r"]), where)
            tl.close("spread", st["std"][ti], num(row["sigma_r"]), where)
            tl.close("quantiles", st["q"][ti], [num(row[c]) for c in QCOLS], where)
            if enc == "c":
                kc, nc = int(st["kc"][ti].sum()), int(st["nc"][ti].sum())
                tl.close("p_flip rows", pflip[ti].mean(axis=0), [num(row[c]) for c in PFLIP_COLS], where)
                tl.exact("n_cond", nc, int(row["n_cond"]), where)
                tl.exact("n_exceed_cond", kc, int(row["n_exceed_cond"]), where)
                tl.close("rate", kc / nc if nc else float("nan"), num(row["rate_cond"]), where, nan_ok=True)

        sl = find(slopes, encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm)
        slope, icpt, npts = metrics.late_slope(np.asarray(t_grid), st["std"], cfg.slope_t_min)
        if len(sl) != 1:
            tl.fail.append(f"slope_ranking.csv{tag}: {len(sl)} matching rows")
        else:
            tl.close("slope", [slope, icpt, st["std"][-1]],
                     [num(sl[0][c]) for c in ("slope", "intercept", "sigma_r_last")], tag)
            tl.exact("slope n_points", npts, int(sl[0]["n_points"]), tag)

        sfx = f"_norm{nm}_{key}"
        for name, mine in (("s1", st["s1"]), ("s2", st["s2"])):
            v = stored(f"{name}{sfx}")
            if v is not None:
                tl.close(f"per-array {name}", mine, v, tag)
        exact_keys = [("exceed", st["exc"]), ("n_per_array", st["n_arr"])]
        if enc == "c":
            exact_keys += [("exceed_cond", st["kc"]), ("n_cond", st["nc"])]
        for name, mine in exact_keys:
            v = stored(f"{name}{sfx}")
            if v is not None:
                tl.exact(f"per-array {name}", mine, v, tag)

        if B is None:
            continue
        boot = weighted(boot_weights(enc, si, mi, nm, A, B), st, cfg)
        jack = weighted(1.0 - np.eye(A), st, cfg)
        pairs = [("q_boot", boot["q"]), ("rate_boot", boot["rate"]), ("mean_boot", boot["mean"]),
                 ("sigma_boot", boot["sigma"]), ("slope_boot", boot["slope"]),
                 ("jk_rate", jack["rate"]), ("jk_mean", jack["mean"]), ("jk_sigma", jack["sigma"]),
                 ("jk_slope", jack["slope"])]
        if enc == "c":
            pairs.append(("rate_cond_boot", boot["rate_cond"]))
        for name, mine in pairs:
            v = stored(f"{name}{sfx}")
            if v is not None:
                tl.close(name, mine, v, tag, rel=REL_B, nan_ok=True)
    return tl


def check_intervals(cfg, tabs, npzs, B) -> Tally:
    """Every configuration: intervals recomputed from the stored replicates."""
    summary, thresholds, slopes = tabs
    tl = Tally()
    t_grid = [float(t) for t in cfg.t_rel_grid]
    for enc, si, mi in configurations(cfg):
        sig, m = float(cfg.sigma_nu_grid[si]), int(cfg.m_grid[mi])
        z = npzs[enc]
        for nm in (0, 1):
            sfx = f"_norm{nm}_s{si}_m{m}"
            tag = f" [{enc} sigma_nu {sig:g} m {m} norm {nm}]"
            names = ["q_boot", "rate_boot", "mean_boot", "sigma_boot", "slope_boot",
                     "jk_rate", "jk_mean", "jk_sigma", "jk_slope"] + (["rate_cond_boot"] if enc == "c" else [])
            missing = [n for n in names if n + sfx not in z]
            if missing:
                tl.fail.append(f"per_array_{enc}.npz{tag}: missing {missing}")
                continue
            for n in names:
                rows = z[n + sfx].shape[0]
                want = cfg.n_arrays if n.startswith("jk_") else B
                if rows != want:
                    tl.fail.append(f"{n}{tag}: {rows} values, {want} expected")
            th = find(thresholds, encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm)
            if len(th) == 1:
                theta = num(th[0]["theta"])
                tl.close("theta_ci", percentile(z["q_boot" + sfx] * theta),
                         [num(th[0]["theta_ci_lo"]), num(th[0]["theta_ci_hi"])], tag, rel=REL_B)
            else:
                tl.fail.append(f"thresholds.csv{tag}: {len(th)} matching rows")
            sl = find(slopes, encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm)
            if len(sl) == 1:
                tl.close("slope_boot", bca(z["slope_boot" + sfx], z["jk_slope" + sfx], num(sl[0]["slope"])),
                         [num(sl[0]["slope_boot_lo"]), num(sl[0]["slope_boot_hi"])], tag, rel=REL_B, nan_ok=True)
            else:
                tl.fail.append(f"slope_ranking.csv{tag}: {len(sl)} matching rows")
            for ti, t in enumerate(t_grid):
                rows = find(summary, phase="A", encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm, t_rel=t)
                where = f"{tag[:-1]}, t/t0 {t:g}]"
                if len(rows) != 1:
                    tl.fail.append(f"summary.csv{where}: {len(rows)} matching rows")
                    continue
                row = rows[0]
                for col, est in (("rate", "rate"), ("mean", "mean_r"), ("sigma", "sigma_r")):
                    mine = bca(z[f"{col}_boot{sfx}"][:, ti], z[f"jk_{col}{sfx}"][:, ti], num(row[est]))
                    tl.close(f"{col}_boot", mine, [num(row[f"{col}_boot_lo"]), num(row[f"{col}_boot_hi"])],
                             where, rel=REL_B, nan_ok=True)
                check_cond(tl, enc, row, z["rate_cond_boot" + sfx][:, ti] if enc == "c" else None, where)
    return tl


def check_cond(tl: Tally, enc: str, row: dict, reps, where: str) -> None:
    """Conditional-rate interval: given only when no replicate is undefined.

    For encoding c, rate_cond_boot_undef must equal the number of non-finite
    stored replicates; lo/hi are empty when it is > 0 and otherwise equal the
    percentile interval. For encodings a and b the three fields are empty.
    """
    fields = ("rate_cond_boot_undef", "rate_cond_boot_lo", "rate_cond_boot_hi")
    if enc != "c":
        filled = [f for f in fields if row.get(f) not in (None, "")]
        if filled:
            tl.fail.append(f"rate_cond_boot{where}: {filled} filled for encoding {enc}")
        return
    undef = int(np.sum(~np.isfinite(reps)))
    text = row.get("rate_cond_boot_undef")
    if text in (None, ""):
        tl.fail.append(f"rate_cond_boot_undef{where}: missing, {undef} expected")
    elif not text.isdigit() or int(text) != undef:
        tl.fail.append(f"rate_cond_boot_undef{where}: run {text!r}, rebuilt {undef}")
    lo, hi = row.get("rate_cond_boot_lo") or "", row.get("rate_cond_boot_hi") or ""
    if undef > 0:
        if lo or hi:
            tl.fail.append(f"rate_cond_boot{where}: interval given with {undef} undefined replicates")
    elif not (lo and hi):
        tl.fail.append(f"rate_cond_boot{where}: interval missing with no undefined replicate")
    else:
        tl.close("rate_cond_boot", percentile(reps), [num(lo), num(hi)], where, rel=REL_B)


def check_order(cfg, tabs) -> tuple:
    """All intervals ordered; mean and spread intervals contain their estimates."""
    summary, thresholds, slopes = tabs
    fails = []
    n_conf = len(configurations(cfg))
    rows_a = [r for r in summary if r["phase"] == "A"]
    for name, rows, want in (("summary.csv phase A", rows_a, n_conf * 2 * len(cfg.t_rel_grid)),
                             ("thresholds.csv", thresholds, n_conf * 2), ("slope_ranking.csv", slopes, n_conf * 2)):
        if len(rows) != want:
            fails.append(f"{len(rows)} rows in {name}, {want} expected")
    spec = [(rows_a, "rate_boot_lo", "rate_boot_hi", None, True),
            (rows_a, "mean_boot_lo", "mean_boot_hi", "mean_r", True),
            (rows_a, "sigma_boot_lo", "sigma_boot_hi", "sigma_r", True),
            ([r for r in rows_a if r["encoding"] == "c"], "rate_cond_boot_lo", "rate_cond_boot_hi", None, False),
            (thresholds, "theta_ci_lo", "theta_ci_hi", None, True),
            (slopes, "slope_boot_lo", "slope_boot_hi", None, True)]
    for rows, lo_c, hi_c, pt_c, required in spec:
        for r in rows:
            tag = f"{r['encoding']} sigma_nu {r['sigma_nu']} m {r['m']} norm {r['ratio_norm']}"
            tag += f" t/t0 {r['t_rel']}" if "t_rel" in r else ""
            lo, hi = num(r.get(lo_c)), num(r.get(hi_c))
            if math.isnan(lo) and math.isnan(hi) and not required:
                continue
            if not (lo <= hi):
                fails.append(f"{tag}: {lo_c} {lo!r}, {hi_c} {hi!r}")
            if pt_c is not None and not (lo <= num(r[pt_c]) <= hi):
                fails.append(f"{tag}: {pt_c} {num(r[pt_c])!r} outside [{lo!r}, {hi!r}]")
    return fails, (len(rows_a), len(thresholds), len(slopes))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def show(label: str, fails: list) -> None:
    print(f"  {label}: {'PASS' if not fails else 'FAIL'}")
    for f in fails[:20]:
        print(f"    {f}")
    if len(fails) > 20:
        print(f"    ... {len(fails) - 20} more")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E1.1/<runstamp>")
    ap.add_argument("--all", action="store_true", help="rebuild every configuration of the run")
    args = ap.parse_args()

    run = Path(args.run)
    cfg, snap = load_config(run)
    backend = snap.get("cli_args", {}).get("backend") or "numpy"
    plan = snap.get("plan", {})
    smoke = bool(plan.get("smoke", snap.get("cli_args", {}).get("smoke", False)))
    tabs = (read_csv(run / "summary.csv"), read_csv(run / "thresholds.csv"), read_csv(run / "slope_ranking.csv"))
    npzs = {}
    for enc in cfg.encodings:
        with np.load(run / f"per_array_{enc}.npz") as z:
            npzs[enc] = {k: z[k] for k in z.files}
    B = (snap.get("e11") or plan.get("e11") or {}).get("n_boot")
    todo = select(cfg, args.all)
    print(f"R3 independent check of {run.name}: {cfg.n_arrays} arrays x {cfg.n_mvm} inferences, "
          f"{len(cfg.t_rel_grid)} t points, {B} replicates, backend {backend}, "
          f"{len(todo)} rebuilt configuration(s){' (smoke)' if smoke else ''}")

    ok_all = True
    if not smoke and not plan.get("replicate", False):
        dev = [f"{k} {v} (protocol {FULL[k]})" for k, v in
               (("n_arrays", cfg.n_arrays), ("n_mvm", cfg.n_mvm), ("n_boot", B)) if v != FULL[k]]
        show("plan sizes", dev)
        ok_all &= not dev

    for enc, si, mi in todo:
        t0 = time.perf_counter()
        rebuilt = rebuild(cfg, enc, si, mi, backend)
        tl = compare_rebuilt(cfg, enc, si, mi, rebuilt, tabs, npzs[enc], B)
        del rebuilt
        dt = time.perf_counter() - t0
        label = f"enc {enc}, sigma_nu {cfg.sigma_nu_grid[si]:g}, m {cfg.m_grid[mi]}"
        print(f"  {label}: {'PASS' if not tl.fail else 'FAIL'} ({dt:.1f} s)")
        print(f"    max rel dev, rows and record: {tl.devs(ROW_KEYS)}")
        print(f"    max rel dev, replicates and jackknife: {tl.devs(REP_KEYS)}")
        for f in tl.fail[:20]:
            print(f"    {f}")
        if len(tl.fail) > 20:
            print(f"    ... {len(tl.fail) - 20} more")
        ok_all &= not tl.fail

    if B is None:
        show("intervals", ["no replicate count in config.json"])
        ok_all = False
    else:
        tl = check_intervals(cfg, tabs, npzs, B)
        n_conf = len(configurations(cfg))
        keys = ["rate_boot", "mean_boot", "sigma_boot", "rate_cond_boot", "slope_boot", "theta_ci"]
        show(f"intervals of {n_conf} configurations x 2 readouts from the stored replicates "
             f"(max rel dev: {tl.devs(keys)})", tl.fail)
        ok_all &= not tl.fail

    fails, counts = check_order(cfg, tabs)
    show(f"interval order and point estimates ({counts[0]} + {counts[1]} + {counts[2]} rows)", fails)
    ok_all &= not fails

    print(f"R3 independent check: {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
