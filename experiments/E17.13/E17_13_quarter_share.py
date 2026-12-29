#!/usr/bin/env python3
"""E17.13: with limits at a quarter of the share: how the false reports spread over groups and tiles and what they add up to per image, in both
networks; all fault classes of E17.3 new and present before a renewal, and the shared converters of E17.8.

Run from the project root (needs the records of the runs in the configuration and the input codes of E17.2 and E17.6):

    python experiments/E17.13/E17_13_quarter_share.py              (full run)
    python experiments/E17.13/E17_13_quarter_share.py --smoke      (pipeline check: one tile per stage for the shared converters, 100 replicates)
    python experiments/E17.13/E17_13_quarter_share.py --resume results/E17.13/<runstamp>

Outputs per run: results/E17.13/<runstamp>/{config.json, network.csv, limits.csv, rates.csv, groups.csv, histogram.csv, detection.csv, nine.csv,
shared.csv, records/*.npz}, logs/E17.13/E17.13_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import E14_workload as net14  # noqa: E402
from E14_2_config import FAULTS  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import E15Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
import E17_8_shared_converter as e178  # noqa: E402
from E17_8_config import CASES, MEANS, E178Config  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E17_13_config import E172_RUN, E176_RUN, E179_RUN, E17_RUN, E18_RUN, SHARES, VERIFY, WHEN, WIDTHS, WIDTHS_FAULTS, WIDTHS_SHARED, E1713Config  # noqa: E402

EXP = "E17.13"
AI, HARM = [x[0] for x in ARMS].index(MAIN_ARM), e17.HARM


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def inverse(width, ms, ms0, rho):
    """Width of t0 over the width in use (chips x groups)."""
    return np.ones(ms.shape) if width in ("t0", "constant") else e177.inverse(width, ms, ms0, rho)


def scaled(x, r):
    """Window sums (last axis: running sum, sum of squares) over the width in use; r: width of t0 over it, with the axes of x but the last."""
    return x * np.stack([r, r * r], axis=-1).astype(np.float32)


class Resnet:
    """Records of the 61 tiles on the chips 8 to 23."""
    name = "resnet"

    def __init__(self, e, J, e17c, e15, e14):
        use, dev = J["blocks"]["use"], J["blocks"]["dev"]
        self.su, self.sd, layer = *(np.array([b[0].split(".")[0] for b in v]) for v in (use, dev)), [b[0] for b in use]
        self.parts = [s for s in e17.STAGES if s in set(self.su)]
        self.tw = np.array([J["tiles"][n] / layer.count(n) for n in layer])
        self.checks = np.array([J["checks"][s] for s in self.parts], float)
        two, self.R = [ROOT / r / "records" for r in (E172_RUN, E176_RUN)], []
        for b in range(len(use)):
            z = [np.load(d / f"tile_{b}.npz") for d in two]
            self.R.append({k: np.concatenate([x[k] for x in z], axis=a) for k, a in (("healthy", 2), ("ms", 2), ("rho", 3), ("group", 0))})
        self.cal = {}
        for o, rule in enumerate(("none_shrunk", "p1_shrunk")):
            ui = e17.NAMES.index(rule)
            self.cal[o] = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][AI, ui][..., :2] for b in range(len(dev))]
        D = e17.Design(e17c, e14, e15)
        self.products = {n: int(np.prod(v.shape)) * int(np.prod(D.hw.get(n, (1,)))) for n, v in D.V.items()}                  # the classifier is used once per image

    def windows(self, b, centre, ti):
        """Healthy windows (chips x windows x groups x 2) over the width of t0, mean squares at the age and at t0, factor of the law."""
        o, r = int(centre == "probe"), self.R[b]
        return r["healthy"][o, ti][..., :2].astype(np.float32), r["ms"][o, ti], r["ms"][o, 0], r["rho"][o, 1, ti]


class Transformer:
    """Records of the 84 tiles on eight chips."""
    name = "vit"

    def __init__(self, e, e14):
        e18._LIB = e18.compiled()
        D = e18.Design(E18Config(), e14, E15Config())
        dev, use = D.tiles()
        self.su, self.sd, layer = *(np.array([e18.kind_of(b[0]) for b in v]) for v in (use, dev)), [b[0] for b in use]
        self.parts = [k for k in KINDS if k in set(self.su)]
        inside = [n for n in D.M0 if n.startswith("blocks")]
        size = lambda n, r, c: D.M0[n].shape[0] // -r * (D.M0[n].shape[1] // -c)  # noqa: E731  blocks of r rows and c columns, rounded up
        self.tw = np.array([(D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) / layer.count(n) for n in layer])
        self.checks = np.array([sum(size(n, 128, 16) * D.hw[n][0] for n in inside if e18.kind_of(n) == k) for k in self.parts], float)
        self.R = [dict(np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")) for b in range(len(use))]
        cal = [np.load(ROOT / E18_RUN / "records" / f"dev_{b}.npz")["healthy"] for b in range(len(dev))]
        self.cal = {o: [c[int(o == 0)] for c in cal] for o in (0, 1)}
        self.products = {k: sum(D.M0[n].size * D.hw[n][0] for n in D.M0 if (e18.kind_of(n) if n in inside else "other") == k) for k in (*self.parts, "other")}

    def windows(self, b, centre, ti):
        o, r = int(centre == "zero"), self.R[b]
        return r["healthy"][o, ti].astype(np.float32), r["ms"][o, ti], r["ms"][o, 0], r["rho"][o, ti]


def limits_of(N, o, share, Wd):
    """Limits of the two window sums per tile of the evaluation: replicates x tiles x 2."""
    L = np.empty((len(Wd), len(N.su), 2))
    for p in N.parts:
        ids = np.nonzero(N.sd == p)[0]
        own = np.concatenate([np.full(N.cal[o][i][..., 0].size, i) for i in ids])
        for j in (0, 1):
            L[:, N.su == p, j] = e17.weighted_quantile(np.concatenate([N.cal[o][i][..., j].ravel() for i in ids]), own, Wd, 1.0 - share)[:, None]
    return L


def shares(X, L):
    """Share of the windows of every tile above one of its limits (replicates x tiles)."""
    out = np.empty(L.shape[:2])
    for b, x in enumerate(X):
        a, u = x.reshape(-1, 2), np.unique(L[:, b].astype(np.float32), axis=0)
        a = a[(a[:, 0] > u[:, 0].min()) | (a[:, 1] > u[:, 1].min())]
        hit = np.array([((a[:, 0] > v[0]) | (a[:, 1] > v[1])).sum() for v in u]) / (x.size // 2)
        out[:, b] = hit[np.unique(L[:, b].astype(np.float32), axis=0, return_inverse=True)[1].ravel()]
    return out


def healthy(N, e, rows, log):
    """Groups, tiles and images without a fault."""
    Wd, Wu = e17.resamples(N.sd, e.n_boot, [e.seed_base, 11, int(N.name == "vit"), 0]), e17.resamples(N.su, e.n_boot, [e.seed_base, 11, int(N.name == "vit"), 1])
    lim = {(o, k): limits_of(N, o, a, Wd) for o in (0, 1) for k, a in SHARES.items()}
    for (o, k), L in lim.items():
        rows["limits"] += [{"network": N.name, "part": p, "centre": ("zero", "probe")[o], "limits": k, **dict(zip(("running_sum", "sum_of_squares"), L[0, N.su == p][0]))} for p in N.parts]
    per_image, products = N.checks / 100.0, sum(N.products.values())
    rows["network"] += [{"network": N.name, "part": p, "tiles": int((N.su == p).sum()), "group_windows_per_image": w} for p, w in zip(N.parts, per_image)]
    rows["network"].append({"network": N.name, "part": "network", "tiles": len(N.su), "group_windows_per_image": per_image.sum(), "products_per_image": products})
    by_part = lambda v: np.stack([(Wu * v)[:, N.su == p].sum(axis=1) / Wu[:, N.su == p].sum(axis=1) for p in N.parts], axis=1)  # noqa: E731
    put = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731
    for width, centre in WIDTHS:
        for ti, t in enumerate(e.t):
            X = []
            for b in range(len(N.su)):
                x, *m = N.windows(b, centre, ti)
                X.append(scaled(x, inverse(width, *m)[:, None]))
            for k in SHARES:
                L, key = lim[int(centre == "probe"), k], {"network": N.name, "width": width, "limits": k, "t_rel": t}
                g, tile = by_part(shares(X, L)), by_part(shares([x.max(axis=2) for x in X], L))
                hit = [(x[..., 0] > L[0, b, 0]) | (x[..., 1] > L[0, b, 1]) for b, x in enumerate(X)]                    # chips x windows x groups
                alone = np.array([np.mean([(1.0 - (1.0 - h.mean()) ** h.shape[2]) for h, p_ in zip(hit, N.su) if p_ == p]) for p in N.parts])
                w = per_image / per_image.sum()
                for i, p in enumerate(N.parts + ["network"]):
                    a, b_ = (g @ w, tile @ w) if p == "network" else (g[:, i], tile[:, i])
                    est, lo, hi = e17.interval(a, e.level)
                    row = {**key, "part": p, "group_windows": est, "group_windows_lo": lo, "group_windows_hi": hi, "one_percent": "kept" if hi <= e.level_kept else "exceeded" if lo > e.level_kept else "open",
                           **put("tile_windows", b_), "tile_windows_if_independent": float(alone @ w if p == "network" else alone[i])}
                    if p == "network":
                        row.update({**put("reports_per_image", g @ per_image), "products_of_the_verification": float(est * per_image.sum() * VERIFY * 2048 / products)})
                    rows["rates"].append(row)
                n = np.concatenate([h.sum(axis=1).ravel() for h in hit])                                              # reports of every group in its windows
                nw, top = hit[0].shape[1], np.sort(n)[::-1]
                rows["groups"].append({**key, "groups": n.size, "windows_of_a_group": nw, "never": float((n == 0).mean()), **{f"above_{q:g}": float((n > q * nw).mean()) for q in (0.01, 0.05, 0.1, 0.5)},
                                       **{f"percentile_{q}": float(np.quantile(n / nw, q / 100, method="inverted_cdf")) for q in (50, 90, 95, 99)}, "largest": float(n.max() / nw),
                                       "reports_from_top_tenth": float(top[:round(0.1 * n.size)].sum() / max(n.sum(), 1)), "reports_from_above_0.1": float(n[n > 0.1 * nw].sum() / max(n.sum(), 1))})
                rows["histogram"] += [{**key, "reports": j, "groups": int(c)} for j, c in enumerate(np.bincount(n, minlength=nw + 1)) if c]
                r = rows["rates"][-1]
                if k == "quarter":
                    log.info("%s, %s, quarter, t/t0 %g: groups %.4f (%.4f to %.4f) %s, tiles %.4f, per image %.1f (%.1f to %.1f); groups without a report %.3f, above a tenth %.4f", N.name, width, t, r["group_windows"], r["group_windows_lo"],
                             r["group_windows_hi"], r["one_percent"], r["tile_windows"], r["reports_per_image"], r["reports_per_image_lo"], r["reports_per_image_hi"], rows["groups"][-1]["never"], rows["groups"][-1]["above_0.1"])
    return lim, Wu


def classes(N, e, lim, W, rows, log):
    """The 34 fault classes, group with the fault, new after the last renewal or present before it."""
    F = [np.load(ROOT / E179_RUN / "renewal" / "records" / f"tile_{b}.npz") for b in range(len(N.su))]
    F = [{k: z[k] for k in ("faulty", "ms")} for z in F]
    average = lambda v: (W * N.tw * v).sum(axis=1) / (W * N.tw).sum(axis=1)  # noqa: E731
    for width in WIDTHS_FAULTS:
        o = int(width != "constant")
        for when in WHEN if o else WHEN[:1]:
            for tf, t in enumerate(e.t_faults):
                ti, V = e.t.index(t), {}
                for fi, f in enumerate(FAULTS):
                    X = []
                    for r, n in zip(N.R, F):
                        at = np.arange(len(r["group"])), r["group"]
                        inv = inverse(width, r["ms"][o, ti] if when == "after" else n["ms"][tf, :, fi], r["ms"][o, 0], r["rho"][o, 1, ti])[at]
                        X.append(scaled(n["faulty"][1 + WHEN.index(when) if o else 0, tf, :, :, fi].astype(np.float32), inv[:, None]))
                    for k in ("full", "quarter"):
                        V[k, f] = average(shares(X, lim[o, k]))
                        rows["detection"].append({"width": width, "fault_present": when, "t_rel": t, "limits": k, "fault": f, **dict(zip(("tiles", "lo", "hi"), e17.interval(V[k, f], e.level)))})
                for k in ("full", "quarter"):
                    v = np.mean([V[k, f] for f in HARM], axis=0)
                    rows["nine"].append({"width": width, "fault_present": when, "t_rel": t, "limits": k, **dict(zip(("nine_tiles", "lo", "hi"), e17.interval(v, e.level)))})
                log.info("nine faults, %s, fault %s the renewal, t/t0 %g: full %.4f, quarter %.4f", width, when, t, rows["nine"][-2]["nine_tiles"], rows["nine"][-1]["nine_tiles"])


def shared_job(b, use, e8, e17c, e15, e14, lim, refs):
    """E17.8's cases with these limits on the chips 8 to 23: whether a group reports a window, per width, for a fault after and before the renewal."""
    out, stage = [], use[b][0].split(".")[0]
    for run, first in ((E172_RUN, 8), (E176_RUN, 16)):
        e178.E2 = dataclasses.replace(E172Config(), first_chip=first)
        new, old = e178.tile_job(b, use, e8, e17c, e15, e14, ROOT / E17_RUN, ROOT / run, lim), np.load(ROOT / run / "records" / f"tile_{b}.npz")
        hit = np.zeros((len(WIDTHS_SHARED),) + new["windows"].shape, bool)
        for wi, width in enumerate(WIDTHS_SHARED):
            for vi, when in enumerate(WHEN):
                for tf, t in enumerate(e8.t):
                    i2 = e178.E2.t.index(t)
                    ms, ms0, rho = old["ms"][e178.O, i2], old["ms"][e178.O, 0], old["rho"][e178.O, 1, i2]
                    for ci in range(len(CASES)):
                        inv = e178.inverse(width, ms if when == "after" else new["ms"][tf, :, ci], ms0, rho, refs[stage, t])
                        hit[wi, vi, tf, :, :, ci] = new["windows"][vi, tf, :, :, ci] * inv[:, None] > 1.0
        out.append(hit)
    hit = np.concatenate(out, axis=3)
    return {"hit": np.packbits(hit), "shape": np.array(hit.shape)}


def worker(arg):
    b, run_dir = arg[0], arg[-1]
    out = run_dir / "records" / f"shared_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, tmp = time.perf_counter(), out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **shared_job(*arg[:-1]))
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def shared(N, e, W, ids, run_dir, rows, log):
    H, W, tw = [], W[:, ids], N.tw[ids]
    for b in ids:
        z = np.load(run_dir / "records" / f"shared_{b}.npz")
        H.append(np.unpackbits(z["hit"], count=int(np.prod(z["shape"]))).reshape(z["shape"]).astype(bool))       # widths x when x ages x chips x windows x cases x groups
    S = {"group": np.stack([h.mean(axis=(3, 4, 6)) for h in H]), "tile": np.stack([h.any(axis=6).mean(axis=(3, 4)) for h in H])}
    average = lambda v: (W * tw) @ v / (W @ tw)  # noqa: E731
    for wi, width in enumerate(WIDTHS_SHARED):
        for vi, when in enumerate(WHEN):
            for tf, t in enumerate(E178Config().t):
                for where, name, faults in [(w, f, (f,)) for w, f in CASES] + list(MEANS):
                    row = {"width": width, "fault_present": when, "t_rel": t, "columns": where, "fault": name}
                    for unit, s in S.items():
                        v = np.mean([s[:, wi, vi, tf, CASES.index((where, f))] for f in faults], axis=0)
                        row.update(dict(zip((f"{unit}_windows", f"{unit}_windows_lo", f"{unit}_windows_hi"), e17.interval(average(v), e.level))))
                    rows["shared"].append(row)
                    if name == "bits" and t == 1e4:
                        log.info("shared converter, %s, %s, fault %s the renewal, t/t0 %g: groups %.3f, tiles %.3f", where, width, when, t, row["group_windows"], row["tile_windows"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.13")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E1713Config()
    if args.smoke:
        e = dataclasses.replace(e, n_boot=100)
    runs = {n: ROOT / r for n, r in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.6", E176_RUN), ("E17.9", E179_RUN), ("E18", E18_RUN))}
    e17c, e15, e14 = plan17(runs["E17"])
    h0 = net14.file_hashes(base_inputs(("E17.13/E17_13_quarter_share.py", "E17.13/E17_13_config.py", "E17.13/E17_13_protocol.md", "E17.13/independent/e1713_check.py", "E17.8/E17_8_shared_converter.py", "E17.8/E17_8_config.py",
                                        "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E17.3/E17_3_fault_before_renewal.py", "E17.3/E17_3_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E18/E18_second_network.py",
                                        "E18/E18_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [r / "config.json" for r in runs.values()] + [runs["E17.9"] / "shared" / "references.csv", runs["E17"] / "limits.csv"])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E17.13: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_13": dataclasses.asdict(e), "runs": {n: r.name for n, r in runs.items()}, "shares": SHARES, "widths": WIDTHS, "widths_faults": WIDTHS_FAULTS, "widths_shared": WIDTHS_SHARED, "faults": FAULTS, "nine": HARM,
                                  "cases": CASES, "verify": VERIFY, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(WIDTHS)} widths, {len(SHARES)} shares, {len(e.t)} ages, {len(FAULTS)} faults")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    A, rows = Resnet(e, J, e17c, e15, e14), {k: [] for k in ("network", "limits", "rates", "groups", "histogram", "detection", "nine", "shared")}
    lim, W = healthy(A, e, rows, log)
    log.info("ResNet-18 without a fault done (%.0f s)", time.perf_counter() - t0)
    healthy(Transformer(e, e14), e, rows, log)
    log.info("transformer without a fault done (%.0f s)", time.perf_counter() - t0)
    classes(A, e, lim, W, rows, log)
    log.info("fault classes done (%.0f s)", time.perf_counter() - t0)
    band._D, e8 = e17.Design(e17c, e14, e15), E178Config()
    refs = {(r["stage"], float(r["t_rel"])): {k: float(r[k]) for k in ("cap", "typical", "most")} for r in read(runs["E17.9"] / "shared" / "references.csv")}
    quarter = {p: tuple(lim[1, "quarter"][0, A.su == p][0]) for p in A.parts}
    ids = [int(np.nonzero(A.su == p)[0][0]) for p in A.parts] if args.smoke else list(range(len(use)))
    pooled([(b, use, e8, e17c, e15, e14, quarter, refs, run_dir) for b in ids], e, log, t0, worker)
    shared(A, e, W, ids, run_dir, rows, log)
    for name, r in rows.items():
        keys = list(dict.fromkeys(k for x in r for k in x))
        net14.write_csv(run_dir / f"{name}.csv", [{k: x.get(k, "") for k in keys} for x in r])
    # R0: rates and detection with the full share, and those of the transformer, against the earlier tables
    d = {}
    for r in read(runs["E17.6"] / "rates.csv"):
        if r["chips"] == "all" and r["part"] == "network":
            w = {"probe_law": "law", "probe_measured": "measured", "probe_t0": "t0", "zero_t0": "constant"}.get(r["rule"])
            d["E17.6", w, r["limits"], float(r["t_rel"])] = float(r["windows_reported"]) if w else None
    for r in read(runs["E18"] / "rates.csv"):
        if r["part"] == "network":
            d["E18", r["rule"], r["limits"], float(r["t_rel"])] = float(r["windows_reported"])
    off = [abs(r["group_windows"] - d[k]) for r in rows["rates"] if r["part"] == "network" for k in [("E17.6" if r["network"] == "resnet" else "E18", r["width"], r["limits"], r["t_rel"])] if d.get(k) is not None]
    old = {(r["rule"], r["fault_present"], float(r["t_rel"]), r["fault"]): float(r["tiles"]) for r in read(runs["E17.9"] / "renewal" / "detection.csv")}
    both = [abs(r["tiles"] - old[k]) for r in rows["detection"] if r["limits"] == "full" for k in [({"law": "probe_law", "measured": "probe_measured"}.get(r["width"]), r["fault_present"], r["t_rel"], r["fault"])] if k in old]
    log.info("R0: %d rates without a fault against E17.6 and E18, largest difference %.1e; %d detection rates with the full share against E17.9, %.1e", len(off), max(off), len(both), max(both))
    again, kept = shared_job(ids[0], use, e8, e17c, e15, e14, quarter, refs), np.load(run_dir / "records" / f"shared_{ids[0]}.npz")
    log.info("R2: first tile of the shared converters computed again, equal: %s", all(np.array_equal(v, kept[k]) for k, v in again.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
