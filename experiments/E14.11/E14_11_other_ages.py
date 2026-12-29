#!/usr/bin/env python3
"""E14.11: the faults that cost more than one point of accuracy at 10^4 t0, in both networks: what they cost at t0 and at 10^6 t0, and the share of them that
the band reports at t0, 10^2, 10^4 and 10^6 t0, with the check on the tile of the chip that the images went through.

Run from the project root:

    python experiments/E14.11/E14_11_other_ages.py              (full run)
    python experiments/E14.11/E14_11_other_ages.py --smoke      (pipeline check: one chip of each network, 100 images)
    python experiments/E14.11/E14_11_other_ages.py --resume results/E14.11/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E14.11/<runstamp>/{config.json, cost.csv, coverage.csv, cases.csv, primary.csv,
partial/*.npz, records/*.npz}, logs/E14.11/E14.11_<runstamp>.log.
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
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
import E14_8_same_devices as e148  # noqa: E402
from E15_config import FAULTS as FAULTS_15  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E18_1_config import E181Config  # noqa: E402
import E18_1_fault_cost as e181  # noqa: E402
from E14_11_config import E1410_RUN, E147_RUN, E148_RUN, E172_RUN, E176_RUN, E17_RUN, E181_RUN, E18_RUN, HARM, RULES, SHARES, SPANS, E1411Config  # noqa: E402

EXP = "E14.11"
NETS = ("resnet", "vit")
COLUMN = e148.COLUMN
E7 = e147.E147Config()
RUNS = {k: ROOT / v for k, v in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.6", E176_RUN), ("E14.7", E147_RUN), ("E14.8", E148_RUN), ("E18", E18_RUN), ("E18.1", E181_RUN), ("E14.10", E1410_RUN))}


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def worker(arg):
    """own: the windows of the tiles of one chip of the ResNet-18 at one age (E14.8); loss: classes given to one batch of images with every fault (E14.7, E18.1)."""
    kind, net, ti, c, k, cases, e, D = arg
    out = D["run_dir"] / ("records" if kind == "own" else "partial") / f"{kind}_{net}_{ti}_{c}_{k}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, t = time.perf_counter(), e.t[ti]
    if kind == "own":
        e148.TI, e148.E7 = ti, dataclasses.replace(E7, t=t)
        rec = e148.own_job(c, sorted({b for b, _ in cases}), D["use"][net], e, D["e17c"], D["e15"], D["e14"], {"E17": RUNS["E17"], "E17.2": RUNS["E17.2" if c < 16 else "E17.6"]})
    elif net == "resnet":
        rec = e147.batch_job("further", c, k, cases, D["use"][net], dataclasses.replace(E7, t=t), D["e17c"])
    else:
        rec = e181.batch_job("further", c, k, [(b, e181.CASES.index(COLUMN[f])) for b, f in cases], D["use"][net], dataclasses.replace(E181Config(), t=t), E18Config())
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# networks
# ---------------------------------------------------------------------------

class Net:
    """Harmful faults of one network, the development windows of its parts and the resampled weights of its tiles."""

    def __init__(self, name, use, dev, cases, e):
        self.name, self.use, self.cases, self.of = name, use, cases, (lambda b: b[0].split(".")[0]) if name == "resnet" else (lambda b: e18.kind_of(b[0]))
        self.dev, self.part = [self.of(b) for b in dev], [self.of(b) for b in use]
        self.parts = list(dict.fromkeys(self.dev)) if name == "resnet" else list(KINDS)
        s = NETS.index(name)
        self.Wd, self.Wu = e17.resamples(np.array(self.dev), e.n_boot, [e.seed_base, 11, s, 0]), e17.resamples(np.array(self.part), e.n_boot, [e.seed_base, 11, s, 1])
        self.tile = np.array([b for b, _, _ in cases])
        self.cal = {}
        for off in ("none", "p1"):
            if name == "resnet":
                i = [a[0] for a in ARMS].index(MAIN_ARM), e17.NAMES.index(f"{off}_shrunk")
                self.cal[off] = [np.load(RUNS["E17"] / "records" / f"cal_{b}.npz")["cal"][i][..., :2] for b in range(len(dev))]
            else:
                self.cal[off] = [np.load(RUNS["E18"] / "records" / f"dev_{b}.npz")["healthy"][e18.CENTRES.index({"none": "zero", "p1": "probe"}[off]), 0] for b in range(len(dev))]

    def limits(self, off, alpha):
        """Limits of the two sums per replicate and part of the network."""
        out = {}
        for p in self.parts:
            ids = [i for i, q in enumerate(self.dev) if q == p]
            own = np.concatenate([np.full(self.cal[off][i][..., 0].size, i) for i in ids])
            out[p] = np.stack([e17.weighted_quantile(np.concatenate([self.cal[off][i][..., k].ravel() for i in ids]), own, self.Wd, 1.0 - alpha) for k in (0, 1)], axis=1)
        return out

    def windows(self, run_dir, ti, off, width):
        """Windows of the group with every harmful fault (cases x windows x 2) at one age, over the width in use."""
        out = []
        for b, c, f in self.cases:
            if self.name == "resnet":
                p, i = RUNS["E14.8" if c < 16 else "E14.10"] / "records" / f"own_{c}.npz", ("none", "p1").index(off)
                z = _load(p if ti == 2 else run_dir / "records" / f"own_resnet_{ti}_{c}_0.npz")
                x, ms0, ms, rho, g = z[f"faulty_{b}"][i][:, f], z[f"ms_{b}"][i, 0], z[f"ms_{b}"][i, 1], z[f"rho_{b}"][i], int(z[f"group_{b}"])
            else:
                z, i = _load(RUNS["E18"] / "records" / f"use_{b}.npz"), e18.CENTRES.index({"none": "zero", "p1": "probe"}[off])
                x, ms0, ms, rho, g = z["faulty"][i, ti, c][:, FAULTS_15.index(COLUMN[f])], z["ms"][i, 0, c], z["ms"][i, ti, c], z["rho"][i, ti, c], int(z["group"][c])
            v = 1.0 if width == "t0" else e177.inverse(width, ms[None], ms0[None], np.array([rho]))[0, g]
            out.append(x * np.array([v, v * v], np.float32))
        return np.stack(out)


_CACHE = {}


def _load(p):
    if p not in _CACHE:
        _CACHE[p] = dict(np.load(p))
    return _CACHE[p]


def losses(files, cases, index, n_batch):
    """Images of 2000 that every fault costs on balance, and the share of them that is right without it, per case; the number of batches per case."""
    lost, right, seen, at = np.zeros(len(cases), int), np.zeros(len(cases), int), np.zeros(len(cases), int), {c: i for i, c in enumerate(cases)}
    for p, c, k in files:
        if k >= n_batch:
            continue
        z = np.load(p)
        ok = z["ref"] == z["label"]
        for j, (b, f) in enumerate(z["cases"]):
            i = at.get((int(b), c, index(int(f))))
            if i is not None:
                lost[i] += int(ok.sum()) - int((z["pred"][j] == z["label"]).sum())
                right[i] += int(ok.sum())
                seen[i] += 1
    return lost, right, seen


def known(name):
    """Files with the losses of E14.10 at 10^4 t0."""
    d = [RUNS[k] / "partial" for k in (("E14.7", "E14.8", "E14.10") if name == "resnet" else ("E18.1",))]
    out = []
    for p in (p for q in d for p in sorted(q.glob("*.npz"))):
        kind, c, k = p.stem.rsplit("_", 2)
        if kind not in ("use", "row"):                                                                # these are the first looks
            out.append((p, int(c), int(k)))
    return out


def tables(run_dir, N, e, log, n_batch):
    rows = {k: [] for k in ("cost", "coverage", "cases")}
    V = {}
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v[np.isfinite(v)], e.level)))  # noqa: E731
    n_img = n_batch * e.batch
    for X in N:
        n, w = X.name, X.Wu[:, X.tile].astype(float)
        share = lambda x, m: np.divide((w * x)[:, m].sum(axis=1), w[:, m].sum(axis=1), out=np.full(len(w), np.nan), where=w[:, m].sum(axis=1) > 0)  # noqa: E731,B023
        index = (lambda f: f if f < len(COLUMN) else -1) if n == "resnet" else (lambda f: COLUMN.index(e181.CASES[f]) if e181.CASES[f] in COLUMN else -1)
        L = {}
        for ti in [i for i, t in enumerate(e.t) if t == e.t_known or t in e.t_loss]:
            new = [(p, *map(int, p.stem.split("_")[3:])) for p in sorted((run_dir / "partial").glob(f"loss_{n}_{ti}_*.npz"))]
            files = known(n) if e.t[ti] == e.t_known else new
            L[ti], right, seen = losses(files, X.cases, index, n_batch)
            assert (seen == n_batch).all(), (n, ti, seen.min(), seen.max())
            if e.t[ti] == e.t_known and new:                                                          # one chip was run again at the age of E14.10
                a, _, s = losses(new, X.cases, index, n_batch)
                b = losses([q for q in files if any(q[1:] == r[1:] for r in new)], X.cases, index, n_batch)[0]
                log.info("R0: %s, %g t0, images lost in the batches run again against the earlier runs: %d faults, largest difference %d", n, e.t[ti], (s > 0).sum(), np.abs(a - b)[s > 0].max())
            m, loss = L[ti] > HARM * n_img, L[ti] / n_img
            V[n, "cost", ti], V[n, "still", ti] = share(loss, m | True), share(m, m | True)
            rows["cost"].append({"network": n, "t_rel": e.t[ti], "cases": len(m), "accuracy_without": float(right.mean() / n_img), **put("lost_mean", V[n, "cost", ti]), "lost_median": float(np.median(loss)), "above_half_a_point": int((loss > HARM / 2).sum()),
                                 "harmful": int(m.sum()), **{k if k == "harmful_share" else f"harmful_share_{k}": v for k, v in put("harmful_share", V[n, "still", ti]).items()}})
        for (rule, off, width), (s, alpha) in ((r, q) for r in RULES for q in SHARES.items()):
            lim = X.limits(off, alpha)
            q = np.stack([lim[X.part[b]] for b in X.tile], axis=1)                                      # replicates x cases x 2
            for ti, t in enumerate(e.t):
                F = X.windows(run_dir, ti, off, width)
                for span in SPANS:
                    D = np.empty(q.shape[:2])
                    for i in range(len(F)):
                        u, back = np.unique(q[:, i].astype(np.float32), axis=0, return_inverse=True)
                        D[:, i] = np.array([((F[i, :, 0] > a) | (F[i, :, 1] > b)).reshape(-1, span).any(axis=1).mean() for a, b in u])[back.ravel()]
                    for which, m in [("at 1e4 t0", np.ones(len(F), bool))] + ([("at this age", L[ti] > HARM * n_img)] if ti in L else []):
                        v = V[n, rule, s, span, which, ti] = share(D, m)
                        rows["coverage"].append({"network": n, "rule": rule, "limits": s, "inferences": 100 * span, "t_rel": t, "harmful": which, "cases": int(m.sum()), **put("reported", v), "every_time": int((D[0][m] == 1).sum()),
                                                 "less_than_half": int((D[0][m] < 0.5).sum()), "loss_reported": float((D[0] * L[ti])[m].sum() / L[ti][m].sum()) if ti in L else ""})
                    if rule == "law" and s == "quarter" and span == SPANS[-1]:
                        rows["cases"] += [{"network": n, "t_rel": t, "tile": b, "matrix": X.use[b][0], "chip": c, "fault": COLUMN[f], "lost": int(L[ti][i]) if ti in L else "", "reported": float(D[0, i])} for i, (b, c, f) in enumerate(X.cases)]
                    if t == e.t_known:
                        log.info("R0: %s, %s, %s, %d inferences: reports against cases.csv of E14.10, largest difference %.1e", n, rule, s, 100 * span, np.abs(D[0] - np.array([X.known[c][f"{rule}_{s}_{100 * span}"] for c in X.cases])).max())
    claims = []
    for X in N:
        n = X.name
        low = np.min([V[n, "law", "quarter", SPANS[-1], "at this age", ti] for ti in range(len(e.t)) if (n, "cost", ti) in V], axis=0)
        claims += [(f"{n}: smallest share over the ages of the faults harmful at the age that are reported within 1000 inferences (law, quarter), minus {e.claim:g}", low - e.claim),
                   (f"{n}: accuracy lost to the faults at t0 minus at {e.t_known:g} t0", V[n, "cost", 0] - V[n, "cost", e.t.index(e.t_known)])]
    claims = [(w, v[np.isfinite(v)]) for w, v in claims]
    ps = [e17.p_value(np.round(v, 7)) for _, v in claims]
    rows["primary"] = [{"id": f"P{i + 1}", "claim": w, **put("estimate", v), "p_at_most": p, "p_holm": h} for i, ((w, v), p, h) in enumerate(zip(claims, ps, net14.holm(ps)))]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.11")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1411Config(), n_boot=100 if args.smoke else 1000, n_further=100 if args.smoke else 2000)
    e17c, e15, e14 = plan17(RUNS["E17"])
    own = ("E14.11/E14_11_other_ages.py", "E14.11/E14_11_config.py", "E14.11/E14_11_protocol.md", "E14.11/independent/e1411_check.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c", "E14.8/E14_8_same_devices.py",
           "E14.8/E14_8_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.7/E17_7_tile_median.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18.1/E18_1_fault_cost.py", "E18.1/E18_1_config.py", "E14.4/E14_4_costly_faults.py",
           "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in RUNS.values()] + [RUNS["E14.10"] / "cases.csv"] + [e18.DATA / f for f in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values():
        print("E14.11: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_11": dataclasses.asdict(e), "runs": {k: v.name for k, v in RUNS.items()}, "faults": COLUMN, "cases_vit": e181.CASES, "faults_e15": FAULTS_15, "rules": RULES, "shares": SHARES, "spans": SPANS, "harm": HARM, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(e.t)} ages, {e.n_further} images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((RUNS["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    D18 = e18.Design(E18Config(), e14, e15)
    dev18, use18 = D18.tiles()
    use, dev = {"resnet": [tuple(b) for b in J["blocks"]["use"]], "vit": use18}, {"resnet": [tuple(b) for b in J["blocks"]["dev"]], "vit": dev18}
    known_rows = {n: {} for n in NETS}
    with open(RUNS["E14.10"] / "cases.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["further_images"] or 0) == E7.n_further and int(r["lost_further"]) > HARM * E7.n_further:
                known_rows[r["network"]][int(r["tile"]), int(r["chip"]), COLUMN.index(r["fault"])] = {k: float(r[k]) for k in r if k.split("_")[0] in ("law", "median", "constant")}
    N = []
    for n in NETS:
        cs = sorted(known_rows[n])
        cs = [c for c in cs if not args.smoke or c[1] == cs[0][1]]
        N.append(Net(n, use[n], dev[n], cs, e))
        N[-1].known = known_rows[n]
    e147._D = band._D = e17.Design(e17c, e14, e15)
    e147._LIB, e18._D = e147.compiled(), D18
    e181._D = D18
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e148.E2.t))
    e148._LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("networks and law ready: %s (%.0f s)", ", ".join(f"{len(X.cases)} harmful faults in {len(set(X.tile))} tiles of the {X.name}" for X in N), time.perf_counter() - t0)
    shared = {"run_dir": run_dir, "use": use, "e17c": e17c, "e15": e15, "e14": e14}
    n_batch, jobs = e.n_further // e.batch, []
    for ti, t in enumerate(e.t):
        for X in N:
            chips = sorted({c for _, c, _ in X.cases})
            for c in chips:
                cs = [(b, f) for b, d, f in X.cases if d == c]
                jobs += [("own", X.name, ti, c, 0, cs, e, shared)] if X.name == "resnet" and t != e.t_known else []
                jobs += [("loss", X.name, ti, c, k, cs, e, shared) for k in range(n_batch) if t in e.t_loss or (t == e.t_known and c == chips[0] and k < 2)]
    pooled(sorted(jobs, key=lambda j: j[0] != "own"), e, log, t0, worker)
    same = [int(np.load(p)["whole"][1]) for p in sorted((run_dir / "partial").glob("loss_*.npz"))]
    log.info("R2: a pass from the matrix with the fault equals a whole pass in %d of %d batches", sum(same), len(same))
    for name, rows in tables(run_dir, N, e, log, n_batch).items():
        net14.write_csv(run_dir / f"{name}.csv", rows)
        for r in rows if name != "cases" else []:
            if name != "coverage" or (r["limits"] == "quarter" and r["harmful"] == "at this age"):
                log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
