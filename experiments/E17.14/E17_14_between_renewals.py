#!/usr/bin/env python3
"""E17.14: false reports and detection of the band just after a renewal, in the middle of the interval and just before the next one, in both networks.

Run from the project root:

    python experiments/E17.14/E17_14_between_renewals.py              (full run)
    python experiments/E17.14/E17_14_between_renewals.py --smoke      (pipeline check: one chip, two renewals, some tiles, 100 replicates)
    python experiments/E17.14/E17_14_between_renewals.py --resume results/E17.14/<runstamp>

Needs the runs of E17 and E18 (partial/, records/), E17.2 and E17.6 (partial/, records/), data/E14 and data/E18. Outputs per run:
results/E17.14/<runstamp>/{config.json, rates.csv, interval.csv, kept.csv, detection.csv, nine.csv, accuracy.csv, widths.csv, primary.csv, records/*.npz}, logs/E17.14/E17.14_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E17_14_config import E172_RUN, E176_RUN, E17_RUN, E18_RUN, LATE, MAIN, POSITIONS, RENEWALS, SHARES, WEIGHTS, WIDTHS, E1714Config  # noqa: E402

EXP, E2, C18 = "E17.14", E172Config(), E18Config()
AGES = sorted({r * p for r in RENEWALS for p in POSITIONS})
NETS = ("resnet", "vit")
_S = {}


class Since:
    """The variance laws of E17.2 and E18 for any age after a renewal. The draws of the difference between two reads of the probe go on from theirs."""

    def since(self, i, t, t0):
        v = []
        for a, state in self.arrays:
            rr = np.random.default_rng()
            rr.bit_generator.state = state
            for _ in range(2 * i):                                                                   # the draws of the renewals before
                rr.standard_normal((2,) + a["gp"].shape)
            y = []
            for age in (t, t0):
                gp, gn, n = self.dev.drifted(a["gp"], a["nup"], age), self.dev.drifted(a["gn"], a["nun"], age), rr.standard_normal((2,) + a["gp"].shape)
                z = self.p @ (self.dev.read(a["gp"], gp, age, n[0]) - self.dev.read(a["gn"], gn, age, n[1]))
                y.append(z[self.C:] - self.lam * z[:self.C].reshape(-1, self.m).sum(axis=1))
            v.append(((y[0] - y[1]) ** 2).mean())
        return float(np.mean(v))

    def mean_square(self, X, t, d2):
        self.d2 = np.full(len(self.ages), d2)
        return self.variance(X, self.ages.index(t), True) if self.net == "resnet" else e18.Law.variance(self, X, self.ages.index(t), e184.O)


class LawR(Since, e1710.Law):
    net = "resnet"


class LawV(Since, e1710.Law):
    net = "vit"


class Side:
    """What differs between the two networks: chips, inputs, arrays, earlier records."""

    def __init__(self, net, e, D, blocks, ids, plan, laws, run17):
        self.net, self.e, self.D, self.blocks, self.ids, self.laws, self.run17 = net, e, D, blocks, ids, laws, run17
        self.e17c, self.e15, self.e14 = plan
        self.chips = [e.first_chip + d for d in range(e.chips_resnet)] if net == "resnet" else list(range(e.chips_vit))
        self.o = band.OFFSETS.index("p1") if net == "resnet" else e184.O

    def file(self, c):
        if self.net == "vit":
            return ROOT / E18_RUN, f"use_{c}", c
        return ROOT / (E172_RUN if c < 16 else E176_RUN), f"chip_{c}", (c - 8) % 8

    def passes(self, c, i, r):
        """Codes of the inputs of the tiles at the renewal and at every position after it, and the predictions."""
        D, e15 = self.D, self.e15
        if self.net == "resnet":
            store, use = D.images["use"]
            ps = e17.positions(D, self.blocks, (E2.seed_base, 4, c), (e15.n_learn + e15.n_test, 1), len(store))
            pu, chip, run = e17.positions(D, self.blocks, (E2.seed_base, 7, c), e15.eval_runs, len(use)), e17.Chip(D, MODELS[D.e14.model], (self.e17c.seed_base, 9, 1, c)), e17.run_images
        else:
            store, use = D.images["use_store"], D.images["use"]
            ps, pu = (e18.positions(D, self.blocks, (k, 1, c), plan, n) for k, plan, n in ((4, (e15.n_learn + e15.n_test, 1), len(store)), (7, e15.eval_runs, len(use))))
            chip, run = e18.Chip(D, MODELS[C18.model], (C18.seed_base, 9, 1, c)), e18.run_images
        chip.at(r, 1 + 2 * i)
        gain = chip.gains("probe")
        some = [self.blocks[b] for b in self.ids]
        Xs, out, pred = run(D, store, some, [ps[b] for b in self.ids], chip, gain)[0], [], []
        for p in POSITIONS:
            chip.at(r * p, 2 + 2 * i)
            x, y = run(D, use, some, [pu[b] for b in self.ids], chip, gain)
            out.append(x)
            pred.append(y)
        return chip, Xs, out, np.stack(pred)

    def array(self, b, c, chip):
        e14, e15 = self.e14, self.e15
        if self.net == "resnet":
            Wb, Xd = band.tile(b, self.blocks, self.run17, e15, e14)
            A, seed = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([self.e17c.seed_base, 1, 1, b, c])), self.e17c.seed_base
        else:
            A, seed = e18.Array(chip, self.blocks[b], e15, e14, E9Config(), np.random.SeedSequence([C18.seed_base, 8, 1, b, c, 0])), C18.seed_base
        return A, e142m.sites(b, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))

    def seed(self, b, c, i):
        return np.random.SeedSequence([self.e17c.seed_base, 2, 1, b, c, i] if self.net == "resnet" else [C18.seed_base, 8, 1, b, c, 1 + i])

    def renew(self, A, r, i, Xs):
        n = self.e15.n_learn
        if self.net == "resnet":
            return e17.renewal(A, r, Xs[:n], Xs[n:], E2.corr)
        A.state(1 + 2 * i)
        return A.renew_timed(r, None, Xs[n:], C18.corr)

    def law(self, b):
        D, blk, e14, e15 = self.D, self.blocks[b], self.e14, self.e15
        W = D.V[blk[0]][blk[1]:blk[1] + 128, blk[2]:blk[2] + blk[3]].astype(np.float64)
        if self.net == "resnet":
            A = e17.Array(W, np.load(self.run17 / "partial" / "design.npz")[f"use{b}"] / 255.0, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([0]))
            return LawR(W, A.p, A.q, self.laws, AGES, E2.law_draws, e14, e15, E9Config(), (E2.seed_base, 5, b))
        p, q = D.probe[blk[0]][blk[1]:blk[1] + 128], float(D.q[blk[0]][blk[1] // 128, blk[2]])
        return LawV(W, p, q, self.laws, AGES, C18.law_draws, e14, e15, E9Config(), (C18.seed_base, 5, b))

    def full(self):
        return 255.0 if self.net == "resnet" else 127.0


def law_job(net, b, renewals):
    """Mean square of the difference of two reads of the probe, one at a renewal and one at every position after it."""
    L = _S[net].law(b)
    return {"d2": np.array([[L.since(RENEWALS.index(r), r * p, r) for p in POSITIONS] for r in renewals])}


def chip_job(net, c, r, renewals, run_dir):
    """For every tile of a chip and every position after the renewal r: window sums over the width of t0, healthy and with every fault; mean squares of the test
    inputs of the renewal; factor of the law at the age in use and at the end of the interval."""
    S, i, out = _S[net], RENEWALS.index(r), {}
    e15, w = S.e15, S.e15.window
    chip, Xs, Xu, out["pred"] = S.passes(c, i, r)
    src, name, d = S.file(c)
    first = np.load(src / "partial" / f"{name}.npz")
    for j, b in enumerate(S.ids):
        A, fp = S.array(b, c, chip)
        ms0 = np.load(src / "records" / f"{'use' if net == 'vit' else 'tile'}_{b}.npz")["ms"][S.o, 0, d]
        s0, L, d2, X = band.shrunk(ms0), S.law(b), np.load(run_dir / "records" / f"law_{net}_{b}.npz")["d2"][renewals.index(r)], Xs[j] / S.full()
        v0 = L.mean_square(first[f"store_0_{b}"] / S.full(), 1.0, np.load(run_dir / "records" / f"law_{net}_{b}.npz")["d2"][0, 0])
        A.rng = np.random.default_rng(S.seed(b, c, i))
        k = S.renew(A, r, i, X)
        state = A.rng.bit_generator.state
        H, F = np.zeros((len(POSITIONS), math.prod(e15.eval_runs) // w, A.K, 2), np.float32), np.zeros((len(POSITIONS), math.prod(e15.eval_runs) // w, len(FAULTS), 2), np.float32)
        for pi, p in enumerate(POSITIONS):
            A.rng.bit_generator.state = state
            if net == "vit":
                A.state(2 + 2 * i)
            R, x = A.read(r * p), Xu[pi][j] / S.full()
            cs, s, cd, ck, _ = A.healthy(x, R, False)
            stat = (lambda *a: A.statistics(*a)[band.OI[S.o] if net == "resnet" else S.o])  # noqa: E731,B023
            H[pi] = e17.three(stat(x, cs, s, k, slice(None)) / s0, w)[..., :2]
            for fi, f in enumerate(FAULTS):
                X_, cg, sg = A.group(x, R, f, fp, cd, ck, None)
                F[pi, :, fi] = e17.three(stat(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1)) / s0[fp["g"]], w)[:, 0, :2]
        out.update({f"healthy_{b}": H, f"faulty_{b}": F, f"ms_{b}": k["all"][band.OI[S.o] if net == "resnet" else S.o], f"ms0_{b}": ms0, f"group_{b}": fp["g"],
                    f"rho_{b}": np.array([math.sqrt(L.mean_square(X, r * p, d2[pi]) / v0) for pi, p in enumerate(POSITIONS)])})
    return out


def worker(arg):
    kind, name, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / "records" / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = law_job(*arg[2:-1]) if kind == "law" else chip_job(*arg[2:])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, S, e, renewals, J, log):
    rows, V = {k: [] for k in ("rates", "interval", "kept", "detection", "nine", "accuracy", "widths")}, {}
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    verdict = lambda v: "kept" if v[2] <= e.level_kept else "exceeded" if v[1] > e.level_kept else "open"  # noqa: E731
    for net, s in S.items():
        if net == "resnet":
            ui, ai = e17.NAMES.index("p1_shrunk"), e1710.AI
            Ts = {n: e17.Tables(s.run17, dataclasses.replace(s.e17c, n_boot=e.n_boot, alpha_pair=a), s.e15, {"dev": J["blocks"]["dev"], "use": s.blocks}, J["tiles"], J["checks"]) for n, a in SHARES.items()}
            for T in Ts.values():
                T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
            T, limits = Ts["full"], {n: x.limits(ai, ui, "stage") for n, x in Ts.items()}
            y = band._D.T["y"][band._D.images["use"][1]]
        else:
            T = e184.Tables(s.D, s.D.tiles()[0], s.blocks, e, s.e14)
            limits, y = {n: T.limits_at(a) for n, a in SHARES.items()}, s.D.y[s.D.images["use"]]
        if len(s.ids) < len(s.blocks):                                                                # some tiles only
            T.su, T.tile_w, limits = T.su[s.ids], T.tile_w[s.ids], {n: v[:, s.ids] for n, v in limits.items()}
            T.Wu = e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
            keep = [i for i, k in enumerate(T.stages) if k in set(T.su)]
            T.stages, T.stage_w = [T.stages[i] for i in keep], T.stage_w[keep] / T.stage_w[keep].sum()
        for r in renewals:
            Z = [np.load(run_dir / "records" / f"{net}_{c}_{r:g}.npz") for c in s.chips]
            for pi, p in enumerate(POSITIONS):
                right = np.array([(z["pred"][pi] == y).mean() for z in Z])
                rows["accuracy"].append({"network": net, "renewal": r, "t_rel": r * p, "accuracy": float(right.mean()), "lowest_chip": float(right.min()), "highest_chip": float(right.max())})
                rho = {b: np.array([z[f"rho_{b}"] for z in Z]) for b in s.ids}                        # chips x positions
                med = {b: 1.0 / np.stack([e177.inverse("median", z[f"ms_{b}"][None], z[f"ms0_{b}"][None], None)[0] for z in Z]) for b in s.ids}
                for width in WIDTHS:
                    H, F = [], []
                    for b in s.ids:
                        g = np.array([int(z[f"group_{b}"]) for z in Z])
                        q = 1.0 / (med[b] if width == "median" else np.repeat(rho[b][:, [pi if width == "law" else len(POSITIONS) - 1]], med[b].shape[1], axis=1))
                        h, f = np.stack([z[f"healthy_{b}"][pi] for z in Z]), np.stack([z[f"faulty_{b}"][pi] for z in Z])
                        H.append(e1710.scaled(h, np.broadcast_to(q[:, None], h.shape[:-1])))
                        F.append(e1710.scaled(f, np.broadcast_to(q[np.arange(len(q)), g][:, None, None], f.shape[:-1])))
                    e1710.evaluate(T, limits, H, F, e, lambda n, k, v, col: put(n, {"network": net, **k}, v, col), {"width": width, "renewal": r, "t_rel": r * p}, V)
                    w = np.array([(1.0 / q_).mean() for q_ in [1.0 / med[b] if width == "median" else 1.0 / rho[b][:, [pi if width == "law" else -1]] for b in s.ids]])
                    rows["widths"].append({"network": net, "width": width, "renewal": r, "t_rel": r * p, "width_over_t0": float(np.average(w, weights=T.tile_w))})
            for width in WIDTHS:
                for lim in (*SHARES, "matched"):
                    for what in ("rate", "nine"):
                        if (width, r, r * POSITIONS[0], lim, what) not in V:
                            continue
                        v = np.stack([V[width, r, r * p, lim, what] for p in POSITIONS])
                        key = {"network": net, "width": width, "limits": lim, "renewal": r, "quantity": {"rate": "healthy windows", "nine": "nine faults"}[what]}
                        V[net, width, lim, r, what] = v
                        put("interval", {**key, "value": "mean over the interval"}, np.array(WEIGHTS) @ v, "estimate")
                        put("interval", {**key, "value": "just after the renewal minus just before the next"}, v[0] - v[-1], "estimate")
        for width in WIDTHS:
            for lim in SHARES:
                x = np.concatenate([V[net, width, lim, r, "rate"] for r in renewals])
                at = [(r, r * p) for r in renewals for p in POSITIONS]
                each = [verdict(e17.interval(v, e.level)) for v in x]
                V[net, width, lim, "largest"] = x.max(axis=0)
                a, lo, hi = e17.interval(x.max(axis=0), e.level)
                m = np.stack([np.array(WEIGHTS) @ V[net, width, lim, r, "rate"] for r in renewals])
                rows["kept"].append({"network": net, "width": width, "limits": lim, "ages": len(at), "largest_rate": a, "lo": lo, "hi": hi, "at_renewal": at[int(x[:, 0].argmax())][0], "at_t_rel": at[int(x[:, 0].argmax())][1],
                                     "largest_mean_over_an_interval": float(m[:, 0].max()), "every_age": "exceeded" if "exceeded" in each else "open" if "open" in each else "kept"})
        for k in [k for k in V if k[0] in WIDTHS]:
            V.pop(k)
        log.info("tables: %s", net)
    late = [r for r in LATE if r in renewals]
    d = lambda net, lim, what: np.mean([V[net, MAIN, lim, r, what][0] - V[net, MAIN, lim, r, what][-1] for r in late], axis=0)  # noqa: E731
    claims = [(f"{net}: largest rate of healthy windows over all ages, {MAIN}, limits quarter, minus {e.level_kept:g}", V[net, MAIN, "quarter", "largest"] - e.level_kept) for net in S]
    claims += [(f"{net}: healthy windows, {MAIN}, limits full, just after a renewal minus just before the next, mean of the renewals from {late[0]:g} t0 on", d(net, "full", "rate")) for net in S]
    claims += [(f"{net}: nine faults at 1 % of the healthy windows, {MAIN}, the same", d(net, "matched", "nine")) for net in S]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.14")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, renewals, run17 = E1714Config(), RENEWALS, ROOT / E17_RUN
    plan = e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e, renewals = dataclasses.replace(e, chips_resnet=1, chips_vit=1, n_boot=100), (1.0, 5e3, 5e4)
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN)]
    own = [f"E17.14/{n}" for n in ("E17_14_between_renewals.py", "E17_14_config.py", "E17_14_protocol.md", "independent/e1714_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E17.10/E17_10_renewal_interval.py", "E17.10/E17_10_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
                                        "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E18.4/E18_4_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")) + [r / "config.json" for r in runs] + [run17 / "limits.csv"] + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E17.14: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    P = json.loads(json.dumps({"e17_14": dataclasses.asdict(e), "e17_2": dataclasses.asdict(E2), "e18": dataclasses.asdict(C18), "runs": [E17_RUN, E172_RUN, E176_RUN, E18_RUN], "renewals": renewals, "positions": POSITIONS, "weights": WEIGHTS, "widths": WIDTHS,
                               "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, P, h0, e, f"{len(renewals)} renewals, {len(POSITIONS)} positions, {e.chips_resnet} and {e.chips_vit} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), AGES)
    laws = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    band._D = e17.Design(e17c, e14, e15)
    e18._LIB = e18.compiled()
    e18._D = e18.Design(C18, e14, e15)
    use = {"resnet": [tuple(b) for b in J["blocks"]["use"]], "vit": e18._D.tiles()[1]}
    for net, D in (("resnet", band._D), ("vit", e18._D)):
        kind = [b[0].split(".")[0] if net == "resnet" else e18.kind_of(b[0]) for b in use[net]]
        ids = [i for i, k in enumerate(kind) if not args.smoke or kind[:i].count(k) < 2]
        _S[net] = Side(net, e, D, use[net], ids, plan, laws, run17)
    log.info("networks and laws ready: %s tiles (%.0f s)", " and ".join(str(len(s.ids)) for s in _S.values()), time.perf_counter() - t0)
    pooled([("law", f"law_{net}_{b}", net, b, renewals, run_dir) for net, s in _S.items() for b in s.ids], e, log, t0, worker)
    pooled([("chip", f"{net}_{c}_{r:g}", net, c, r, renewals, run_dir) for net, s in _S.items() for c in s.chips for r in renewals], e, log, t0, worker)
    # against the earlier runs: the end of the interval of their renewals, and t0
    for net, s in _S.items():
        diff, lawd, n, other = 0.0, 0.0, 0, 0
        for c in s.chips:
            src, name, d = s.file(c)
            for r in renewals:
                i = RENEWALS.index(r)
                if i > 3:
                    continue
                z, pi = np.load(run_dir / "records" / f"{net}_{c}_{r:g}.npz"), 0 if i == 0 else len(POSITIONS) - 1
                for b in s.ids:
                    old = np.load(src / "records" / f"{'use' if net == 'vit' else 'tile'}_{b}.npz")
                    x = float(np.abs(z[f"healthy_{b}"][pi] - old["healthy"][s.o, i, d][..., :2]).max())
                    n, other = n + 1, other + (x > 0)
                    if c < 16:                                                                        # chip 16 had other sums of the same products (E17.10)
                        diff = max(diff, x, float(np.abs(z[f"faulty_{b}"][pi] - old["faulty"][s.o, i, d][..., :2]).max()))
                    was = old["rho"][s.o, i, d] if net == "vit" else old["rho"][s.o, 1, i, d]
                    lawd = max(lawd, abs(float(z[f"rho_{b}"][pi] / was) - 1.0))
        log.info("R0: %s: windows at the end of the intervals of E17.2, E17.6 and E18 and at t0: largest difference %.1e on the chips below 16; %d of %d records differ; factor of the law by at most %.1e", net, diff, other, n, lawd)
    rows = tables(run_dir, _S, e, renewals, J, log)
    net, c, r = "vit", 0, renewals[-1]
    a, old = chip_job(net, c, r, renewals, run_dir), np.load(run_dir / "records" / f"{net}_{c}_{r:g}.npz")
    log.info("R2: one chip and renewal of the transformer computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in a.items()))
    for x in [x for x in rows["rates"] if x["part"] == "network" and x["width"] == MAIN] + [x for x in rows["nine"] if x["width"] == MAIN] + rows["kept"] + rows["accuracy"] + rows["primary"]:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in x.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
