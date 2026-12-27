#!/usr/bin/env python3
"""E18.1: accuracy that single faults cost in the vision transformer of E18, and the share of them that the check reports.

Run from the project root:

    python experiments/E18.1/E18_1_fault_cost.py              (full run)
    python experiments/E18.1/E18_1_fault_cost.py --smoke      (pipeline check: few tiles and images)
    python experiments/E18.1/E18_1_fault_cost.py --resume results/E18.1/<runstamp>

Protocol: experiments/E18.1/E18_1_protocol.md. Outputs per run: results/E18.1/<runstamp>/{config.json, coverage.csv, rest.csv, faults.csv, kinds.csv,
cases.csv, accuracy.csv, primary.csv, partial/*.npz}, logs/E18.1/E18.1_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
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
from scipy.stats import binom  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, pooled, start  # noqa: E402
from E15_config import FAULTS as ALL_FAULTS, E15Config  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E18_config import SHARES, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E18_1_config import E18_RUN, LIMITS, MAIN, RULES, SPANS, E181Config  # noqa: E402

EXP = "E18.1"
FI = e18.NINE
FAULTS = tuple(ALL_FAULTS[i] for i in FI)
NULL = "adc_0_1"                                         # bit 0 stuck at 1: one step in about half of the codes of a column, the floor of the losses
CASES = FAULTS + (NULL,)
_D = None


# ---------------------------------------------------------------------------
# the running network with one fault
# ---------------------------------------------------------------------------

def site(bi, c, e2, m):
    """Site of the faults of tile bi on chip c, that of E18."""
    return e142m.sites(bi, c, 128, 128 // m, m, dataclasses.replace(E151Config(), seed_base=e2.seed_base), dataclasses.replace(E142Config(), seed_base=e2.seed_base))


def batch_job(look, c, k, cases, use, e, e2):
    """Classes given to one batch of images without a fault and with every case (tile, fault) of the list, one at a time, and by how much the score of the
    right class is above the best of the others."""
    D, W, dev, ti = _D, _D.W, MODELS[e2.model], e2.t.index(e.t)
    idx = (D.images["use"] if look == "use" else further(D, e))[k * e.batch:(k + 1) * e.batch]
    chip = e18.Chip(D, dev, (e2.seed_base, 9, 1, c))
    chip.at(max(e.t / 2.0, 1.0), 1 + 2 * ti)
    gain = chip.gains("probe")
    chip.at(e.t, 2 + 2 * ti)
    names, inp, keep = {use[b][0] for b, _ in cases}, {}, []

    def lay(name, v, change=None):
        if change is None and name in names:
            inp[name] = v
        y = chip.product(name, v, gain)
        if change is not None and change[0] == name:
            y[..., change[1]] += change[2]
        return y

    x, y = D.x(idx), D.y[idx]
    free = e18.run_network(x, W, lay, None, keep)
    out, same, layers, n = np.zeros((len(cases), *free.shape), np.float32), True, list(dict.fromkeys(use[b][0] for b, _ in cases)), 10 * c + k
    inside = [i for i, (b, _) in enumerate(cases) if use[b][0] == layers[n % len(layers)]]                              # another matrix in every batch
    twice = inside[n % len(inside)]
    for i, (b, f) in enumerate(cases):
        name, r0, c0, _ = use[b]
        fp, v = site(b, c, e2, D.e14.m), inp[name]
        j, q = c0 + fp["g"] * D.e14.m + fp["j1"], D.q[name][r0 // 128, c0]
        code = lambda M: column(v, D.aq[name], M, r0, q)  # noqa: E731,B023
        old = code(chip.M[name][r0:r0 + 128, j])
        if CASES[f] == "data_line_open":                                                            # the devices of one polarity no longer count
            g, nu = chip.state[name][1 - fp["pol"]][r0:r0 + 128, j], chip.state[name][3 - fp["pol"]][r0:r0 + 128, j]
            other = dev.read(g, dev.drifted(g, nu, e.t), e.t, chip.noise(name, 2 + 2 * ti)[1 - fp["pol"], r0:r0 + 128, j])
            now = code((-other if fp["pol"] == 0 else other).astype(np.float32))
        else:
            now = e141.stuck_code(old, *map(int, CASES[f].split("_")[1:]))
        change = name, j, ((now - old) * float(q) * gain[name] * D.aq[name] * D.scale[name] / (1.0 - D.e14.g_min)).astype(np.float32)
        first = int(name.split(".")[1])
        out[i] = e18.run_network(keep[first], W, lambda n, u: lay(n, u, change), first)  # noqa: B023
        if i == twice:
            same = np.array_equal(e18.run_network(x, W, lambda n, u: lay(n, u, change)), out[i])  # noqa: B023

    def lead(z):
        right = np.arange(z.shape[-1]) == y[:, None]
        return (z[..., right].reshape(z.shape[:-1]) - np.where(right, -np.inf, z).max(axis=-1)).astype(np.float16)

    return {"cases": np.array(cases, np.int16), "ref": free.argmax(axis=-1).astype(np.int16), "pred": out.argmax(axis=-1).astype(np.int16), "ref_lead": lead(free), "pred_lead": lead(out),
            "label": y.astype(np.int16), "whole": np.array([twice, same], np.int32)}


def column(v, a, M, r0, q):
    """Codes of one column of a tile whose first row is r0."""
    x, code = np.ascontiguousarray(v[..., r0:r0 + 128].reshape(-1, 128)), np.empty((v.shape[0] * v.shape[1], 1), np.float32)
    e18.product(x, a, np.ascontiguousarray(M[:, None], np.float32), np.full((1, 1), q, np.float32), np.ones(1, np.float32), code)
    return code.reshape(v.shape[:2]).astype(np.int64)


def further(D, e):
    """The next images of E18's permutation."""
    a = sum(len(v) for v in D.images.values())
    return np.random.default_rng(np.random.SeedSequence([D.e.seed_base, 0])).permutation(len(D.y))[a:a + e.n_further]


def worker(arg):
    look, c, k, cases, use, e, e2, run_dir = arg
    out = run_dir / "partial" / f"{look}_{c}_{k}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = batch_job(look, c, k, cases, use, e, e2)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def results(run_dir, look, e, n_tiles):
    """Images that a fault costs (1: right without it, wrong with it; -1: the reverse), tile x chip x fault x image, and the cases that were run."""
    n_img = e.n_first if look == "use" else e.n_further
    cost, ran = np.zeros((n_tiles, e.chips, len(CASES), n_img), np.int8), np.zeros((n_tiles, e.chips, len(CASES)), bool)
    lead, right = np.zeros((n_tiles, e.chips, len(CASES))), np.zeros((e.chips, n_img), bool)
    for c in range(e.chips):
        for k in range(n_img // e.batch):
            p = run_dir / "partial" / f"{look}_{c}_{k}.npz"
            if p.exists():
                z = np.load(p)
                b, f = z["cases"].T
                ran[b, c, f] = True
                cost[b, c, f, k * e.batch:(k + 1) * e.batch] = (z["ref"] == z["label"]).astype(np.int8) - (z["pred"] == z["label"])
                lead[b, c, f] += (z["pred_lead"].astype(float) - z["ref_lead"]).sum(axis=1) / n_img
                right[c, k * e.batch:(k + 1) * e.batch] = z["ref"] == z["label"]
    return cost, ran, lead, right


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------

def reported(run18, dev, use, e, e2, Wd, Wu):
    """Shares of the reports, (rule, limits, span) -> replicates x tiles x chips x faults, and of the healthy groups, replicates x tiles."""
    ti = e2.t.index(e.t)
    N, R = [np.load(run18 / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(dev))], [dict(np.load(run18 / "records" / f"use_{i}.npz")) for i in range(len(use))]
    kd, ku = np.array([e18.kind_of(b[0]) for b in dev]), np.array([e18.kind_of(b[0]) for b in use])
    lim = {k: e18.limits_of(N, kd, k, Wd, SHARES["full"]) for k in set(ku)}
    any_of = lambda x, n: x.reshape(len(x), -1, n, x.shape[-1]).max(axis=2)  # noqa: E731
    out, healthy = {}, {}
    for rule, centre, width in RULES:
        o, H, F = e18.CENTRES.index(centre), [], []
        for r in R:
            v = e18.inverse(width, r["ms"][o], r["rho"][o])[ti]
            g = v[np.arange(len(v)), r["group"]][:, None, None]
            H.append(r["healthy"][o, ti] * np.stack([v, v * v], axis=-1)[:, None].astype(np.float32))
            F.append((r["faulty"][o, ti][:, :, FI] * np.stack([g, g * g], axis=-1).astype(np.float32))[:e.chips])
        for span, alpha in zip(SPANS, (e.alpha_window, e.alpha_run)):
            level = lambda x, b: any_of(np.maximum(x[..., 0] / lim[ku[b]][0, o, 0], np.sqrt(x[..., 1] / lim[ku[b]][0, o, 1])), span)  # noqa: E731,B023
            hl, fl, fac = [level(x, b) for b, x in enumerate(H)], [level(x, b) for b, x in enumerate(F)], np.empty((len(Wu), len(use)))
            for k in set(ku):
                ids = np.nonzero(ku == k)[0]
                fac[:, ids] = e17.weighted_quantile(np.concatenate([hl[b].ravel() for b in ids]), np.concatenate([np.full(hl[b].size, b) for b in ids]), Wu, 1.0 - alpha)[:, None]
            for name in LIMITS:
                D, h = np.empty((len(Wu), len(use), e.chips, len(FAULTS)), np.float32), np.empty((len(Wu), len(use)))
                for b in range(len(use)):
                    L = lim[ku[b]][:, o] if name == "t0" else fac[:, [b]]
                    u, back = np.unique(L, axis=0, return_inverse=True)
                    for i, q in enumerate(u):
                        on = back.ravel() == i
                        f_, h_ = [any_of((x[..., 0] > q[0]) | (x[..., 1] > q[1]), span) if name == "t0" else v > q[0] for x, v in ((F[b], fl[b]), (H[b], hl[b]))]
                        D[on, b], h[on, b] = f_.mean(axis=1), h_.mean()
                out[rule, name, span], healthy[rule, name, span] = D, h
    return out, healthy


def by_loss(c1, lead, e):
    """Cases that take the second look by what they cost in the first one."""
    return (c1.sum(axis=3) >= e.second_look * e.n_first - 1e-9) | (lead < e.lead)


def by_chance(gross, n, lost):
    """Probability that a fault without any cost loses more than n images if it changes `gross` of them, each to the wrong side with the share of the chip."""
    return binom.sf((gross + n) // 2, gross, lost[None, :, None])


def tables(run_dir, run18, dev, use, e, e2):
    ku, nf = np.array([e18.kind_of(b[0]) for b in use]), len(FAULTS)
    Wd, Wu = e17.resamples(np.array([e18.kind_of(b[0]) for b in dev]), e.n_boot, [e.seed_base, 11, 0]), e17.resamples(ku, e.n_boot, [e.seed_base, 11, 1])
    S, healthy = reported(run18, dev, use, e, e2, Wd, Wu)
    c1, seen, lead, right1 = results(run_dir, "use", e, len(use))
    c2, ran, _, right2 = results(run_dir, "further", e, len(use))
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 12]))
    M1, M2 = [np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), e.n_boot)]).astype(np.float32) for n in (e.n_first, e.n_further)]

    def put(name, v):
        """Value and interval; a replicate without a case of the set is left out, and too many of them leave the interval open."""
        ok = np.isfinite(v)
        return dict(zip((name, "lo", "hi"), e17.interval(v[ok], e.level) if ok[0] and ok.mean() > 0.95 else (float(v[0]) if ok[0] else "", "", ""))) | {"undefined": int((~ok[1:]).sum())}

    # losses in the first look, which every case took, and in the second one
    l1, l2 = [(c.astype(np.float32) @ M.T / M.sum(axis=1)).transpose(3, 0, 1, 2) for c, M in ((c1, M1), (c2, M2))]
    gross, net = np.abs(c2).sum(axis=3), c2.sum(axis=3)
    se = np.sqrt(np.maximum(gross - net ** 2 / e.n_further, 0.0)) / e.n_further
    harm = {h: ran & (net > h * e.n_further + 1e-9) for h in (e.harm, *e.harm_other)}
    fl = np.where((ran & (np.arange(len(CASES)) == nf))[..., None], c2, 0)
    up, down = (fl > 0).sum(axis=(0, 2, 3)), (fl < 0).sum(axis=(0, 2, 3))                                    # images that the floor turns to the wrong and to the right side, per chip
    offset = 100.0 * (up - down) / e.n_further / np.maximum((ran[..., nf]).sum(axis=0), 1)
    sure, chance = ran & (l2[0] - 1.96 * se > e.harm_sure), np.where(ran, by_chance(gross, round(e.harm * e.n_further), up / np.maximum(up + down, 1)), 0.0)
    chosen = by_loss(c1, lead, e)
    w = Wu[:, :, None, None].astype(float)

    def mean(v, mask):
        a, b = (v * w * mask).sum(axis=(1, 2, 3)), (w * mask).sum(axis=(1, 2, 3))
        return np.divide(a, b, out=np.full(len(Wu), np.nan), where=b > 0)

    bad, cov, rest, V = (harm[e.harm] & chosen)[..., :nf], [], [], {}
    sets = {"harmful": bad, "other": ~bad, "all": np.ones_like(bad), **{f"harmful_{100 * h:g}": (harm[h] & chosen)[..., :nf] for h in e.harm_other}, "harmful_sure": (sure & chosen)[..., :nf],
            "harmful_with_hidden": harm[e.harm][..., :nf], "harmful_drawn_again": ((ran & chosen)[None] & (l2 > e.harm + 1e-6))[..., :nf]}
    for (rule, name, span), D in S.items():
        key = {"rule": rule, "limits": name, "inferences": 100 * span}
        for s, mask in sets.items():
            V[rule, name, span, s] = mean(D, mask)
            cov.append({**key, "set": s, "cases": int((mask if mask.ndim == 3 else mask[0]).sum()), **put("reported", V[rule, name, span, s])})
        cov.append({**key, "set": "healthy", "cases": "", **put("reported", (healthy[rule, name, span] * Wu).sum(axis=1) / Wu.sum(axis=1))})
        if span == SPANS[1]:
            hid = (D[0] < e.hidden) & (np.arange(e.chips) < e.full_chips)[None, :, None]
            r = ran[..., :nf] & hid
            rest.append({**key, "hidden": int(hid.sum()), "hidden_on_further_images": int(r.sum()), "harmful": int((hid & harm[e.harm][..., :nf]).sum()), "harmful_by_chance": float(chance[..., :nf][r].sum()),
                         "harmful_sure": int((hid & sure[..., :nf]).sum()), "largest_loss": 100.0 * float(l2[0][..., :nf][r].max()) if r.any() else "",
                         **put("mean_loss", 100.0 * mean(l2[..., :nf], r)), "mean_loss_of_the_floor": float(offset[:e.full_chips].mean()), **{f"left_{k}": v for k, v in put("loss", 100.0 * mean(l1[..., :nf] * (1.0 - D), np.ones_like(bad))).items()}})
    rows_f, rows_k = [], []
    for rows, parts in ((rows_f, [("fault", f, np.arange(len(CASES)) == i) for i, f in enumerate(CASES)]),
                        (rows_k, [("kind", k, (ku == k)[:, None, None] & (np.arange(len(CASES)) < nf)) for k in e18.KINDS if k in set(ku)])):
        for what, value, sel in parts:
            mask = np.broadcast_to(sel, ran.shape) & seen
            m, r = mask[..., :nf], ran & mask
            rows.append({what: value, "cases": int(mask.sum()), "on_further_images": int(r.sum()), **put("mean_loss", 100.0 * mean(l1, mask)), "mean_change_of_lead": float(mean(lead[None], mask)[0]),
                         "images_changed": float(gross[r].mean()) if r.any() else "", "harmful": int((harm[e.harm] & mask).sum()), "harmful_by_chance": float(chance[r].sum()), "harmful_sure": int((sure & mask).sum()),
                         "largest_loss": 100.0 * float(l2[0][r].max()) if r.any() else "", **{f"reported_{MAIN}_{100 * s}": float(mean(S[MAIN, "t0", s], m)[0]) if m.any() else "" for s in SPANS}})
    rows_c = [{"tile": b, "matrix": use[b][0], "chip": c, "fault": CASES[f], "loss_first": int(c1[b, c, f].sum()), "changed_first": int(np.abs(c1[b, c, f]).sum()),
               "loss_further": int(net[b, c, f]) if ran[b, c, f] else "", "changed_further": int(gross[b, c, f]) if ran[b, c, f] else "", "change_of_lead": float(lead[b, c, f]),
               **{f"{r}_{100 * s}": round(float(S[r, "t0", s][0, b, c, f]), 6) if f < nf else "" for r, _, _ in RULES for s in SPANS}} for b, c, f in np.ndindex(ran.shape) if seen[b, c, f]]
    acc = [{"chip": c, "first_images": e.n_first, "right_first": int(right1[c].sum()), "further_images": e.n_further, "right_further": int(right2[c].sum()), "floor_cases": int(ran[:, c, nf].sum()), "mean_loss_of_the_floor": float(offset[c]),
            "mean_loss_first": 100.0 * float(c1[:, c, :nf].mean())} for c in range(e.chips)]
    claims = [("P1", "harmful faults, windows of 100, limits of t0, law minus constant", V["law", "t0", 1, "harmful"] - V["constant", "t0", 1, "harmful"]),
              ("P2", "the same, matched, law minus constant", V["law", "matched", 1, "harmful"] - V["constant", "matched", 1, "harmful"]),
              ("P3", "the same, matched, median minus law", V["median", "matched", 1, "harmful"] - V["law", "matched", 1, "harmful"]),
              ("P4", "law, limits of t0, windows of 100, harmful faults minus the others", V["law", "t0", 1, "harmful"] - V["law", "t0", 1, "other"])]
    p, prim = [e17.p_value(np.round(v[np.isfinite(v)], 7)) if np.isfinite(v[0]) else 1.0 for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        prim.append({"id": pid, "claim": what, **put("estimate", v), "p_at_most": p_, "p_holm": ph})
    for name, rows in (("coverage", cov), ("rest", rest), ("faults", rows_f), ("kinds", rows_k), ("cases", rows_c), ("accuracy", acc), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return cov, rest, rows_f, rows_k, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    ap.add_argument("--e18", default=E18_RUN, help="run of E18; another one only with --smoke")
    args = ap.parse_args()
    run18 = ROOT / args.e18
    e, e15, e14 = E181Config(), E15Config(), E14Config()
    p18 = json.loads((run18 / "config.json").read_text(encoding="utf-8"))["plan"]["e18"]
    e2 = E18Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in p18.items()})
    if args.smoke:
        e = dataclasses.replace(e, chips=2, full_chips=1, n_first=100, n_further=100, second_look=0.02, harm=0.02, harm_other=(0.01, 0.04), harm_sure=0.01, n_boot=200)
    elif args.e18 != E18_RUN:
        print("E18.1: another run of E18 only with --smoke", file=sys.stderr)
        return 1
    own = [f"E18.1/{n}" for n in ("E18_1_fault_cost.py", "E18_1_config.py", "E18_1_protocol.md", "independent/e181_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E18/E18_second_network.py", "E18/E18_config.py", "E17.2/E17_2_band_width.py", "E17.7/E17_7_tile_median.py", "E14.4/E14_4_costly_faults.py",
                                        "E18/E18_layer.c")) + [run18 / "config.json", run18 / "partial" / "design.npz"] + sorted((run18 / "records").glob("*.npz")) + [e18.DATA / n for n in e18.SHA256])
    if None in h0.values() and not args.smoke:
        print("E18.1: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e181": dataclasses.asdict(e), "e18": p18, "rules": RULES, "faults": FAULTS, "run": args.e18, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(FAULTS)} faults, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    _D = e18._D = D = e18.Design(e2, e14, e15)
    dev, use = D.tiles()
    ti = e2.t.index(e.t)
    every = [[(b, f) for b in range(len(use)) for f in range(len(CASES) if c == 0 or b % e.floor_every == 0 else len(FAULTS))] for c in range(e.chips)]
    pooled([("use", c, k, every[c], use, e, e2, run_dir) for k in range(e.n_first // e.batch) for c in range(e.chips)], e, log, t0, worker)
    c1, seen, lead, _ = results(run_dir, "use", e, len(use))
    ref = [np.concatenate([np.load(run_dir / "partial" / f"use_{c}_{k}.npz")["ref"] for k in range(e.n_first // e.batch)]) for c in range(e.chips)]
    log.info("R0: classes without a fault that differ from those of E18: %d of %d", sum(int((r != np.load(run18 / "partial" / f"use_{c}.npz")[f"pred_{ti}"][:e.n_first]).sum()) for c, r in enumerate(ref)), e.n_first * e.chips)
    ones = [np.ones((1, len(v)), np.int64) for v in (dev, use)]
    S, _ = reported(run18, dev, use, e, e2, *ones)
    loses, floor = by_loss(c1, lead, e), seen & (np.arange(len(CASES)) == len(FAULTS))
    hid = np.concatenate([np.any([S[MAIN, lim, 10][0] < e.hidden for lim in LIMITS], axis=0), np.zeros((len(use), e.chips, 1), bool)], axis=2)
    log.info("second look: %d faults by their loss or lead, %d hidden ones on the first %d chips (%d on all), %d together of %d, and %d with bit 0", (loses & ~floor).sum(), hid[:, :e.full_chips].sum(), e.full_chips,
             hid.sum(), ((loses | hid & (np.arange(e.chips) < e.full_chips)[None, :, None]) & ~floor).sum(), (seen & ~floor).sum(), floor.sum())
    hid[:, e.full_chips:] = False
    again = {c: [(int(b), int(f)) for b, f in zip(*np.nonzero((loses | hid | floor)[:, c]))] for c in range(e.chips)}
    pooled([("further", c, k, again[c], use, e, e2, run_dir) for k in range(e.n_further // e.batch) for c in range(e.chips) if again[c]], e, log, t0, worker)
    same = [bool(np.load(p)["whole"][1]) for p in sorted((run_dir / "partial").glob("*_*_*.npz"))]
    log.info("R1: one case of every batch as a whole pass, the same scores: %d of %d", sum(same), len(same))
    a, b = batch_job("use", 0, 0, every[0], use, e, e2), np.load(run_dir / "partial" / "use_0_0.npz")
    log.info("R2: first batch computed again, every record equal: %s", all(np.array_equal(v, b[k]) for k, v in a.items()))
    cov, rest, rows_f, rows_k, prim = tables(run_dir, run18, dev, use, e, e2)
    for r in [r for r in cov if r["set"] in ("healthy", "harmful", "other")] + rest + rows_f + rows_k + prim:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
