#!/usr/bin/env python3
"""E18.2: the inputs of the ResNet-18 with random signs and those of the transformer without their signs, beside both as they are. What is left of the
mean of the residual, and does a width kept from t0 report too much or too little?

Run from the project root:

    python experiments/E18.2/E18_2_input_signs.py              (full run)
    python experiments/E18.2/E18_2_input_signs.py --smoke      (pipeline check: few tiles, two chips, other seeds)
    python experiments/E18.2/E18_2_input_signs.py --resume results/E18.2/<runstamp>

Protocol: experiments/E18.2/E18_2_protocol.md. Outputs per run: results/E18.2/<runstamp>/{config.json, parts.csv, rates.csv, detection.csv, shifts.csv,
primary.csv, records/*.npz}, logs/E18.2/E18.2_<runstamp>.log.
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
import E17_2_band_width as band  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E18_2_config import ARMS, E172_RUN, E17_RUN, E18_RUN, RULES, E182Config  # noqa: E402

EXP = "E18.2"
NETWORKS = ("resnet", "vit")
_J = _LAW = None


class Array(e17.Array):
    """E17's array with the converter range and the mean input of design inputs that may have a sign, and the centres of E18."""
    statistics, renew = e18.Array.statistics, e18.Array.renew

    def __init__(self, Wb, X, dev, e15, e14, e9, seq):
        super().__init__(Wb, np.ones((1, len(Wb))), dev, e15, e14, e9, seq)
        T_, v = np.concatenate([Wb * (1.0 - e14.g_min), self.U], axis=1), X.mean(axis=0)
        self.q, v = e15.fs_margin * float(np.abs(X @ T_).max()) / 2 ** (e15.adc_bits_data - 1), v / np.abs(v).max()
        self.p = np.rint(127.0 * v * min(1.0, e15.probe_range * self.q * 2 ** (e15.adc_bits_data - 1) / float(np.abs(v @ T_).max()))) / 127.0


def tiles(e15, e14):
    """Per network the stored values of the evaluated tiles, the part of the network that shares limits, and where the input codes are."""
    W, _, _ = net14.load_inputs("hwa")
    V = {n: net14.as_matrix(W[sp[0]]).astype(np.float64) for n, sp in net14.layer_specs(W).items()}
    use = json.loads((ROOT / E17_RUN / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]
    out = {"resnet": {"W": [np.clip(V[n] / net14.mapping_scale(V[n]), -1.0, 1.0)[r:r + 128, c:c + k] for n, r, c, k in use], "part": [b[0].split(".")[0] for b in use],
                      "file": E172_RUN + "/partial/chip_{}.npz", "first": 8, "full": 255.0}}
    e18._LIB = e18.compiled()
    D = e18.Design(E18Config(), e14, e15)
    use = D.tiles()[1]
    out["vit"] = {"W": [D.V[n][r:r + 128, c:c + k] for n, r, c, k in use], "part": [e18.kind_of(b[0]) for b in use], "file": E18_RUN + "/partial/use_{}.npz", "first": 0, "full": 127.0}
    return out


def codes_of(net, bi, c, ages):
    """Stored inputs and inputs in use of a tile of a network on its chip number c, per age; the tiles are counted round where the other network has more."""
    J = _J[net]
    P, b = np.load(ROOT / J["file"].format(J["first"] + c)), bi % len(J["W"])
    return [[P[f"{part}_{ti}_{b}"] / J["full"] for part in ("store", "use")] for ti in range(ages)]


def changed(x, how, seq, last):
    if how == "random signs":
        return x * np.random.default_rng(np.random.SeedSequence([*seq, *last])).choice((-1.0, 1.0), x.shape)
    if how == "one sign per row":
        return x * np.random.default_rng(np.random.SeedSequence([*seq[:3], 99])).choice((-1.0, 1.0), x.shape[1])                       # of the tile, the same on every chip
    return {"as they are": x, "magnitudes": np.abs(x), "positive parts": np.maximum(x, 0.0)}[how]


def job(arg):
    """The arms of a network for one tile on every chip."""
    net, bi, e, e15, e14, run_dir = arg
    out = run_dir / "records" / f"{net}_{bi}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, J, ni = time.perf_counter(), _J[net], NETWORKS.index(net)
    Wb, K, w, nw = J["W"][bi], J["W"][bi].shape[1] // e14.m, e15.window, math.prod(e15.eval_runs) // e15.window
    how, laws, design = [a[2:] for a in ARMS if a[1] == net], {}, {}
    n, o2 = (len(how), 2, len(e.t), e.chips), (len(how), len(e.t), e.chips)
    keep = {"healthy": np.zeros(n + (nw, K, 2), np.float32), "faulty": np.zeros(n + (nw, len(FAULTS), 2), np.float32), "rho": np.ones(n), "s0": np.zeros((len(how), 2, e.chips, K)), "square": np.zeros(n), "mean": np.zeros(n),
            "codes": np.zeros(o2), "shift": np.zeros(o2 + (len(FAULTS), 2)), "group": np.zeros(e.chips, np.int32), "step": np.zeros(len(how))}
    seeds = [dataclasses.replace(c(), seed_base=e.seed_base) for c in (E151Config, E142Config)]
    for c in range(e.chips):
        fp = e142m.sites(bi, c, 128, K, e14.m, *seeds)
        keep["group"][c] = g = fp["g"]
        for ai, (source, h) in enumerate(how):
            X = [[changed(x, h, (e.seed_base, 2, bi, c), (ti, i)) for i, x in enumerate(v)] for ti, v in enumerate(codes_of(source, bi, c, len(e.t)))]
            if c == 0:
                design[ai] = X[0][0][:e15.n_learn]
            A = Array(Wb, design[ai], MODELS[e.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 1, ni, bi, c]))
            if c == 0:
                laws[ai], keep["step"][ai] = e18.Law(Wb, A.p, A.q, _LAW, e.t, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, ni, ai, bi)), A.q
            keep["rho"][ai, :, :, c] = laws[ai].factors([v[0] for v in X])[:2]
            for ti, t in enumerate(e.t):
                A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, ni, bi, c, ti]))
                k = A.renew_timed(max(t / 2.0, 1.0), None, X[ti][0][e15.n_learn:], e.corr)
                if ti == 0:
                    keep["s0"][ai, :, c] = band.shrunk(k["all"][:2])
                S, x, s0 = A.read(t), X[ti][1], keep["s0"][ai, :, c]
                y, s, cd, ck, _ = A.healthy(x, S, False)
                u = A.statistics(x, y, s, k, slice(None))[:2]
                keep["square"][ai, :, ti, c], keep["mean"][ai, :, ti, c] = (u * u).mean(axis=(1, 2)) / A.q ** 2, (u.mean(axis=1) ** 2).mean(axis=1) / A.q ** 2
                keep["codes"][ai, ti, c] = (cd.astype(float) ** 2).mean()
                for o in range(2):
                    keep["healthy"][ai, o, ti, c] = e17.three(u[o] / s0[o], w)[..., :2]
                for fi, f in enumerate(FAULTS):
                    x_, yg, sg = A.group(x, S, f, fp, cd, ck, None)
                    v = A.statistics(x_, yg, sg, k, slice(g, g + 1))[:2]
                    d = (v[0, :, 0] - u[0, :, g]) / (s0[0, g] * keep["rho"][ai, 0, ti, c])
                    keep["shift"][ai, ti, c, fi] = np.sqrt((d * d).mean()), abs(d.mean())
                    for o in range(2):
                        keep["faulty"][ai, o, ti, c, :, fi] = e17.three(v[o] / s0[o, g], w)[:, 0, :2]
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **keep)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def tables(run_dir, e, e14, picked):
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    parts, rates, seen, shifts, V, NINE = [], [], [], [], {}, e18.NINE
    for ni, net in enumerate(NETWORKS):
        R = [dict(np.load(run_dir / "records" / f"{net}_{i}.npz")) for i in picked[net]]
        part = np.array([_J[net]["part"][i] for i in picked[net]])
        W = e17.resamples(part, e.n_boot, [e.seed_base, 11, ni])
        mean = lambda v: (np.asarray(v) * W).sum(axis=1) / W.sum(axis=1)  # noqa: E731,B023
        for ai, (arm, *_) in enumerate([a for a in ARMS if a[1] == net]):
            for ti, t in enumerate(e.t):
                sq, mn = [np.array([r[k][ai, :, ti].mean(axis=-1) for r in R]) for k in ("square", "mean")]             # tiles x centres
                V["mean", arm, ti] = mean(np.array([(r["mean"][ai, 1, ti] / r["square"][ai, 1, ti]).mean() for r in R]))
                width = np.array([(r["s0"][ai, 0].mean(axis=-1) * r["rho"][ai, 0, ti] / r["step"][ai]).mean() for r in R])
                parts.append({"arm": arm, "t_rel": t, "residual_steps": float(np.sqrt(mean(sq[:, 1])[0])), "over_t0": float(np.sqrt(mean(sq[:, 1])[0] / mean([r["square"][ai, 1, 0].mean() for r in R])[0])),
                              **put("share_of_the_mean", V["mean", arm, ti]), "left_with_the_probe": float(mean(sq[:, 0])[0] / mean(sq[:, 1])[0]), "mean_steps": float(np.sqrt(mean(mn[:, 1])[0])),
                              "code_steps": float(np.sqrt(mean([r["codes"][ai, ti].mean() for r in R])[0])), "width_of_the_law_steps": float(mean(width)[0])})
                for fi, f in enumerate(FAULTS):
                    d = np.array([r["shift"][ai, ti, :, fi] for r in R]).reshape(-1, 2)
                    shifts.append({"arm": arm, "t_rel": t, "fault": f, "change_in_widths_median": float(np.median(d[:, 0])), "mean_change_in_widths_median": float(np.median(d[:, 1]))})
            for rule, centre, width in RULES:
                o = ("probe", "zero").index(centre)
                L = np.empty((e.n_boot + 1, len(R), 2))
                for k in set(part):
                    ids = np.nonzero(part == k)[0]
                    own = np.concatenate([np.full(R[i]["healthy"][ai, o, 0, ..., 0].size, i) for i in ids])
                    for j in range(2):
                        L[:, ids, j] = e17.weighted_quantile(np.concatenate([R[i]["healthy"][ai, o, 0, ..., j].ravel() for i in ids]), own, W, 1.0 - e.share)[:, None]
                for ti, t in enumerate(e.t):
                    v = [np.ones(e.chips) if width == "constant" else 1.0 / r["rho"][ai, o, ti] for r in R]
                    h = np.stack([e18.over(L[:, i], r["healthy"][ai, o, ti][..., 0] * q[:, None, None], r["healthy"][ai, o, ti][..., 1] * q[:, None, None] ** 2) for i, (r, q) in enumerate(zip(R, v))], axis=1)
                    V[arm, rule, ti] = mean(h)
                    rates.append({"arm": arm, "rule": rule, "t_rel": t, **put("windows_reported", V[arm, rule, ti])})
                    d = np.stack([[e18.over(L[:, i], r["faulty"][ai, o, ti][..., f, 0] * q[:, None], r["faulty"][ai, o, ti][..., f, 1] * q[:, None] ** 2) for f in range(len(FAULTS))]
                                  for i, (r, q) in enumerate(zip(R, v))], axis=-1)                                                      # faults x replicates x tiles
                    for f, v_ in [*zip(FAULTS, d), ("nine", d[NINE].mean(axis=0))]:
                        V[arm, rule, ti, f] = mean(v_)
                        seen.append({"arm": arm, "rule": rule, "t_rel": t, "fault": f, **put("found", V[arm, rule, ti, f])})
    tp, last = e.t.index(e.t_primary), len(e.t) - 1
    grown = lambda arm, rule: V[arm, rule, last] - V[arm, rule, 0]  # noqa: E731
    claims = [("P1", f"healthy windows reported with a constant width, t/t0 = {e.t[last]:g} minus t0, resnet minus resnet_signs", grown("resnet", "constant") - grown("resnet_signs", "constant")),
              ("P2", "the same, vit_magnitudes minus vit", grown("vit_magnitudes", "constant") - grown("vit", "constant")),
              ("P3", "the same, resnet_on_vit_magnitudes minus vit_magnitudes", grown("resnet_on_vit_magnitudes", "constant") - grown("vit_magnitudes", "constant")),
              ("P4", f"healthy windows reported with the width of t0 around the probe, resnet, t/t0 = {e.t[last]:g} minus t0", grown("resnet", "probe_t0"))]
    claims += [("P5", f"open data line found by law, t/t0 = {e.t_primary:g}, resnet minus resnet_signs", V["resnet", "law", tp, "data_line_open"] - V["resnet_signs", "law", tp, "data_line_open"]),
               ("P6", "the same, vit_magnitudes minus vit", V["vit_magnitudes", "law", tp, "data_line_open"] - V["vit", "law", tp, "data_line_open"]),
               ("P7", "the same, vit_positive minus vit", V["vit_positive", "law", tp, "data_line_open"] - V["vit", "law", tp, "data_line_open"])]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        prim.append({"id": pid, "claim": what, **put("estimate", v), "p_at_most": p_, "p_holm": ph})
    for name, rows in (("parts", parts), ("rates", rates), ("detection", seen), ("shifts", shifts), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return parts, rates, seen, prim


def main() -> int:
    global _J, _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, (_, e15, e14) = E182Config(), plan17(ROOT / E17_RUN)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261399, chips=2, n_boot=200)
    own = [f"E18.2/{n}" for n in ("E18_2_input_signs.py", "E18_2_config.py", "E18_2_protocol.md", "independent/e182_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E17.2/E17_2_band_width.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py",
                                        "E11/E11_config.py", "E9/E9_config.py")) + [ROOT / r / "config.json" for r in (E17_RUN, E172_RUN, E18_RUN)] + [ROOT / E17_RUN / "partial" / "blocks.json"]
                             + [ROOT / E172_RUN / "partial" / f"chip_{8 + c}.npz" for c in range(e.chips)] + [ROOT / E18_RUN / "partial" / f"use_{c}.npz" for c in range(e.chips)] + [e18.DATA / "weights_vit_hwa.npz", ROOT / "data" / "E14" / "weights_hwa.npz"])
    if None in h0.values() and not args.smoke:
        print("E18.2: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e182": dataclasses.asdict(e), "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "arms": ARMS, "rules": RULES, "faults": FAULTS, "runs": [E17_RUN, E172_RUN, E18_RUN],
                                  "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(ARMS)} arms, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    _J = tiles(e15, e14)
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    picked = {n: list(range(0, len(_J[n]["W"]), 9 if args.smoke else 1)) for n in NETWORKS}
    log.info("stored values and law ready: %s tiles (%.0f s)", " and ".join(str(len(v)) for v in picked.values()), time.perf_counter() - t0)
    pooled([(n, i, e, e15, e14, run_dir) for n in NETWORKS for i in picked[n]], e, log, t0, job)
    parts, rates, seen, prim = tables(run_dir, e, e14, picked)
    old = {k: v.copy() for k, v in np.load(run_dir / "records" / "vit_0.npz").items()}
    (run_dir / "records" / "vit_0.npz").rename(run_dir / "records" / "first.npz")
    job(("vit", 0, e, e15, e14, run_dir))
    log.info("R2: one tile computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in np.load(run_dir / "records" / "vit_0.npz").items()))
    (run_dir / "records" / "first.npz").unlink()
    for r in parts + rates + [r for r in seen if r["fault"] in ("nine", "data_line_open")] + prim:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
