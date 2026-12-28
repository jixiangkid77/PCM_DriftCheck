#!/usr/bin/env python3
"""E18.3: the check when an input with both signs is applied in two steps, each step by itself, their difference, and a rule for both.

Run from the project root:

    python experiments/E18.3/E18_3_two_steps.py              (full run)
    python experiments/E18.3/E18_3_two_steps.py --smoke      (pipeline check: every ninth tile, two chips, 200 replicates)
    python experiments/E18.3/E18_3_two_steps.py --resume results/E18.3/<runstamp>

Needs the run of E18 with partial/. Outputs per run: results/E18.3/<runstamp>/{config.json, rates.csv, detection.csv, primary.csv,
records/tile_*.npz}, logs/E18.3/E18.3_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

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
import E18_2_input_signs as e182  # noqa: E402
from E18_3_config import E17_RUN, E18_RUN, MAIN, RESIDUALS, RULES, SHARES, WIDTHS, E183Config  # noqa: E402

EXP, NR = "E18.3", len(RESIDUALS)
_J = _LAW = None


def steps(x):
    """The inputs as they are, and the two steps."""
    return x, np.maximum(x, 0.0), np.maximum(-x, 0.0)


def probe_of(T_, X, q, e15):
    """E18's probe: the mean input, scaled to the range of the input converters and to a part of the range of the output converters."""
    v = X.mean(axis=0)
    v = v / np.abs(v).max()
    return np.rint(127.0 * v * min(1.0, e15.probe_range * q * 2 ** (e15.adc_bits_data - 1) / float(np.abs(v @ T_).max()))) / 127.0


def job(arg):
    """A tile of the evaluation (use) at every age with the faults, or a development tile (dev) at t0 without one, for the limits."""
    kind, bi, e, e15, e14, run_dir = arg
    out = run_dir / "records" / f"{kind}_{bi}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, use, m = time.perf_counter(), kind == "use", e14.m
    ages, (kd, kr) = e.t if use else (1.0,), (1, 3) if use else (11, 13)      # keys of the draws
    Wb = _J[kind]["W"][bi]
    K, w, nw = Wb.shape[1] // m, e15.window, math.prod(e15.eval_runs if use else e15.cal_runs) // e15.window
    n = (NR, 2, len(ages), e.chips)                                           # residuals; centre at the probe or at zero; ages; chips
    keep = {"healthy": np.zeros(n + (nw, K, 2), np.float32), "faulty": np.zeros(n + (nw, len(FAULTS), 2), np.float32), "rho": np.ones(n), "group": np.zeros(e.chips, np.int32), "step": np.zeros(2)}
    seeds, laws, design = [dataclasses.replace(c(), seed_base=e.seed_base) for c in (E151Config, E142Config)], [None] * 4, None
    for c in range(e.chips):
        codes = e182.codes_of(kind, bi, c, len(ages))
        design = codes[0][0][:e15.n_learn] if design is None else design
        fp = e142m.sites(bi, c, 128, K, m, *seeds)
        keep["group"][c] = g = fp["g"]
        A = e182.Array(Wb, design, MODELS[e.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, kd, bi, c]))
        T_ = np.concatenate([Wb * (1.0 - e14.g_min), A.U], axis=1)
        q = (A.q, e15.fs_margin * max(float(np.abs(x @ T_).max()) for x in steps(design)[1:]) / 2 ** (e15.adc_bits_data - 1))
        q = (q[0], q[1], q[1])
        P = [A.p] + [probe_of(T_, x, q[1], e15) for x in steps(design)[1:]]
        keep["step"][:] = q[:2]
        s0 = None
        for i, v in enumerate((*P, P[1] - P[2]) if use else ()):              # the last for the drift of the difference; steps on the same modelled arrays
            if laws[i] is None:
                laws[i] = e18.Law(Wb, v, q[min(i, 1)], _LAW, e.t, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, int(i > 0), bi))
        S3 = [[steps(v[0])[i] for v in codes] for i in range(3)]
        if use:
            var = np.array([[[laws[i].variance(X, ti, o) for ti, X in enumerate(S3[i])] for o in (0, 1)] for i in range(3)])        # steps x centres x ages
            v4 = np.concatenate([var, difference(laws, S3, P, len(e.t))[None]])
            keep["rho"][:, :, :, c] = np.sqrt(v4 / v4[:, :, :1])
        for ti, t in enumerate(ages):
            seq, k = np.random.SeedSequence([e.seed_base, kr, bi, c, ti]), []
            for i in range(3):                                                # the same draws: both steps of an input meet the same read state
                A.q, A.p, A.rng = q[i], P[i], np.random.default_rng(seq)
                k.append(A.renew_timed(max(t / 2.0, 1.0), None, S3[i][ti][e15.n_learn:], e.corr))
            S = A.read(t)
            Xt, Xu = steps(codes[ti][0][e15.n_learn:]), steps(codes[ti][1])
            r, a = [], []                                                     # residual and factor of the probe per step
            for i in range(3):
                A.q, A.p = q[i], P[i]
                y, s, cd, ck, _ = A.healthy(Xu[i], S, False)
                r.append((y - s, cd, ck))
                a.append(e18.factor(Xu[i], P[i], 0)[:, None])
            if ti == 0:
                s0 = np.stack([band.shrunk(k[i]["all"][:2]) for i in range(3)] + [band.shrunk(joint(A, k, Xt, P, q, seq, t, e))])
            hold = np.stack([r[0][0], r[1][0], r[2][0], r[1][0] - r[2][0]])
            centre = np.stack([a[i] * k[i]["P"][None] for i in range(3)] + [a[1] * k[1]["P"][None] - a[2] * k[2]["P"][None]])
            for o in range(2):
                for j in range(NR):
                    keep["healthy"][j, o, ti, c] = e17.three((hold[j] - (1 - o) * centre[j]) / s0[j, o], w)[..., :2]
            for fi, f in enumerate(FAULTS if use else ()):
                z = []
                for i in range(3):
                    A.q, A.p = q[i], P[i]
                    _, yg, sg = A.group(Xu[i], S, f, fp, r[i][1], r[i][2], None)
                    z.append((yg - sg)[:, 0])
                z.append(z[1] - z[2])
                for o in range(2):
                    for j in range(NR):
                        keep["faulty"][j, o, ti, c, :, fi] = e17.three(((z[j] - (1 - o) * centre[j][:, g]) / s0[j, o, g])[:, None], w)[:, 0, :2]
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **(keep if use else {"healthy": keep["healthy"][:, :, 0]}))
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def joint(A, k, Xt, P, q, seq, t, e):
    """Mean squares of the difference of both steps over the test inferences of a renewal, with the centre at the probes and at zero. The draws are
    those of the two renewals."""
    d, c = [], []
    for i in (1, 2):
        A.q, A.p, A.rng = q[i], P[i], np.random.default_rng(seq)
        A.corr, A.first, A.renewing = e.corr, None, True
        A.read(max(t / 2.0, 1.0))
        S = A.read(max(t / 2.0, 1.0))
        A.first, A.renewing = None, False
        y, s, *_ = A.healthy(Xt[i], S, False)
        d.append(y - s)
        c.append(e18.factor(Xt[i], P[i], 0)[:, None] * k[i]["P"][None])
    return np.stack([((d[0] - d[1] - c[0] + c[1]) ** 2).mean(axis=0), ((d[0] - d[1]) ** 2).mean(axis=0)])


def difference(laws, S3, P, n):
    """Variance law of the difference: the defects of the rows act on the input with its signs, less the parts along the two probes; the drift
    since the renewal acts on both probes together, and the rounding of both steps adds."""
    out = np.zeros((2, n))
    for ti in range(n):
        mu, va = laws[1].rows[ti]
        X, a = S3[0][ti], [e18.factor(S3[i][ti], P[i], 0) for i in (1, 2)]
        for o in range(2):
            Z = X - (a[0][:, None] * P[1][None] - a[1][:, None] * P[2][None] if o == 0 else 0.0)
            v = float(((Z @ mu) ** 2).mean() + ((Z * Z) @ va).mean()) + 2.0 * laws[1].q2
            if o == 0:
                d = [law.d2[ti] for law in laws[1:]]                          # mean squares of the change of the probe residuals, and of their difference
                v += sum(float((a[i] ** 2).mean()) * (d[i] + laws[1].q2) for i in (0, 1)) - float((a[0] * a[1]).mean()) * (d[0] + d[1] - d[2])
            out[o, ti] = v
    return out


def reports(L, x, names):
    """Share of the windows in which one of the residuals exceeds its limits, for every row of the limits (rows x residuals x 2)."""
    flat = [x[j].reshape(-1, 2) for j in names]
    low = L.min(axis=0)
    on = np.any([(v[:, 0] > low[i, 0]) | (v[:, 1] > low[i, 1]) for i, v in enumerate(flat)], axis=0)
    u, inv = np.unique(L.reshape(len(L), -1), axis=0, return_inverse=True)
    u, hit = u.reshape(len(u), -1, 2), np.zeros(len(u))
    for a in range(0, len(u), 128):
        h = False
        for i, v in enumerate(flat):
            v = v[on]
            h = h | (v[:, None, 0] > u[None, a:a + 128, i, 0]) | (v[:, None, 1] > u[None, a:a + 128, i, 1])
        hit[a:a + 128] = h.sum(axis=0) / len(on)
    return hit[inv.ravel()]


def tables(run_dir, e, picked):
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    R, part = [dict(np.load(run_dir / "records" / f"use_{i}.npz")) for i in picked["use"]], np.array([_J["use"]["part"][i] for i in picked["use"]])
    C, dev = [np.load(run_dir / "records" / f"dev_{i}.npz")["healthy"] for i in picked["dev"]], np.array([_J["dev"]["part"][i] for i in picked["dev"]])
    Wd, W, rates, seen, V = e17.resamples(dev, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(part, e.n_boot, [e.seed_base, 11, 1]), [], [], {}
    mean = lambda v: (np.asarray(v) * W).sum(axis=1) / W.sum(axis=1)  # noqa: E731
    NINE = e18.NINE
    for rule, names in RULES:
        J = [RESIDUALS.index(x) for x in names]
        for width in WIDTHS:
            o = WIDTHS.index(width)                                           # law with the centre at the probe, constant with the centre at zero
            limits = {}
            for share, alpha in SHARES.items():
                L = limits[share] = np.empty((e.n_boot + 1, len(R), len(J), 2))
                for k in set(part):
                    ids = np.nonzero(dev == k)[0]
                    own = np.concatenate([np.full(C[i][0, o, ..., 0].size, i) for i in ids])
                    for i_, j in enumerate(J):
                        for s in range(2):
                            L[:, part == k, i_, s] = e17.weighted_quantile(np.concatenate([C[i][j, o, ..., s].ravel() for i in ids]), own, Wd, 1.0 - alpha / len(J))[:, None]
            for ti, t in enumerate(e.t):
                q = [np.ones((NR, e.chips)) if width == "constant" else 1.0 / r["rho"][:, o, ti] for r in R]
                over = lambda x, v: x * np.stack([v, v * v], axis=-1)[:, :, None, None]  # noqa: E731
                H = [over(r["healthy"][:, o, ti], v) for r, v in zip(R, q)]
                F = [over(r["faulty"][:, o, ti], v) for r, v in zip(R, q)]
                key = {"rule": rule, "width": width, "t_rel": t}
                for share, L in limits.items():
                    h = np.stack([reports(L[:, i], x, J) for i, x in enumerate(H)], axis=1)
                    V[rule, width, ti, share, "rate"] = mean(h)
                    rates.append({**key, "limits": share, **put("windows_reported", mean(h))})
                    d = np.stack([[reports(L[:, i], x[..., f, :], J) for f in range(len(FAULTS))] for i, x in enumerate(F)], axis=-1)
                    for f, v in [*zip(FAULTS, d), ("nine", d[NINE].mean(axis=0))]:
                        V[rule, width, ti, share, f] = mean(v)
                        seen.append({**key, "limits": share, "fault": f, **put("found", mean(v))})
                L = limits["full"][0]                                         # one factor per kind on the limits at 1 % of the healthy windows
                level = lambda x, i: np.max([np.maximum(x[j][..., 0] / L[i, n, 0], np.sqrt(x[j][..., 1] / L[i, n, 1])) for n, j in enumerate(J)], axis=0)  # noqa: E731,B023
                fac = np.empty((e.n_boot + 1, len(R)))
                for k in set(part):
                    ids = np.nonzero(part == k)[0]
                    v = [level(H[i], i).ravel() for i in ids]
                    fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, i) for x, i in zip(v, ids)]), W, 1.0 - e.alpha_window)[:, None]
                d = np.stack([[(np.sort(level(x[..., f, :], i).ravel())[None] > fac[:, [i]]).mean(axis=1) for f in range(len(FAULTS))] for i, x in enumerate(F)], axis=-1)
                for f, v in [*zip(FAULTS, d), ("nine", d[NINE].mean(axis=0))]:
                    V[rule, width, ti, "matched", f] = mean(v)
                    seen.append({**key, "limits": "matched", "fault": f, **put("found", mean(v))})
    tp, at = e.t.index(e.t_primary), f"at 1 % of the healthy windows, law, t/t0 = {e.t_primary:g}"
    G = lambda rule, f: V[rule, "law", tp, "matched", f]  # noqa: E731
    claims = [(f"open data line found, either of two steps minus one step, {at}", G(MAIN, "data_line_open") - G("one", "data_line_open")),
              ("the same, either minus the first step alone", G(MAIN, "data_line_open") - G("first", "data_line_open")),
              (f"nine faults, either of two steps minus one step, {at}", G(MAIN, "nine") - G("one", "nine")),
              ("nine faults, three residuals minus either", G("three", "nine") - G(MAIN, "nine")),
              (f"healthy windows reported with the limits of t0, either, law, minus 0.01, t/t0 = {e.t_primary:g}", V[MAIN, "law", tp, "full", "rate"] - 0.01)]
    p, prim = [e17.p_value(np.round(v, 9)) for _, v in claims], []
    for i, ((what, v), a, b) in enumerate(zip(claims, p, net14.holm(p))):
        prim.append({"id": f"P{i + 1}", "claim": what, **put("estimate", v), "p_at_most": a, "p_holm": b})
    for name, rows in (("rates", rates), ("detection", seen), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rates, seen, prim


def main() -> int:
    global _J, _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, (_, e15, e14) = E183Config(), plan17(ROOT / E17_RUN)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261398, chips=2, n_boot=200)
    own = [f"E18.3/{n}" for n in ("E18_3_two_steps.py", "E18_3_config.py", "E18_3_protocol.md", "independent/e183_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E18.2/E18_2_input_signs.py", "E18.2/E18_2_config.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E17.2/E17_2_band_width.py", "E14.4/E14_4_costly_faults.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")) + [ROOT / r / "config.json" for r in (E17_RUN, E18_RUN)]
                             + [ROOT / E18_RUN / "partial" / f"{k}_{c}.npz" for k in ("dev", "use") for c in range(e.chips)] + [e18.DATA / "weights_vit_hwa.npz"])
    if None in h0.values() and not args.smoke:
        print("E18.3: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18_3": dataclasses.asdict(e), "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "residuals": RESIDUALS, "rules": RULES, "widths": WIDTHS, "shares": SHARES, "faults": FAULTS,
                                  "runs": [E17_RUN, E18_RUN], "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    D = e18.Design(E18Config(), e14, e15)
    blocks = dict(zip(("dev", "use"), D.tiles()))
    e182._J = _J = {k: {"W": [D.V[n][r:r + 128, c:c + m] for n, r, c, m in v], "part": [e18.kind_of(b[0]) for b in v], "file": E18_RUN + "/partial/" + k + "_{}.npz", "first": 0, "full": 127.0} for k, v in blocks.items()}
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    picked = {k: list(range(0, len(v), 9 if args.smoke else 1)) for k, v in blocks.items()}
    log.info("stored values and law ready: %d development tiles, %d of the evaluation (%.0f s)", *(len(v) for v in picked.values()), time.perf_counter() - t0)
    pooled([(k, i, e, e15, e14, run_dir) for k, v in picked.items() for i in v], e, log, t0, job)
    rates, seen, prim = tables(run_dir, e, picked)
    f = run_dir / "records" / "use_0.npz"
    old = dict(np.load(f))
    f.rename(f.with_name("first.npz"))
    job(("use", 0, e, e15, e14, run_dir))
    log.info("R2: one tile computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in np.load(f).items()))
    f.with_name("first.npz").unlink()
    for r in rates + [r for r in seen if r["fault"] in ("nine", "data_line_open")] + prim:
        log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
