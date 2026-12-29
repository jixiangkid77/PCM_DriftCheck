#!/usr/bin/env python3
"""E6.9: the checker of E6.7 for limits at a quarter of the share, the width from the variance law and inputs with both signs: integer model
against the float rule in both networks, self-tests, RTL, faults of the registers, area, timing and power.

Run from the project root (needs Icarus Verilog, yosys and OpenSTA, and the input codes of E17.2, E17.6 and E18 in their partial/):

    python experiments/E6.9/E6_9_quarter_checker.py              (full run)
    python experiments/E6.9/E6_9_quarter_checker.py --smoke      (pipeline check: few tiles, one chip, two ages)
    python experiments/E6.9/E6_9_quarter_checker.py --resume results/E6.9/<runstamp>

Outputs per run: results/E6.9/<runstamp>/{config.json, limits.csv, codes.csv, windows.csv, self_test.csv, registers.csv, missed.csv, area.json,
rtl/, registers/<part>/, synth/, records/*.npz}, logs/E6.9/E6.9_<runstamp>.log.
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
import re  # noqa: E402
import shutil  # noqa: E402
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
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import E15Config  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN, MAIN_ARM, RULES, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E6_6_window_checker import h  # noqa: E402
import E6_7_stage_checker as e67  # noqa: E402
from E6_9_config import E12_9_RUN, E172_RUN, E176_RUN, E17_RUN, E18_RUN, E6_7_RUN, FAULTS, GE_UM2, LIBERTY, NETWORKS, SELF_TEST, SHARES, VARIANTS, WINDOWS, E69Config  # noqa: E402

EXP = "E6.9"
OI, CORR = e17.OI[[r[0] for r in RULES].index(MAIN)], ARMS[[a[0] for a in ARMS].index(MAIN_ARM)][2]
PARTS = {"resnet": STAGES, "vit": KINDS}                                      # the limits are set per part
part_of = {"resnet": lambda b: b[0].split(".")[0], "vit": lambda b: e18.kind_of(b[0])}
_N = {}                                                                       # per network what its arrays need


# ---------------------------------------------------------------------------
# limits and integer model
# ---------------------------------------------------------------------------

def float_limits():
    """(network, part) -> limits at a quarter of the share: running sum, sum of squares, one inference (transformer: none)."""
    with open(ROOT / E12_9_RUN / "limits.csv", newline="", encoding="utf-8") as fh:
        L = {("resnet", r["stage"]): tuple(float(r[f"quarter_{k}"]) for k in ("sum", "squares", "one")) for r in csv.DictReader(fh)}
    with open(ROOT / E18_RUN / "limits.csv", newline="", encoding="utf-8") as fh:
        v = {(r["kind"], r["sum"]): float(r["limit"]) for r in csv.DictReader(fh) if (r["limits"], r["centre"]) == ("quarter", "probe")}
    return L | {("vit", k): (v[k, "running_sum"], v[k, "sum_of_squares"], np.inf) for k in KINDS}


def int_limits(L, e):
    """The limits in the units of the checker; no limit on one inference: all ones, which |z| never passes."""
    u = 2 ** e.fz
    return int(L[0] * e.window * u), int(L[1] * e.window * u * u), int(min(L[2] * u, 2 ** (e.wz - 1) - 1))


def design(s, P, mean, e):
    """Registers a and b of every group from its width s and the residual P of the probe (units: step / 16) and the mean code of the probe."""
    f = 2.0 ** (e.fa + e.fz)
    return np.minimum(np.rint(f / s), 2 ** e.wp - 1).astype(np.int64), np.rint(f / s * P / mean).astype(np.int64)


def self_test(a, b, amp0, L, e, shares):
    """Residuals (windows x inferences x groups) and mean input code of every window of a self-test. L: limits; without one on a single inference its
    two windows are left out."""
    out, amps, want = [], [], []
    for kind, past, sign in SELF_TEST:
        if kind == "one" and np.isinf(L[2]):
            continue
        amps.append(-1 - amp0 if kind == "square" else amp0)                  # every bit of the mean input code is 0 in one window and 1 in another
        z = e67.self_test_values(kind, shares[past], sign, L, e)
        out.append(np.rint((z[:, None] * 2.0 ** e.fa + amps[-1] * b[None]) / a[None]))
        want.append(bool(past))
    top = 2 ** (e.bd + e.logm) - 1
    return np.clip(np.array(out), -top, top).astype(np.int64), amps, want


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

def resnet_arrays(bi, c, ages, faults):
    """Per age of tile bi on chip c: codes of the inputs, the probe and the converters, width of the law, residual of the probe, and the statistic of
    the float rule for the healthy groups and for the group with each fault."""
    N = _N["resnet"]
    b, e17c, e15, e14 = N["blocks"][bi], N["e17c"], N["e15"], N["e14"]
    run, first = (ROOT / E172_RUN, 8) if c < 16 else (ROOT / E176_RUN, 16)
    P, rec = np.load(run / "partial" / f"chip_{c}.npz"), np.load(run / "records" / f"tile_{bi}.npz")
    Xd, seed = np.load(ROOT / E17_RUN / "partial" / "design.npz")[f"use{bi}"] / 255.0, e17c.seed_base
    A = e17.Array(N["D"].V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]], Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed, 1, 1, bi, c]))
    fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))
    nw, s0 = e15.eval_runs[0] * e15.eval_runs[1] // e15.window, band.shrunk(rec["ms"][1, 0, c - first])
    flip = np.arange(nw) * e15.window + np.random.default_rng(np.random.SeedSequence([seed, 5, bi, c])).integers(0, e15.window, nw)
    for t in ages:
        ti = e17c.t.index(t)
        A.rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 1, bi, c, ti]))
        Xs, x = P[f"store_{ti}_{bi}"] / 255.0, P[f"use_{ti}_{bi}"].astype(np.int64)
        k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], CORR)
        yield measured(A, x, x / 255.0, np.rint(A.p * 255.0).astype(np.int64), k, A.read(t), s0 * rec["rho"][1, 1, ti, c - first], fp, faults, flip,
                       lambda X, y, s, g: A.statistics(X, y, s, k, g)[OI], t)


def vit_arrays(bi, c, ages, faults):
    N = _N["vit"]
    b, D, e, e15, e14 = N["blocks"][bi], N["D"], N["e18"], N["e15"], N["e14"]
    P, rec = np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz"), np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz")
    A = e18.Array(e18.Chip(D, MODELS[e.model], (e.seed_base, 9, 1, c), b[0]), b, e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 8, 1, bi, c, 0]))
    fp, s0 = e142m.sites(bi, c, A.R, A.K, A.m, *[dataclasses.replace(k(), seed_base=e.seed_base) for k in (E151Config, E142Config)]), band.shrunk(rec["ms"][0, 0, c])
    for t in ages:
        ti = e.t.index(t)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 8, 1, bi, c, 1 + ti]))
        x = P[f"use_{ti}_{bi}"].astype(np.int64)
        A.state(1 + 2 * ti)
        k = A.renew_timed(max(t / 2.0, 1.0), None, P[f"store_{ti}_{bi}"][e15.n_learn:] / 127.0, e.corr)
        A.state(2 + 2 * ti)
        yield measured(A, x, x / 127.0, np.rint(A.p * 127.0).astype(np.int64), k, A.read(t), s0 * rec["rho"][0, ti, c], fp, faults, None,
                       lambda X, y, s, g: A.statistics(X, y, s, k, g)[0], t)


def measured(A, x, X, p, k, S, width, fp, faults, flip, statistic, t):
    unit, g = A.q / 16.0, fp["g"]
    y, s, cd, ck, _ = A.healthy(X, S, False)
    N, u = [np.rint((y - s) / unit)], [statistic(X, y, s, slice(None)) / width]
    for f in faults:
        X_, yg, sg = A.group(X, S, f, fp, cd, ck, flip)
        N.append(np.rint((yg - sg) / unit))
        u.append(statistic(X_, yg, sg, slice(g, g + 1)) / width[g])
    neg = p < 0
    return {"t": t, "s": width / unit, "P": k["P"] / unit, "mean": np.abs(p).sum() / 128.0, "neg": neg, "x": x, "g": g, "j1": fp["j1"], "cd": cd.astype(np.int64), "ck": ck.astype(np.int64),
            "amp": (np.where(neg, -x, x).sum(axis=1) + 64) >> 7, "amp0": (int(np.abs(p).sum()) + 64) >> 7, "N": np.concatenate(N, axis=1).astype(np.int64), "u": np.concatenate(u, axis=1)}


ARRAYS = {"resnet": resnet_arrays, "vit": vit_arrays}


def tile_job(net, bi, e, chips, lim, run_dir):
    """Integer model and float rule window by window, and both self-tests, for every chip and age of a tile."""
    L, faults, rows, out = lim[net, part_of[net](_N[net]["blocks"][bi])], FAULTS[net], [], {k: [] for k in ("model", "float", "values", "self_test")}
    LI = int_limits(L, e)
    for c in chips:
        for r in ARRAYS[net](bi, c, e.t, faults):
            a, b = design(r["s"], r["P"], r["mean"], e)
            pick = np.r_[np.arange(len(a)), np.full(len(faults), r["g"])]
            two, one = (v.reshape(-1, e.window, len(pick)).any(axis=1) for v in e67.passed(r["N"], r["amp"], a[pick], b[pick], LI, e))
            v = e17.three(r["u"], e.window)
            ref = (v[..., 0] > L[0]) | (v[..., 1] > L[1])
            ok = []
            for sh in SHARES:
                R, amps, want = self_test(a, b, r["amp0"], L, e, sh)
                ok.append(np.all([np.logical_or(*e67.passed(R[i], np.full(e.window, amps[i]), a, b, LI, e)).any(axis=0) == want[i] for i in range(len(want))], axis=0))
            for k_, w in (("model", np.stack([two, two | one])), ("float", np.stack([ref, ref | (v[..., 2] > L[2])])), ("values", v.astype(np.float32)), ("self_test", np.array(ok))):
                out[k_].append(w)
            rows.append([c, r["t"], r["s"].min(), r["s"].max(), a.max(), np.abs(b).max(), r["amp"].min(), r["amp"].max(), r["amp0"], np.abs(r["N"]).max(), int(r["neg"].sum()), len(a), *[int(x.sum()) for x in ok]])
    return {**{k_: np.stack(w).reshape((len(chips), len(e.t)) + w[0].shape) for k_, w in out.items()}, "codes": np.array(rows, float)}


# ---------------------------------------------------------------------------
# vectors for the RTL
# ---------------------------------------------------------------------------

def coefficients(a, b, LI, e):
    return [f"{h(a[k], e.wp) << e.wb | h(b[k], e.wb):x}" for k in range(len(a))] + [f"{(LI[2] << (e.ws - 1) | LI[0]) << e.wq | LI[1]:x}"]


def with_bit(codes, f):
    """Codes of a converter with the fault adc_<bit>_<value>, or with bit 7 inverted (flip_7)."""
    if f.startswith("adc_"):
        return e141.stuck_code(codes, *map(int, f.split("_")[1:]))
    u = (codes & 255) ^ 128
    return np.where(u > 127, u - 256, u)


def rtl_vectors(cases, e, lim, rdir):
    n, M, out, hits = e.rtl_inferences, 1 << e.logm, {k: [] for k in ("coef", "neg", "x", "vec")}, 0
    for ci, (net, bi, c) in enumerate(cases):
        r, L = next(ARRAYS[net](bi, c, [e.rtl_t], ())), lim[net, part_of[net](_N[net]["blocks"][bi])]
        cd, ck, N, LI = r["cd"][:n].copy(), r["ck"][:n], r["N"][:n].copy(), int_limits(L, e)
        if ci % 2:                                                            # bit 6 of a converter stuck at 1
            j = r["g"] * M + r["j1"]
            cd[:, j] = with_bit(cd[:, j], "adc_6_1")
            N[:, r["g"]] = 4 * ck[:, r["g"]] - cd[:, r["g"] * M:(r["g"] + 1) * M].sum(axis=1)
        a, b = design(r["s"], r["P"], r["mean"], e)
        hit = np.logical_or(*e67.passed(N, r["amp"][:n], a, b, LI, e))
        a, b, hit, ck, cd = e67.full(a), e67.full(b), e67.full(hit), e67.full(ck), e67.full(cd, 8 * M)
        hits += int(hit.sum())
        rep = np.logical_or.accumulate(hit.reshape(-1, e.window, 8), axis=1).reshape(hit.shape)
        out["coef"] += coefficients(a, b, LI, e)
        out["neg"] += [f"{sum(int(v) << j for j, v in enumerate(r['neg'][k:k + 8])):x}" for k in range(0, 128, 8)]
        for i in range(n):
            out["x"] += [f"{sum(h(r['x'][i, k + j], e.wa) << (e.wa * j) for j in range(8)):x}" for k in range(0, 128, 8)]
            for k in range(8):
                y = sum(h(cd[i, k * M + j], e.bd) << (e.bd * j) for j in range(M))
                out["vec"].append(f"{((int(rep[i, k]) << 1 | int(hit[i, k])) << e.bc | h(ck[i, k], e.bc)) << (M * e.bd) | y:x}")
    for name, v in out.items():
        (rdir / f"{name}.hex").write_text("\n".join(v) + "\n", encoding="utf-8")
    return hits


def fault_job(net, bi, c, e, lim, rdir):
    """Vectors of one array, the simulation of every register fault, and the reports of the integer model without one."""
    rdir.mkdir(parents=True, exist_ok=True)
    r, L, w = next(ARRAYS[net](bi, c, [e.rtl_t], ())), lim[net, part_of[net](_N[net]["blocks"][bi])], e.window
    LI, (a, b), n, K = int_limits(L, e), design(r["s"], r["P"], r["mean"], e), len(WINDOWS) * w, r["ck"].shape[1]
    N, j, rng = r["N"][:n].copy(), np.arange(K) * (1 << e.logm) + r["j1"], np.random.default_rng(np.random.SeedSequence([e.seed, K]))
    for i, f in enumerate(WINDOWS):
        old = r["cd"][i * w:(i + 1) * w][:, j]
        if f != "none":
            at = np.arange(w)[:, None] == rng.integers(0, w, K) if f == "flip_7" else np.ones(old.shape, bool)
            N[i * w:(i + 1) * w] -= np.where(at, with_bit(old, f) - old, 0)
    tests = [self_test(a, b, r["amp0"], L, e, sh) for sh in SHARES]
    put = lambda name, v, k: (rdir / f"{name}.hex").write_text("\n".join(f"{h(x, k):x}" for x in np.asarray(v).ravel()) + "\n", encoding="utf-8")  # noqa: E731
    (rdir / "coef.hex").write_text("\n".join(coefficients(e67.full(a), e67.full(b), LI, e)) + "\n", encoding="utf-8")
    put("selftest", e67.full(np.concatenate([t[0] for t in tests])), 13)
    put("expect", [255 * int(x) for t in tests for x in t[2]], 8)
    put("amp", np.r_[[x for t in tests for x in t[1]], r["amp"][:n]], e.wa)
    put("stream", e67.full(N), 13)
    e67.simulate("tb_registers", ("tb/E6.9/tb_registers.v", "rtl/E6.9/window_checker.v"), [f"-DNSET={len(SHARES)}", f"-DNTEST={len(tests[0][2])}", f"-DNSTR={n}"], rdir)
    want = e67.full(np.logical_or(*e67.passed(N, r["amp"][:n], a, b, LI, e)).reshape(len(WINDOWS), w, K).any(axis=1))
    (rdir / "model.txt").write_text("\n".join("".join("1" if x else "0" for x in w[::-1]) for w in want) + "\n", encoding="utf-8")


def register_table(run_dir, net, part, log):
    """Per register: faults that suppress a report (miss) or add one (false) in some window and group, and those that a self-test does not find."""
    rdir = run_dir / "registers" / f"{net}_{part}"
    lines, want = [x.split() for x in (rdir / "registers.txt").read_text(encoding="utf-8").splitlines()], (rdir / "model.txt").read_text(encoding="utf-8").split()
    good, rows, missed = lines[0], {}, []
    same = good[4] == "1" * len(SHARES) and good[5] == "".join(want)
    log.info("R %s %s: without a fault both self-tests pass and the reports equal the integer model: %s", net, part, same)
    for x in lines[1:]:
        n, pairs = e67.REGISTERS[int(x[0])], [(i // 8, g) for i, (g, y) in enumerate(zip(good[5], x[5])) if g != y]
        miss, false = sorted({WINDOWS[i] for i, g in pairs if g == "1"}), sorted({WINDOWS[i] for i, g in pairs if g == "0"})
        found = [x[4][len(SHARES) - 1 - i] != "1" for i in range(len(SHARES))]
        for key in (n, "all"):
            r = rows.setdefault(key, {"network": net, "part": part, "register": key, **dict.fromkeys(("bits", "faults", "miss", "false", "harmful"), 0),
                                      **{f"{k}_{sh[1]:g}": 0 for sh in SHARES for k in ("found", "harmful_not_found", "miss_not_found")}})
            for k, v in (("bits", x[3] == "0"), ("faults", True), ("miss", miss), ("false", false), ("harmful", pairs)):
                r[k] += bool(v)
            for sh, f in zip(SHARES, found):
                for k, v in (("found", f), ("harmful_not_found", pairs and not f), ("miss_not_found", miss and not f)):
                    r[f"{k}_{sh[1]:g}"] += bool(v)
        if pairs and not found[-1]:
            missed.append({"network": net, "part": part, "register": n, "group": int(x[1]), "bit": int(x[2]), "stuck_at": int(x[3]), "windows_missed": " ".join(miss), "windows_false": " ".join(false)})
    r = rows["all"]
    log.info("R %s %s: %d of %d faults change a report (%d suppress one, %d add one); not found at %g: %d (%d suppress), at %g: %d (%d suppress)", net, part, r["harmful"], r["faults"], r["miss"],
             r["false"], *[v for sh in SHARES for v in (sh[1], r[f"harmful_not_found_{sh[1]:g}"], r[f"miss_not_found_{sh[1]:g}"])])
    return [rows[k] for k in rows if k != "all"] + [r], missed, same


# ---------------------------------------------------------------------------
# tables and main
# ---------------------------------------------------------------------------

def weights(net, ids, e):
    """Part of every tile, tiles of the network per evaluated tile, share of every part in the group checks of an image, resamples of the tiles."""
    N, B = _N[net], [_N[net]["blocks"][i] for i in ids]
    su, layer = np.array([part_of[net](b) for b in B]), [b[0] for b in B]
    parts = [p for p in PARTS[net] if p in set(su)]
    if net == "resnet":
        tiles, ck = N["tiles"], np.array([N["checks"][p] for p in parts], float)
    else:
        D = N["D"]
        tiles = {n: (D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) for n in set(layer)}
        ck = np.array([sum(-(-D.M0[n].shape[0] // 128) * -(-D.M0[n].shape[1] // 16) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and e18.kind_of(n) == p) for p in parts], float)
    return su, parts, np.array([tiles[n] / layer.count(n) for n in layer]), ck / ck.sum(), e17.resamples(su, e.n_boot, [e.seed, 11, NETWORKS.index(net)])


def window_table(net, ids, e, res, log):
    su, parts, tw, ck, W = weights(net, ids, e)
    rows, worst, faults = [], 0.0, FAULTS[net]
    over = lambda v: np.stack([(W * v)[:, su == p].sum(axis=1) / W[:, su == p].sum(axis=1) for p in parts], axis=1)  # noqa: E731
    for ti, t in enumerate(e.t):
        for li, what in enumerate(("window sums", "with one inference")):
            if net == "vit" and li:
                continue
            for name in ("no fault",) + faults:
                sel = slice(None, -len(faults)) if name == "no fault" else faults.index(name) - len(faults)
                m, f = (np.array([res[i][k][:, ti, li][..., sel].mean() for i in ids]) for k in ("model", "float"))
                v = [over(x) @ ck if name == "no fault" else (W @ (tw * x)) / (W @ tw) for x in (m, f, m - f)]
                a, r, d = (e17.interval(x, e.level) for x in v)
                rows.append({"network": net, "t_rel": t, "limits": what, "fault": name, "checker": a[0], "checker_lo": a[1], "checker_hi": a[2], "float": r[0], "difference": d[0],
                             "difference_lo": d[1], "difference_hi": d[2], "largest_part": float(max(abs((m - f)[su == p].mean()) for p in parts))})
                worst = max(worst, abs(d[0])) if name == "no fault" else worst
                if name in ("no fault", "data_line_open", "adc_7_1", "adc_6_1", "adc_5_1", "flip_7"):
                    log.info("B %s, t/t0 %g, %s, %s: windows reported %.5f, float rule %.5f (difference %+.5f, %+.5f to %+.5f)", net, t, what, name, a[0], r[0], *d)
    return rows, worst


def worker(arg):
    kind, net, i, run_dir = arg[0], arg[1], arg[2], arg[-1]
    if kind == "tile":
        out = run_dir / "records" / f"{net}_{i}.npz"
        if out.exists():
            return f"{net}_{i}", 0.0
        t0, tmp = time.perf_counter(), out.with_name("tmp_" + out.name)
        np.savez_compressed(tmp, **tile_job(*arg[1:]))
        tmp.rename(out)
        return f"{net}_{i}", time.perf_counter() - t0
    part, t0 = part_of[net](_N[net]["blocks"][i]), time.perf_counter()
    rdir = run_dir / "registers" / f"{net}_{part}"
    if not (rdir / "model.txt").exists():                                     # written when the simulation is complete
        fault_job(net, i, arg[3], *arg[4:-1], rdir)
    return f"registers {net} {part}", time.perf_counter() - t0


def networks(e, args):
    run17 = ROOT / E17_RUN
    e17c, e15, e14 = plan17(run17)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    _N["resnet"] = {"blocks": J["blocks"]["use"], "tiles": J["tiles"], "checks": J["checks"], "e17c": e17c, "e15": e15, "e14": e14, "D": e17.Design(e17c, e14, e15)}
    e18._LIB, es, e15v = e18.compiled(), E18Config(), E15Config()
    D = e18.Design(es, e14, e15v)
    _N["vit"] = {"blocks": D.tiles()[1], "D": D, "e18": es, "e15": e15v, "e14": e14}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.9")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E69Config()
    if args.smoke:
        e = dataclasses.replace(e, t=(1.0, 1e4), chips=1, vit_chips=1, n_boot=200, rtl_inferences=200)
    files = [f"rtl/{f}" for f in ("E6.9/window_checker.v", "E6.9/input_sum.v", "E6.7/window_checker.v", "E6.5/input_sum.v")] + [f"tb/E6.9/tb_{n}.v" for n in ("window_checker", "registers")]
    h0 = net14.file_hashes(base_inputs(("E6.9/E6_9_quarter_checker.py", "E6.9/E6_9_config.py", "E6.9/E6_9_protocol.md", "E6.9/independent/e69_check.py", "E6.7/E6_7_stage_checker.py", "E6.7/E6_7_config.py",
                                        "E6.6/E6_6_window_checker.py", "E6.6/E6_6_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
                                        "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c"))
                           + [ROOT / f for f in files] + [ROOT / E12_9_RUN / "limits.csv", ROOT / E18_RUN / "limits.csv", ROOT / E6_7_RUN / "area.json"])
    missing = [k for k, v in h0.items() if v is None] + [t for t in ("iverilog", "vvp", "yosys", "sta") if not shutil.which(t)]
    if missing and not args.smoke:
        print("E6.9: missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e6_9": dataclasses.asdict(e), "runs": {"E17": Path(E17_RUN).name, "E17.2": Path(E172_RUN).name, "E17.6": Path(E176_RUN).name, "E12.9": Path(E12_9_RUN).name, "E18": Path(E18_RUN).name},
                                  "faults": FAULTS, "variants": VARIANTS, "self_test": SELF_TEST, "shares": SHARES, "windows": WINDOWS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{e.chips} and {e.vit_chips} chips, {len(e.t)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("records", "rtl", "registers", "synth"):
        (run_dir / sub).mkdir(exist_ok=True)
    networks(e, args)
    lim, chips = float_limits(), {"resnet": list(range(e.first_chip, e.first_chip + e.chips)), "vit": list(range(e.vit_chips))}
    top = (2 ** (e.ws - 1) - 1, 2 ** e.wq - 1, 2 ** (e.wz - 1) - 1)
    rows_l = [{"network": n, "part": p, "running_sum": L[0], "sum_of_squares": L[1], "one_inference": "" if np.isinf(L[2]) else L[2], **dict(zip(("code_sum", "code_squares", "code_one"), int_limits(L, e))),
               "fits": int(all(v < u for v, u in zip(int_limits(L, e)[:2], top))), "fits_E6.7": int(int_limits(L, e)[0] < 1023 and int_limits(L, e)[1] < 16383)} for (n, p), L in lim.items()]
    net14.write_csv(run_dir / "limits.csv", rows_l)
    log.info("limits: %s", "; ".join(f"{r['network']} {r['part']} {r['code_sum']} {r['code_squares']}" for r in rows_l))
    log.info("limits past the registers of E6.7: %s; past those here: %s", [f"{r['network']} {r['part']}" for r in rows_l if not r["fits_E6.7"]], [f"{r['network']} {r['part']}" for r in rows_l if not r["fits"]])
    # B: integer model and self-tests on every array
    first = {n: {} for n in NETWORKS}
    for n in NETWORKS:
        for i, b in enumerate(_N[n]["blocks"]):
            first[n].setdefault(part_of[n](b), i)
    ids = {n: sorted(first[n].values()) if args.smoke else list(range(len(_N[n]["blocks"]))) for n in NETWORKS}
    pooled([("tile", n, i, e, chips[n], lim, run_dir) for n in NETWORKS for i in ids[n]], e, log, t0, worker)
    res = {n: {i: dict(np.load(run_dir / "records" / f"{n}_{i}.npz")) for i in ids[n]} for n in NETWORKS}
    cols, rows_c, rows_w, rows_s, worst = ("width_min", "width_max", "a_max", "b_abs_max", "amp_min", "amp_max", "probe_mean", "r_abs_max", "negative_rows"), [], [], [], {}
    for n in NETWORKS:
        rows_c += [{"network": n, "tile": i, "chip": int(r[0]), "t_rel": r[1], **{k: float(v) if "width" in k else int(v) for k, v in zip(cols, r[2:11])}} for i in ids[n] for r in res[n][i]["codes"]]
        rw, worst[n] = window_table(n, ids[n], e, res[n], log)
        rows_w += rw
        for p in PARTS[n]:
            C = np.concatenate([res[n][i]["codes"] for i in ids[n] if part_of[n](_N[n]["blocks"][i]) == p] or [np.zeros((0, 14))])
            rows_s += [{"network": n, "part": p, "silent": sh[0], "reported": sh[1], "groups": int(C[:, 11].sum()), "passed": int(C[:, 12 + j].sum())} for j, sh in enumerate(SHARES)]
    for name, rows in (("codes", rows_c), ("windows", rows_w), ("self_test", rows_s)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    mx = {n: {k: (min if k in ("width_min", "amp_min") else max)(r[k] for r in rows_c if r["network"] == n) for k in cols[:8]} for n in NETWORKS}
    fits = all(v["a_max"] < 2 ** e.wp - 1 and v["b_abs_max"] < 2 ** (e.wb - 1) and -2 ** (e.wa - 1) <= v["amp_min"] and v["amp_max"] < 2 ** (e.wa - 1) and v["r_abs_max"] < 2 ** (e.bd + e.logm) for v in mx.values())
    log.info("B: ranges %s; every code and limit fits its width: %s", mx, fits and all(r["fits"] for r in rows_l))
    for r in rows_s:
        log.info("self-test at %g and %g of the limits, %s %s: passed by %d of %d sound groups", r["silent"], r["reported"], r["network"], r["part"], r["passed"], r["groups"])
    bad = tot = 0                                                             # window values of the float rule against the records of E17.2, E17.6 and E18
    for n in NETWORKS:
        for i in ids[n]:
            nf = len(FAULTS[n]) - (n == "resnet")
            for ci, c in enumerate(chips[n]):
                d, o, cc = (ROOT / E18_RUN / "records" / f"use_{i}.npz", 0, c) if n == "vit" else (ROOT / (E172_RUN if c < 16 else E176_RUN) / "records" / f"tile_{i}.npz", 1, c - (8 if c < 16 else 16))
                Z = res[n]["old"] = np.load(d) if ci == 0 or (n == "resnet" and c == 16) else res[n]["old"]
                for ti, t in enumerate(e.t):
                    tz = (1.0, 1e2, 1e4, 1e6).index(t)
                    q = 1.0 / (Z["rho"][o, tz, cc] if n == "vit" else Z["rho"][o, 1, tz, cc])
                    old = np.concatenate([Z["healthy"][o, tz, cc], Z["faulty"][o, tz, cc]], axis=1)[..., :2] * np.array([q, q * q])
                    new = res[n][i]["values"][ci, ti][:, :old.shape[1], :2]
                    tot, bad = tot + old.size, bad + int((np.abs(new - old) > 1e-4 * np.maximum(np.abs(old), 1e-2)).sum())
                assert nf + Z["healthy"].shape[4] == old.shape[1]
        res[n].pop("old")
    log.info("R0: window values of the float rule equal the records of E17.2, E17.6 and E18: %d values, %d differ", tot, bad)
    # F: RTL against the integer model;  R: faults of the registers, one array per part
    pick = [(n, first[n][p], chips[n][0]) for n in NETWORKS for p in PARTS[n]]
    n_hit = rtl_vectors(pick, e, lim, run_dir / "rtl")
    out = e67.simulate("tb_window_checker", ("tb/E6.9/tb_window_checker.v", "rtl/E6.9/window_checker.v", "rtl/E6.9/input_sum.v"), [f"-DNCASE={len(pick)}", f"-DNINF={e.rtl_inferences}"], run_dir / "rtl")
    (run_dir / "rtl" / "sim.txt").write_text(out, encoding="utf-8")
    g1 = tuple(int(x) for x in re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out).groups())
    log.info("F: RTL against the integer model, arrays %s at t/t0 %g: %d mismatches of %d vectors (%d inferences past a limit)", pick, e.rtl_t, *g1, n_hit)
    pooled([("registers", n, i, c, e, lim, run_dir) for n, i, c in (pick[:1] if args.smoke else pick)], e, log, t0, worker)
    reg, lost, same = [], [], True
    for n, i, _ in pick[:1] if args.smoke else pick:
        a, b, s = register_table(run_dir, n, part_of[n](_N[n]["blocks"][i]), log)
        reg, lost, same = reg + a, lost + b, same and s
    net14.write_csv(run_dir / "registers.csv", reg)
    net14.write_csv(run_dir / "missed.csv", lost or [dict.fromkeys(("network", "part", "register", "group", "bit", "stuck_at", "windows_missed", "windows_false"), "")])
    al = [r for r in reg if r["register"] == "all"]
    log.info("R: %d faults, %d change a report; not found by the self-test at %g: %d, at %g: %d", sum(r["faults"] for r in al), sum(r["harmful"] for r in al),
             *[v for sh in SHARES for v in (sh[1], sum(r[f"harmful_not_found_{sh[1]:g}"] for r in al))])
    # S
    area, old = synthesis(run_dir, e, log), json.loads((ROOT / E6_7_RUN / "area.json").read_text(encoding="utf-8"))
    log.info("R0: the controls equal E6.7: %s", all(area[t][k] == old[o][k] for t, o in (("window_checker_E6.7", "window_checker"), ("input_sum_E6.5", "input_sum")) for k in ("cells", "area_um2", "worst_slack_ns")))
    log.info("G1 (RTL equals the integer model): %s", g1[0] == 0 and same)
    log.info("G2 (healthy windows reported over the network within %.4f of the float rule at every age, both networks): %s (largest %.5f and %.5f)", e.g2_rate, max(worst.values()) <= e.g2_rate, *worst.values())
    log.info("G3 (setup met at %.0f ns): %s", e.clock_ns, all(v["worst_slack_ns"] >= 0.0 for v in area.values()))
    log.info("G4 (every sound group passes both self-tests): %s", all(r["passed"] == r["groups"] for r in rows_s))
    log.info("G5 (every code and limit fits its register): %s", fits and all(r["fits"] for r in rows_l))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


def synthesis(run_dir, e, log):
    """E6.7's flow on the blocks of this plan, without its comparison with the first checker."""
    area, sdir = {}, run_dir / "synth"
    for tag, top, vfiles, params in VARIANTS:
        net, base = (sdir / f"{tag}.v").relative_to(ROOT), sdir / tag
        Path(f"{base}.ys").write_text("\n".join(
            ["read_verilog -sv " + " ".join(f"rtl/{f}" for f in vfiles)] + ([f"chparam {' '.join(f'-set {k} {v}' for k, v in params)} {top}"] if params else [])
            + [f"hierarchy -top {top}", f"synth -top {top}", f"dfflibmap -liberty {LIBERTY}", f"abc -liberty {LIBERTY}", "opt_clean", f"stat -liberty {LIBERTY}", f"write_verilog -noattr {net}"]) + "\n", encoding="utf-8")
        r = e67.tool(["yosys", "-q", "-s", str((sdir / f"{tag}.ys").relative_to(ROOT)), "-l", str((sdir / f"{tag}.log").relative_to(ROOT))])
        if r.returncode:
            raise RuntimeError(f"yosys {tag}: {(r.stderr or r.stdout)[-600:]}")
        txt = (sdir / f"{tag}.log").read_text(encoding="utf-8")
        um2, last = float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", txt)[-1]), txt.split("Printing statistics")[-1].split("=== design hierarchy ===")[0]
        (sdir / f"sta_{tag}.tcl").write_text("\n".join([
            f"read_liberty {LIBERTY}", f"read_verilog {net}", f"link_design {top}", f"create_clock -name clk -period {e.clock_ns:g} [get_ports clk]", "set_input_delay 0 -clock clk [all_inputs]",
            "set_output_delay 0 -clock clk [all_outputs]", "report_checks -path_delay max -digits 3", "report_worst_slack -max -digits 3", f"set_power_activity -input -activity {e.activity:g}",
            "report_power -digits 4", "exit"]) + "\n", encoding="utf-8")
        r = e67.tool(["sta", str((sdir / f"sta_{tag}.tcl").relative_to(ROOT))])
        rep = r.stdout + r.stderr
        (sdir / f"sta_{tag}.txt").write_text(rep, encoding="utf-8")
        slack = float(re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", rep)[-1])
        v = area[tag] = {"parameters": dict(params), "cells": int(re.findall(r"Number of cells:\s+(\d+)", txt)[-1]), "area_um2": um2, "GE": um2 / GE_UM2,
                         "flip_flops": sum(int(x) for x in re.findall(r"sky130_fd_sc_hd__(?:df|dl|edf|sdf)\w+\s+(\d+)", last)), "worst_slack_ns": slack, "fmax_mhz": 1000.0 / (e.clock_ns - slack),
                         "power_mw": 1000.0 * float(re.findall(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", rep, flags=re.M)[-1])}
        log.info("S %s: cells %d, area %.4f um2, %.1f GE, flip-flops %d, worst slack %.3f ns, Fmax %.1f MHz, power %.3f mW", tag, v["cells"], um2, v["GE"], v["flip_flops"], slack, v["fmax_mhz"], v["power_mw"])
    e67.io_utils_save(area, run_dir / "area.json")
    return area


if __name__ == "__main__":
    sys.exit(main())
