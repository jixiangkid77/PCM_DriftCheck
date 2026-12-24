#!/usr/bin/env python3
"""E16.2: false reports and detection of the check of E17, with its limits, when the conversions are noisy, the lines of the
columns have a resistance, half of the read noise is new in every inference, or the checksum converter has 8 bits.

Run from the project root:

    python experiments/E16.2/E16_2_conversion.py              (full run)
    python experiments/E16.2/E16_2_conversion.py --smoke      (pipeline check, on the tiles of a smoke run of E17)
    python experiments/E16.2/E16_2_conversion.py --resume results/E16.2/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E16.2/<runstamp>/{config.json, rates.csv,
detection.csv, primary.csv, records/*.npz}, logs/E16.2/E16.2_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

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
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
import E16_1_departures as e161  # noqa: E402
from E17_config import RULES as RULES17, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E16_2_config import CONDITIONS, E161_RUN, E17_RUN, MAIN, NINE_CLAIMS, RATE_CLAIMS, RULES, E162Config  # noqa: E402

EXP = "E16.2"
UI = [[r[0] for r in RULES17].index(r) for r in RULES]
HARM = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
_D = None


class Chain(e161.Chain):
    """E16's array with noisy conversions and lines with a resistance."""
    eps = None

    def settle(self):
        """New converter offsets and the reads of the zero input that go with them."""
        n, s = self.C + self.K, self.c.get("offset", 0.0)
        self.off = s * self.q * self.x.standard_normal(n) if s else np.zeros(n)
        self.zero_c, self.zero_s = 0.0, 0.0
        if self.c.get("zero"):
            y = np.zeros((self.c.get("zero_reads", 1), n))
            cd, ck = self.digit(y[:, :self.C], slice(0, self.C)), self.digit(y[:, self.C:], slice(self.C, None))
            self.zero_c, self.zero_s = (ck * (self.q * self.stp)).mean(axis=0, keepdims=True), self.sums(cd).mean(axis=0, keepdims=True)

    def digit(self, y, col):
        s = self.c.get("out_noise", 0.0)
        if s:
            if isinstance(col, slice):                                        # all data columns or all checksum columns
                n = self.x.standard_normal(y.shape)
                self.eps = {**(self.eps or {}), col.start: n}
            else:                                                             # a faulty column: the noise of its healthy conversion
                n = self.eps[0][:, col] if col < self.C else self.eps[self.C][:, col - self.C]
            y = y + s * self.q * n
        return super().digit(y, col)

    def read(self, t):
        S, d = super().read(t), self.c.get("line", 0.0)
        if d:
            i = np.arange(1, self.R + 1, dtype=float)
            near = np.minimum.outer(i, i)                                     # shared length of the line of two rows, row 1 next to the converter
            mean = 0.5 * float(self.arr["gp"].mean() + self.arr["gn"].mean())
            r = d / (mean * i.sum())
            for g, u, v in (("Gp", "Rp", "vp"), ("Gn", "Rn", "vn")):
                f = 1.0 - r * (near @ S[u])
                S[g], S[u], S[v] = S[g] * f, S[u] * f, S[v] * f * f
        return S


def tile_job(bi, b, e, e17c, e15, e14, run17, lim):
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0
    K, w, nw, seed17 = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window, e17c.seed_base
    L = [lim[r, b[0].split(".")[0]] for r in RULES]
    H = np.zeros((len(CONDITIONS), len(RULES), len(e.t), e.chips, nw, K), np.float32)
    F = np.zeros((len(CONDITIONS), len(RULES), len(e.t), e.chips, nw, len(FAULTS)), np.float32)
    for c in range(e.chips):
        P = np.load(run17 / "partial" / f"use_{c}.npz")
        for ci, (_, cond) in enumerate(CONDITIONS):
            ec = dataclasses.replace(e15, adc_bits_ck=cond.get("ck_bits", e15.adc_bits_ck))
            A = Chain(Wb, Xd, cond, ec, e14, E9Config(), E16Config(), np.random.SeedSequence([seed17, 1, 1, bi, c]), np.random.SeedSequence([e.seed_base, 1, bi, c, ci]))
            fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed17), dataclasses.replace(E142Config(), seed_base=seed17))
            k0 = None
            for ti, t in enumerate(e.t):
                i17 = e17c.t.index(t)
                A.base = A.rng = np.random.default_rng(np.random.SeedSequence([seed17, 2, 1, bi, c, i17]))     # E17's read states
                Xs, X = P[f"store_{i17}_{bi}"] / 255.0, P[f"use_{i17}_{bi}"] / 255.0
                Xl, Xt = Xs[:e15.n_learn], Xs[e15.n_learn:]
                k = A.renew(max(t / 2.0, 1.0), Xl, Xt)
                k0 = k0 or k
                S, k = A.use(t, Xl, Xt, k)
                cs, s, cd, ck, z = A.healthy(X, S, False)
                fc, fs = A.faulty(X, S, False, z, cd, ck, fp)
                h, f = A.statistics(X, cs, s, k, slice(None)), A.statistics(X, fc, fs, k, slice(fp["g"], fp["g"] + 1))
                q = e17.spreads(k, k0)
                for r, ui in enumerate(UI):
                    for u, div, dst in ((h[e17.OI[ui]], q[ui], H), (f[e17.OI[ui]], q[ui, fp["g"]], F)):
                        a, m = e15m.window_mr(u / div, w)
                        dst[ci, r, ti, c] = np.maximum(a / L[r][0], np.sqrt(m / L[r][1]))
                A.cool()
    return {"healthy": H, "faulty": F}


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir, lim = arg
    out = Path(run_dir) / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(i, b, e, e17c, e15, e14, Path(run17), lim)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, e, blocks, tiles, checks):
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(blocks))]
    su, layer = np.array([b[0].split(".")[0] for b in blocks]), [b[0] for b in blocks]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    rows_r, rows_d, V = [], [], {}
    for ci, r, ti in np.ndindex(len(CONDITIONS), len(RULES), len(e.t)):
        name = CONDITIONS[ci][0]
        base = {"condition": name, "rule": RULES[r], "t_rel": e.t[ti]}
        v = np.array([(z["healthy"][ci, r, ti] > 1.0).mean() for z in R])
        st = np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
        V["rate", name, RULES[r], ti] = st @ (ck / ck.sum())
        for part, x in [(s, st[:, i]) for i, s in enumerate(stages)] + [("network", V["rate", name, RULES[r], ti])]:
            est, lo, hi = e17.interval(x, e.level)
            rows_r.append({**base, "part": part, "windows_reported": est, "lo": lo, "hi": hi, "largest_tile": float(v[su == part].max() if part in stages else v.max())})
        D = np.stack([(z["faulty"][ci, r, ti] > 1.0).mean(axis=(0, 1)) for z in R])
        for f, x in [(f, D[:, i]) for i, f in enumerate(FAULTS)] + [("nine", D[:, HARM].mean(axis=1))]:
            V[f, name, RULES[r], ti] = (W @ (tw * x)) / (W @ tw)
            est, lo, hi = e17.interval(V[f, name, RULES[r], ti], e.level)
            rows_d.append({**base, "fault": f, "tiles": est, "lo": lo, "hi": hi})
    tp, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    claims = [(f"windows of healthy groups reported over the network, {MAIN}, {c} minus base, {at}", V["rate", c, MAIN, tp] - V["rate", "base", MAIN, tp]) for c in RATE_CLAIMS]
    claims += [(f"nine faults by tiles, {MAIN}, {c} minus base, {at}", V["nine", c, MAIN, tp] - V["nine", "base", MAIN, tp]) for c in NINE_CLAIMS]
    p, prim = [e17.p_value(v) for _, v in claims], []
    for i, ((what, v), a, b) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{i + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("rates", rows_r), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_r, rows_d, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E16.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E162Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=2, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E16.2/E16_2_protocol.md", "E16.2/independent/e162_check.py",
                                        "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16/E16_nonideal.py", "E16/E16_config.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")) + [run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E16.2: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_2": dataclasses.asdict(e), "e17_run": run17.name, "conditions": CONDITIONS, "rules": RULES, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CONDITIONS)} conditions, {len(RULES)} rules, {len(e.t)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, lim = J["blocks"]["use"], limits17(run17, RULES, "stage")
    _D = e17.Design(e17c, e14, e15)
    pooled([("tile", i, b, e, e17c, e15, e14, str(run17), str(run_dir), lim) for i, b in enumerate(use)], e, log, t0, worker)
    rows_r, rows_d, prim = tables(run_dir, e, use, J["tiles"], J["checks"])
    again, old = tile_job(0, use[0], e, e17c, e15, e14, run17, lim), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    ref = ROOT / E161_RUN / "records"
    if not args.smoke and ref.exists():
        tot = bad = 0
        for b in range(len(use)):
            x, y = np.load(run_dir / "records" / f"tile_{b}.npz"), np.load(ref / f"tile_{b}.npz")
            for k_ in ("healthy", "faulty"):
                tot, bad = tot + x[k_][0].size, bad + int((x[k_][0] != y[k_][0]).sum())
        log.info("R0: window values under base equal E16.1's: %d values, %d differ", tot, bad)
    for r in rows_r:
        if r["part"] == "network" and r["rule"] == MAIN and r["t_rel"] == e.t_primary:
            nine = next(x for x in rows_d if (x["condition"], x["rule"], x["t_rel"], x["fault"]) == (r["condition"], MAIN, e.t_primary, "nine"))
            log.info("%s: windows of healthy groups reported %.4f (%.4f to %.4f), nine faults %.3f", r["condition"], r["windows_reported"], r["lo"], r["hi"], nine["tiles"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
