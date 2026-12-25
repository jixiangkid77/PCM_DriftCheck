#!/usr/bin/env python3
"""E6.8: which stuck-at faults of the registers of E6.7's checker change a report, judged window by window, and which of them
a self-test finds whose windows follow one another as in use.

Run from the project root (needs Icarus Verilog and the run of E17 with its files in partial/):

    python experiments/E6.8/E6_8_register_faults.py              (full run)
    python experiments/E6.8/E6_8_register_faults.py --smoke      (pipeline check, on a smoke run of E17)

Outputs per run: results/E6.8/<runstamp>/{config.json, sound.csv, registers.csv, missed.csv, <stage>/}, logs/E6.8/E6.8_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import E14_1_probe_rules as e141  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, start  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E6_6_window_checker import design, h  # noqa: E402
from E6_7_config import SELF_TEST, E67Config  # noqa: E402
import E6_7_stage_checker as e67  # noqa: E402
from E6_8_config import E17_RUN, SHARES, WINDOWS, E68Config  # noqa: E402

EXP = "E6.8"


def self_test(a, b, p_codes, L, w, shares):
    """E6.7's windows with other shares of the limits: residuals (windows x inferences x groups), mean input codes, reports
    expected."""
    amp0, out, amps = (int(p_codes.sum()) + 64) >> 7, [], []
    for kind, _, sign, past in SELF_TEST:
        amps.append(2 ** w.wa - 1 - amp0 if kind == "square" else amp0)
        z = e67.self_test_values(kind, shares[int(past)], sign, L, w)
        out.append(np.rint((z[:, None] * 2.0 ** w.fa + amps[-1] * b[None]) / a[None]))
    top = 2 ** (w.bd + w.logm) - 1
    return np.clip(np.array(out), -top, top).astype(np.int64), amps, [x[3] for x in SELF_TEST]


def sound_job(arg):
    """Groups of a tile that pass each self-test without a fault in the checker, every chip and age."""
    bi, b, e, w, e17c, e15, e14, run17 = arg
    L, rows = e67.float_limits(run17)[b[0].split(".")[0]], []
    lim = e67.int_limits(L, w)
    for c in range(min(e.chips, e17c.chips)):
        for r in e67.streams(bi, b, c, [t for t in e.t if t in e17c.t], e17c, e15, e14, run17):
            a, b_ = design(r["s"], r["P"], r["p"], w)
            for sh in SHARES:
                R, amps, want = self_test(a, b_, r["p"], L, w, sh)
                ok = np.array([np.logical_or(*e67.passed(R[i], np.full(w.window, amps[i]), a, b_, lim, w)).any(axis=0) == want[i] for i in range(len(want))])
                rows.append({"tile": bi, "stage": b[0].split(".")[0], "chip": c, "t_rel": r["t"], "silent": sh[0], "reported": sh[1], "groups": len(a),
                             "passed": int(ok.all(axis=0).sum())})
    return rows


def stream(r, e, w):
    """Residuals of the windows of WINDOWS, inferences in the order of the tile."""
    n, K, m = w.window, r["ck"].shape[1], 1 << w.logm
    N, cd = r["N"][:len(WINDOWS) * n, :K].copy(), r["cd"].astype(np.int64)
    j, rng = np.arange(K) * m + r["j1"], np.random.default_rng(np.random.SeedSequence([e.seed, K]))
    for i, f in enumerate(WINDOWS):
        s, old = slice(i * n, (i + 1) * n), cd[i * n:(i + 1) * n][:, j]
        if f.startswith("adc_"):
            N[s] -= e141.stuck_code(old, *map(int, f.split("_")[1:])) - old
        elif f.startswith("flip_"):
            at = rng.integers(0, n, K), np.arange(K)
            u = (old[at] & 255) ^ (1 << int(f[5]))
            N[i * n + at[0], at[1]] -= np.where(u > 127, u - 256, u) - old[at]
    return N


def fault_job(arg):
    """Vectors of one array, the simulation of every register fault, and the reports of the integer model without one."""
    stage, bi, b, e, w, e17c, e15, e14, run17, rdir = arg
    rdir.mkdir(exist_ok=True)
    r = next(e67.streams(bi, b, 0, [e.fault_t], e17c, e15, e14, run17))
    L = e67.float_limits(run17)[stage]
    lim, (a, b_) = e67.int_limits(L, w), design(r["s"], r["P"], r["p"], w)
    tests = [self_test(a, b_, r["p"], L, w, sh) for sh in SHARES]
    N, n = stream(r, e, w), len(WINDOWS) * w.window
    put = lambda name, v, k: (rdir / name).write_text("\n".join(f"{h(x, k):x}" for x in np.asarray(v).ravel()) + "\n", encoding="utf-8")  # noqa: E731
    (rdir / "coef.hex").write_text("\n".join(e67.coefficients(e67.full(a), e67.full(b_), lim, w)) + "\n", encoding="utf-8")
    put("selftest.hex", e67.full(np.concatenate([t[0] for t in tests])), 13)
    put("expect.hex", [255 * int(x) for t in tests for x in t[2]], 8)
    put("amp.hex", np.r_[[x for t in tests for x in t[1]], r["amp"][:n]], 8)
    put("stream.hex", e67.full(N), 13)
    e67.simulate("tb_registers", ("tb/E6.8/tb_registers.v", "rtl/E6.7/window_checker.v"),
                 [f"-DNSET={len(SHARES)}", f"-DNTEST={len(SELF_TEST)}", f"-DNSTR={n}"], rdir)
    return stage, e67.full(np.logical_or(*e67.passed(N, r["amp"][:n], a, b_, lim, w)).reshape(len(WINDOWS), w.window, -1).any(axis=1))


def faults(run_dir, stage, want, log):
    lines = [x.split() for x in (run_dir / stage / "registers.txt").read_text(encoding="utf-8").splitlines()]
    K, good = want.shape[1], lines[0]
    log.info("%s: without a fault both self-tests pass and the reports equal the integer model: %s", stage,
             good[4] == "1" * len(SHARES) and good[5] == "".join("1" if x else "0" for w in want for x in w[::-1]))
    rows, missed = {}, []
    for x in lines[1:]:
        n = e67.REGISTERS[int(x[0])]
        miss = [i // K for i, (g, y) in enumerate(zip(good[5], x[5])) if g == "1" and y != "1"]
        false = [i // K for i, (g, y) in enumerate(zip(good[5], x[5])) if g == "0" and y != "0"]
        found = [x[4][len(SHARES) - 1 - i] != "1" for i in range(len(SHARES))]
        r = rows.setdefault(n, {"stage": stage, "register": n, "bits": 0, "faults": 0, "miss": 0, "false": 0, "harmful": 0,
                                **{k: 0 for sh in SHARES for k in (f"found_{sh[1]:g}", f"harmful_not_found_{sh[1]:g}", f"miss_not_found_{sh[1]:g}")}})
        for k, v in (("bits", int(x[3]) == 0), ("faults", 1), ("miss", bool(miss)), ("false", bool(false)), ("harmful", bool(miss or false))):
            r[k] += v
        for sh, f in zip(SHARES, found):
            for k, v in (("found", f), ("harmful_not_found", (miss or false) and not f), ("miss_not_found", miss and not f)):
                r[f"{k}_{sh[1]:g}"] += bool(v)
        if (miss or false) and not found[-1]:
            missed.append({"stage": stage, "register": n, "group": int(x[1]), "bit": int(x[2]), "stuck_at": int(x[3]),
                           "windows_missed": " ".join(sorted({WINDOWS[i] for i in miss})), "windows_false": " ".join(sorted({WINDOWS[i] for i in false}))})
    rows["all"] = {"stage": stage, "register": "all", **{k: sum(r[k] for r in rows.values()) for k in list(rows["a"])[2:]}}
    return list(rows.values()), missed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E6.8")
    args = ap.parse_args()
    args.resume = None
    e, w, run17 = E68Config(), E67Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, chips=1)
    h0 = net14.file_hashes(base_inputs(("E6.8/E6_8_register_faults.py", "E6.8/E6_8_config.py", "E6.8/E6_8_protocol.md", "E6.8/independent/e68_check.py",
                                        "E6.7/E6_7_stage_checker.py", "E6.7/E6_7_config.py", "E6.6/E6_6_window_checker.py", "E6.6/E6_6_config.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [ROOT / "rtl/E6.7/window_checker.v", ROOT / "tb/E6.8/tb_registers.v", run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E6.8: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e6_8": dataclasses.asdict(e), "e6_7": dataclasses.asdict(w), "e17_run": run17.name, "windows": WINDOWS, "shares": SHARES, "self_test": SELF_TEST,
                                  "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(WINDOWS)} windows, {len(SHARES)} self-tests")
    t0 = time.perf_counter()
    blocks = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]
    e67._D = e17.Design(e17c, e14, e15)
    stage = [b[0].split(".")[0] for b in blocks]
    first = [(s, stage.index(s)) for s in STAGES if s in stage]
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=4) as pool:
        rows = [r for x in pool.imap(sound_job, [(i, b, e, w, e17c, e15, e14, run17) for i, b in enumerate(blocks)]) for r in x]
        net14.write_csv(run_dir / "sound.csv", rows)
        for sh in SHARES:
            v = [(r["passed"], r["groups"]) for r in rows if r["silent"] == sh[0]]
            log.info("self-test at %g and %g of the limits: passed by %d of %d sound groups", *sh, sum(x for x, _ in v), sum(x for _, x in v))
        want = dict(pool.imap(fault_job, [(s, i, blocks[i], e, w, e17c, e15, e14, run17, run_dir / s) for s, i in first], chunksize=1))
    reg, miss = [], []
    for s, _ in first:
        a, b = faults(run_dir, s, want[s], log)
        reg, miss = reg + a, miss + b
        r = a[-1]
        log.info("%s: %d of %d faults change a report (%d suppress one, %d add one); not found by the self-test at %g: %d (%d suppress), at %g: %d (%d suppress)", s,
                 r["harmful"], r["faults"], r["miss"], r["false"], SHARES[0][1], r[f"harmful_not_found_{SHARES[0][1]:g}"], r[f"miss_not_found_{SHARES[0][1]:g}"],
                 SHARES[1][1], r[f"harmful_not_found_{SHARES[1][1]:g}"], r[f"miss_not_found_{SHARES[1][1]:g}"])
    net14.write_csv(run_dir / "registers.csv", reg)
    net14.write_csv(run_dir / "missed.csv", miss or [{"stage": "", "register": "", "group": "", "bit": "", "stuck_at": "", "windows_missed": "", "windows_false": ""}])
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
