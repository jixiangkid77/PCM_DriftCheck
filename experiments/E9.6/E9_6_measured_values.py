#!/usr/bin/env python3
"""E9.6: programming spread, drift exponent and loss of conductance of the three device models beside values measured by others.

Run from the project root:

    python experiments/E9.6/E9_6_measured_values.py              (full run)
    python experiments/E9.6/E9_6_measured_values.py --smoke      (pipeline check)

Outputs per run: results/E9.6/<runstamp>/{config.json, levels.csv, comparison.csv}, logs/E9.6/E9.6_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
from pcm_drift.devices import MODELS  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import start  # noqa: E402
from E9_6_config import ELEVEN, FOUR, LEVELS, MEASURED, MODELS_USED, E96Config  # noqa: E402

EXP = "E9.6"
INPUTS = [f"experiments/E9.6/{f}" for f in ("E9_6_measured_values.py", "E9_6_config.py", "E9_6_protocol.md", "independent/e96_check.py")] + ["src/pcm_drift/devices.py"]


def level(dev, mi, li, g, e):
    """One target: spread after programming, drift exponents, and mean and spread of the reads at the later times (hours after t0, then ages)."""
    r = np.random.default_rng(np.random.SeedSequence([e.seed, mi, li]))
    gp = dev.program(np.full(e.devices, g), r.standard_normal(e.devices))
    nu = dev.drift_nu(np.full(e.devices, g), r.standard_normal(e.devices))
    first = dev.drifted(gp, nu, 1.0)
    row = {"model": dev.name, "g_over_gmax": g, "sd_programmed_uS": gp.std() * dev.g_max_uS, "sd_programmed_pct_of_gmax": 100 * gp.std(), "sd_programmed_pct_of_g": 100 * gp.std() / g if g else "",
           "nu_mean": nu.mean(), "nu_sd": nu.std(), "nu_sd_over_mean": nu.std() / nu.mean()}
    for name, t in [(f"{h:g}h", 1.0 + 3600.0 * h / dev.t0_s) for h in e.hours] + [(f"{t:g}t0", t) for t in e.t_rel]:
        G = dev.drifted(gp, nu, t)
        x = dev.read(gp, G, t, r.standard_normal(e.devices))
        row[f"decrease_pct_{name}"], row[f"spread_pct_{name}"] = 100 * (1 - G.mean() / first.mean()), 100 * x.std() / x.mean()
    return row


def model_value(rows, quantity, levels):
    """The quantity of a line of MEASURED for one model. rows: levels.csv of the model, by target."""
    R = [rows[g] for g in (ELEVEN if levels == "eleven" else FOUR if levels == "four" else [FOUR[("1/6", "1/3", "1/2", "2/3").index(levels)]])]
    if quantity == "mean drift exponent":
        return float(np.mean([r["nu_mean"] for r in R]))
    if "standard deviation" in quantity:
        return float((np.median if quantity.startswith("median") else np.max)([r["sd_programmed_pct_of_gmax"] for r in R]))
    if quantity.startswith("spread after programming"):
        return R[0]["sd_programmed_pct_of_g"]
    return max(r["decrease_pct_14h" if "decrease" in quantity else "spread_pct_14h"] for r in R)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.6")
    args = ap.parse_args()
    args.resume = None
    e = E96Config()
    if args.smoke:
        e = dataclasses.replace(e, devices=20_000)
    h0 = net14.file_hashes([ROOT / x for x in INPUTS])
    if None in h0.values() and not args.smoke:
        print("E9.6: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e9_6": dataclasses.asdict(e), "models": MODELS_USED, "levels": LEVELS, "measured": MEASURED, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(MODELS_USED)} models, {len(LEVELS)} levels, {e.devices} devices each")
    t0 = time.perf_counter()
    rows = {m: {g: level(MODELS[m], mi, li, g, e) for li, g in enumerate(LEVELS)} for mi, m in enumerate(MODELS_USED)}
    net14.write_csv(run_dir / "levels.csv", [r for m in rows.values() for r in m.values()])
    out = []
    for src, doi, what, lv, lo, hi, unit in MEASURED:
        v = {m: model_value(rows[m], what, lv) for m in MODELS_USED}
        out.append({"source": src, "doi": doi, "quantity": what, "levels": lv, "measured_lo": lo, "measured_hi": hi, "unit": unit, **v})
        log.info("%s, %s: measured %s %s; %s", src, what, f"up to {hi}" if lo == "" else hi, unit, ", ".join(f"{m} {x:.3g}" for m, x in v.items()))
    net14.write_csv(run_dir / "comparison.csv", out)
    log.info("R2: first level computed again, equal: %s", level(MODELS[MODELS_USED[0]], 0, 0, LEVELS[0], e) == rows[MODELS_USED[0]][LEVELS[0]])
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
