#!/usr/bin/env python3
"""E16.6: the exponents of all devices change after the first day, which the law and the limits of the band do not know: drift that stops, drift that is half as fast
again, and a new exponent for every device, in the ResNet-18 (arrays of E16.5) and in the transformer (arrays of E18.7).

Run from the project root:

    python experiments/E16.6/E16_6_late_drift.py              (full run)
    python experiments/E16.6/E16_6_late_drift.py --smoke      (pipeline check: few tiles and chips, t0 and 10^4 t0)
    python experiments/E16.6/E16_6_late_drift.py --resume results/E16.6/<runstamp>

Needs the runs named in the configuration, the weights in data/E14 and data/E18 and a C compiler. Outputs per run: results/E16.6/<runstamp>/{config.json, rates.csv,
kept.csv, detection.csv, nine.csv, primary.csv, resnet/records/*.npz, vit/records/*.npz}, logs/E16.6/E16.6_<runstamp>.log.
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
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E16_2_conversion as e162  # noqa: E402
import E16_5_more_arrays as e165  # noqa: E402
from E16_5_config import E165Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_7_departures as e187  # noqa: E402
from E18_7_config import E187Config  # noqa: E402
from E16_6_config import CLAIMS, CONDITIONS, DAY, E16_5_RUN, E17_RUN, E18_7_RUN, E18_RUN, SHARES, WIDTHS, E166Config  # noqa: E402

EXP = "E16.6"


class Late:
    """The device statistics of a model with exponents that change after the first day."""

    def __init__(self, dev, arr, late, new):
        self.dev, self.late, self.new = dev, late, {id(arr[k]): v for k, v in new.items()}

    def __getattr__(self, name):
        return getattr(self.dev, name)

    def drifted(self, g, nu, t):
        if t <= DAY:
            return self.dev.drifted(g, nu, t)
        after = self.new[id(nu)] if self.late == "new" else self.late * nu
        return g * DAY ** (-nu) * (float(t) / DAY) ** (-after)


def lately(base):
    """The array class of a network with this change; the new exponents come from the generator that the earlier departures used, before anything else of it is used
    at an age."""
    class Chain(base):
        def __init__(self, *a):
            super().__init__(*a)
            late = self.c.get("late")
            if late is None:
                return
            new = {}
            if late == "new":
                tp, V = self.arr["gt_p"], np.concatenate([self.w_data(), self.U / (1.0 - self.g_min)], axis=1)
                z = self.x.standard_normal((2,) + tp.shape)
                new = {"nup": self.dev.drift_nu(tp, z[0]), "nun": self.dev.drift_nu(self.g_min + (1.0 - self.g_min) * np.maximum(-V, 0.0), z[1])}
            self.dev = Late(self.dev, self.arr, late, new)

        def w_data(self):
            return self.given_w
    return Chain


class ResNet(lately(e162.Chain)):
    def __init__(self, Wb, *a):
        self.given_w = Wb
        super().__init__(Wb, *a)


class Transformer(lately(e187.Chain)):
    def __init__(self, chip, block, *a):
        self.given_w = chip.D.V[block[0]][block[1]:block[1] + 128, block[2]:block[2] + block[3]]
        super().__init__(chip, block, *a)


def prepare(e):
    """Puts the conditions and the arrays of this experiment into the modules of E16.5 and E18.7, whose jobs and tables are used unchanged."""
    e165.CASES = tuple((EXP, j, n, c, None) for j, (n, c) in enumerate(CONDITIONS))
    e165.e162, e165.E162 = types.SimpleNamespace(Chain=ResNet), types.SimpleNamespace(seed_base=e.seed_base)
    e165.IMAGES, e165.OWN, e165.MODELS_OWN, e165.SHARES = (), {}, (), dict(SHARES)
    e165.SETTINGS = [(w, s) for w in WIDTHS for s in SHARES]
    e187.CONDITIONS, e187.DEFINED = tuple((EXP, n) for n, _ in CONDITIONS), {EXP: dict(CONDITIONS)}
    e187.CASES, e187.IMAGES, e187.OWN, e187.MODELS_OWN = e187.CONDITIONS, (), {}, ()
    e187.Chain = Transformer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E16.6")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E166Config()
    if args.smoke:
        e = dataclasses.replace(e, t=(1.0, 1e4), resnet_chips=(4, 8), vit_chips=1, n_boot=100)
    r5, r7, r18 = ROOT / E16_5_RUN, ROOT / E18_7_RUN, ROOT / E18_RUN
    names = json.loads((r5 / "config.json").read_text(encoding="utf-8"))["plan"]["runs"]
    runs = {k: ROOT / "results" / k / names[k] for k in ("E17", "E17.2", "E16.1", "E16.2")}
    e17c, e15, e14 = plan17(ROOT / E17_RUN)
    own = ("E16.6/E16_6_late_drift.py", "E16.6/E16_6_config.py", "E16.6/E16_6_protocol.md", "E16.6/independent/e166_check.py", "E16.5/E16_5_more_arrays.py", "E16.5/E16_5_config.py", "E18.7/E18_7_departures.py", "E18.7/E18_7_config.py",
           "E16/E16_nonideal.py", "E16/E16_config.py", "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E16.3/E16_3_computed_width.py", "E17.2/E17_2_band_width.py", "E17.7/E17_7_tile_median.py",
           "E17.8/E17_8_shared_converter.py", "E17.10/E17_10_renewal_interval.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in (r5, r7, r18, *(runs[k] for k in ("E17", "E17.2")))] + [ROOT / "results" / "E17.8" / names["E17.8"] / "references.csv", runs["E17"] / "partial" / "blocks.json", runs["E17"] / "partial" / "design.npz"]
                           + [runs["E17"] / "partial" / f"use_{c}.npz" for c in e.resnet_chips if c < 8] + [runs["E17.2"] / "partial" / f"chip_{c}.npz" for c in e.resnet_chips if c >= 8] + sorted((runs["E17"] / "records").glob("cal_*.npz"))
                           + sorted((runs["E17.2"] / "records").glob("*.npz")) + [p for d in ("partial", "records") for p in sorted((r18 / d).glob("*.npz"))]
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")] + [ROOT / "data" / "E14" / "weights_hwa.npz"])
    if None in h0.values() and not args.smoke:
        print("E16.6: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_6": {k: v for k, v in dataclasses.asdict(e).items() if k != "workers"}, "day": DAY, "conditions": CONDITIONS, "shares": SHARES, "widths": WIDTHS, "claims": CLAIMS,
                                  "runs": [E16_5_RUN, E18_7_RUN, E17_RUN, E18_RUN], "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CONDITIONS)} conditions, {len(e.t)} ages, both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    dirs = {n: run_dir / n for n in ("resnet", "vit")}
    for d in dirs.values():
        (d / "records").mkdir(parents=True, exist_ok=True)
    prepare(e)
    rows, V = {k: [] for k in ("rates", "kept", "detection", "nine")}, {}

    # ResNet-18, arrays of E16.5
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, dev = [tuple(b) for b in J["blocks"]["use"]], [tuple(b) for b in J["blocks"]["dev"]]
    first = {}
    for i, b in enumerate(use):
        first.setdefault(b[0].split(".")[0], []).append(i)
    ids = sorted(i for v in first.values() for i in v[:2]) if args.smoke else list(range(len(use)))
    e5 = dataclasses.replace(E165Config(), seed_base=e.seed_base, t=e.t, chips=e.resnet_chips, n_boot=e.n_boot, workers=e.workers)
    e165._D, e165._LAWS = e17.Design(e17c, e14, e15), {}
    with open(ROOT / "results" / "E17.8" / names["E17.8"] / "references.csv", newline="", encoding="utf-8") as fh:
        caps = {r["stage"]: float(r["cap"]) for r in csv.DictReader(fh)}
    lims = e165.set_limits(dirs["resnet"], runs["E17"], e5, dev)
    common = (e17c, e15, e14, runs, dirs["resnet"], {k: v[0] for k, v in lims.items()}, caps)
    log.info("ResNet-18 ready (%.0f s)", time.perf_counter() - t0)
    pooled([("tile", i, use, e5, e5.chips, e165.CASES, *common, dirs["resnet"]) for i in ids], e, log, t0, e165.worker)
    at, chips, off = [E165Config().t.index(t) for t in e.t], [E165Config().chips.index(c) for c in e.resnet_chips], [0.0, 0.0]
    for i in ids:
        z, old = np.load(dirs["resnet"] / "records" / f"tile_{i}.npz"), np.load(r5 / "records" / f"tile_{i}.npz")
        for q, k in enumerate(("healthy", "ms")):
            off[q] = max(off[q], float(np.abs(z[k][0].astype(float) - old[k][0][at][:, chips].astype(float)).max()))
    log.info("R0: ResNet-18, condition base against E16.5, largest difference: windows %.1e, mean squares %.1e", *off)
    again, z = e165.tile_job(ids[0], use, e5, e5.chips, e165.CASES, *common), np.load(dirs["resnet"] / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: ResNet-18, first tile computed again, every record equal: %s", all(np.array_equal(v, z[k], equal_nan=k == "faulty") for k, v in again.items()))
    rates, kept, _, seen, v5 = e165.tables(dirs["resnet"], e5, e165.CASES, use, ids, J, lims, caps)
    rows["rates"] += [{"network": "resnet", **{k: r[k] for k in ("condition", "width", "limits", "t_rel", "part", "windows_reported", "lo", "hi")}} for r in rates]
    rows["kept"] += [{"network": "resnet", **{k: v for k, v in r.items() if k != "run"}} for r in kept]
    rows["detection"] += [{"network": "resnet", **{k: r[k] for k in ("condition", "width", "limits", "t_rel", "fault", "tiles", "lo", "hi")}} for r in seen if r["fault"] != "nine"]
    rows["nine"] += [{"network": "resnet", **{k: r[k] for k in ("condition", "width", "limits", "t_rel")}, "nine_tiles": r["tiles"], "lo": r["lo"], "hi": r["hi"]} for r in seen if r["fault"] == "nine"]
    for n, _ in CONDITIONS:
        V["resnet", n] = v5[EXP, n, "median", "quarter", "network"]

    # transformer, arrays of E18.7
    e7 = dataclasses.replace(E187Config(), seed_base=e.seed_base, t=e.t, chips=e.vit_chips, n_boot=e.n_boot, workers=e.workers)
    e18._LIB = e18.compiled()
    e187._D = e18._D = e18.Design(e187.C18, e14, e15)
    e187._LAWS = {}
    dv, uv = e187._D.tiles()
    picked = list(range(0, len(uv), 10 if args.smoke else 1))
    pooled([("tile", f"tile_{b}", b, uv, e7, e15, e14, e7.chips, dirs["vit"]) for b in picked], e, log, t0, e187.worker)
    off, at = [0.0, 0.0], [E187Config().t.index(t) for t in e.t]
    for b in picked:
        z, old = np.load(dirs["vit"] / "records" / f"tile_{b}.npz"), np.load(r7 / "records" / f"tile_{b}.npz")
        for q, k in enumerate(("healthy", "ms")):
            off[q] = max(off[q], float(np.abs(z[k][0].astype(float) - old[k][0][at][:, :e.vit_chips].astype(float)).max()))
    log.info("R0: transformer, condition base against E18.7, largest difference: windows %.1e, mean squares %.1e", *off)
    again, z = e187.tile_job(picked[0], uv, e7, e15, e14, e7.chips), np.load(dirs["vit"] / "records" / f"tile_{picked[0]}.npz")
    log.info("R2: transformer, first tile computed again, every record equal: %s", all(np.array_equal(v, z[k]) for k, v in again.items()))
    e187.tables_of(dirs["vit"], dv, uv, picked, e7, e14)
    pooled([("case", f"case_{i}", i, picked, dv, uv, e7, e14, dirs["vit"], dirs["vit"]) for i in range(len(CONDITIONS))], e, log, t0, e187.worker)
    for i, (n, _) in enumerate(CONDITIONS):
        z = np.load(dirs["vit"] / "records" / f"case_{i}.npz")
        for k, v in json.loads(str(z["rows"])).items():
            rows[k] += [{"network": "vit", **{a: b for a, b in r.items() if a != "run"}} for r in v]
        V["vit", n] = z["largest|median|quarter"]

    rows["primary"] = e1710.claims_table([(f"{net}, {c}: largest over the ages of the healthy windows reported over the network, minus {e.level_kept:g}, width median, limits quarter", V[net, c] - e.level_kept) for net, c in CLAIMS], e)
    for name, x in rows.items():
        keys = list(dict.fromkeys(k for r in x for k in r))
        net14.write_csv(run_dir / f"{name}.csv", [{k: r.get(k, "") for k in keys} for r in x])
    for r in rows["kept"]:
        if r["part"] == "network" and r["limits"] == "quarter":
            log.info("%s %s, width %s: largest rate %.4f (%.4f to %.4f) at %g t0, 1 %% %s", *(r[k] for k in ("network", "condition", "width", "largest_rate", "lo", "hi", "at_t_rel", "every_age")))
    for r in rows["nine"]:
        if r["t_rel"] >= e.t_primary:
            log.info("nine faults, %s %s, %s, %s, t/t0 %g: %.4f (%.4f to %.4f)", *(r[k] for k in ("network", "condition", "width", "limits", "t_rel", "nine_tiles", "lo", "hi")))
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
