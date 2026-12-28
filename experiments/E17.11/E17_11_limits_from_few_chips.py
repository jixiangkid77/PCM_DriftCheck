#!/usr/bin/env python3
"""E17.11: false reports and detection when the limits of the band come from one, two, four or eight development chips, in both networks.

Run from the project root:

    python experiments/E17.11/E17_11_limits_from_few_chips.py

Needs the records of E17, E17.2, E17.6 and E18. No array is simulated. Outputs per run: results/E17.11/<runstamp>/{config.json, choices.csv,
summary.csv}, logs/E17.11/E17.11_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import itertools  # noqa: E402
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
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import plan17, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E17_11_config import E172_RUN, E176_RUN, E17_RUN, E18_RUN, SHARES, SIZES, WIDTHS, E1711Config  # noqa: E402

EXP, NINE = "E17.11", [i for i, f in enumerate(FAULTS) if f in e17.HARM]
AI, UI, O = [x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk"), band.OFFSETS.index("p1")


def resnet(e):
    J = json.loads((ROOT / E17_RUN / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use = J["blocks"]["dev"], J["blocks"]["use"]
    cal = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][AI, UI][..., :2] for b in range(len(dev))]
    rec = []
    for b in range(len(use)):
        z = [np.load(ROOT / r / "records" / f"tile_{b}.npz") for r in (E172_RUN, E176_RUN)]
        rec.append({"healthy": np.concatenate([x["healthy"][O][..., :2] for x in z], axis=1), "faulty": np.concatenate([x["faulty"][O][..., :2] for x in z], axis=1),
                    "ms": np.concatenate([x["ms"][O] for x in z], axis=1), "rho": np.concatenate([x["rho"][O, 1] for x in z], axis=1), "group": np.concatenate([x["group"] for x in z])})
    part, layer = [b[0].split(".")[0] for b in use], [b[0] for b in use]
    checks = {s: J["checks"][s] for s in dict.fromkeys(part)}
    return {"cal": cal, "dev": [b[0].split(".")[0] for b in dev], "rec": rec, "part": part, "weight": checks, "tiles": [J["tiles"][n] / layer.count(n) for n in layer]}


def transformer(e):
    """The limits are set per kind of matrix, and the kinds count by their group checks per image (E18)."""
    _, e15, e14 = plan17(ROOT / E17_RUN)
    e18._LIB = e18.compiled()
    D, d = e18.Design(E18Config(), e14, e15), ROOT / E18_RUN / "records"
    dev, use = D.tiles()
    part, layer = [e18.kind_of(b[0]) for b in use], [b[0] for b in use]
    checks = {k: sum(math.ceil(D.M0[n].shape[0] / 128) * math.ceil(D.M0[n].shape[1] / e14.m) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and e18.kind_of(n) == k) for k in dict.fromkeys(part)}
    rec = []
    for b in range(len(use)):
        z = np.load(d / f"use_{b}.npz")
        rec.append({"healthy": z["healthy"][0], "faulty": z["faulty"][0], "ms": z["ms"][0], "rho": z["rho"][0], "group": z["group"]})
    return {"cal": [np.load(d / f"dev_{b}.npz")["healthy"][0, 0] for b in range(len(dev))], "dev": [e18.kind_of(b[0]) for b in dev], "rec": rec, "part": part, "weight": checks, "tiles": [(D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) / layer.count(n) for n in layer]}


def statistics(N, e):
    """(width, age) -> per part the healthy windows and those with one of the nine faults, over the width in use, sorted by nothing; tiles kept apart."""
    out = {}
    for width in WIDTHS:
        for ti in range(len(e.t)):
            H, F = [], []
            for r in N["rec"]:
                q = e177.inverse(width, r["ms"][ti], r["ms"][0], r["rho"][ti])
                g = q[np.arange(len(q)), r["group"]]
                H.append((r["healthy"][ti] * np.stack([q, q * q], axis=-1)[:, None]).reshape(-1, 2))
                F.append(r["faulty"][ti][:, :, NINE] * np.stack([g, g * g], axis=-1)[:, None, None])
            out[width, e.t[ti]] = H, F
    return out


def rates(N, S, L, e):
    """False reports over the network and mean share of the nine faults found, for one set of limits per part."""
    H, F = S
    hit = lambda x, l: (x[..., 0] > l[0]) | (x[..., 1] > l[1])  # noqa: E731,E741
    h = np.array([hit(x, L[p]).mean() for x, p in zip(H, N["part"])])
    f = np.array([hit(x, L[p]).mean() for x, p in zip(F, N["part"])])
    part, w = np.array(N["part"]), N["weight"]
    return sum(w[p] * h[part == p].mean() for p in w) / sum(w.values()), float(np.average(f, weights=N["tiles"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.11")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E1711Config()
    sizes = SIZES[-1:] if args.smoke else SIZES
    h0 = net14.file_hashes([ROOT / "experiments" / n for n in ("E17.11/E17_11_limits_from_few_chips.py", "E17.11/E17_11_config.py", "E17.11/E17_11_protocol.md", "E17.11/independent/e1711_check.py", "E17.7/E17_7_tile_median.py", "E17.2/E17_2_band_width.py",
                                                              "E17/E17_running_network.py", "E18/E18_second_network.py", "E18/E18_config.py")] + [ROOT / r / "config.json" for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN)])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.11: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_11": dataclasses.asdict(e), "runs": [E17_RUN, E172_RUN, E176_RUN, E18_RUN], "sizes": sizes, "shares": SHARES, "widths": WIDTHS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(sizes)} numbers of development chips, two networks")
    if run_dir is None:
        return 1
    t0, rows, found = time.perf_counter(), [], []
    for net, get in (("resnet", resnet), ("vit", transformer)):
        N = get(e)
        S = statistics(N, e)
        for n in sizes:
            for chosen in itertools.combinations(range(e.chips), n):
                for share, alpha in SHARES.items():
                    L = {}
                    for p in N["weight"]:
                        x = np.concatenate([c[list(chosen)].reshape(-1, 2) for c, q in zip(N["cal"], N["dev"]) if q == p])
                        L[p] = [float(np.quantile(x[:, k], 1.0 - alpha, method="inverted_cdf")) for k in (0, 1)]
                    for (width, t), s in S.items():
                        a, b = rates(N, s, L, e)
                        rows.append({"network": net, "development_chips": n, "arrays": n * len(N["cal"]), "chosen": " ".join(map(str, chosen)), "limits": share, "width": width, "t_rel": t, "windows_reported": a, "nine_tiles": b})
        log.info("%s: %d tiles for the limits, %d for the evaluation (%.0f s)", net, len(N["cal"]), len(N["rec"]), time.perf_counter() - t0)
    for net, n, share, width, t in itertools.product(("resnet", "vit"), sizes, SHARES, WIDTHS, e.t):
        q = [r for r in rows if (r["network"], r["development_chips"], r["limits"], r["width"], r["t_rel"]) == (net, n, share, width, t)]
        a, b = (np.array([r[k] for r in q]) for k in ("windows_reported", "nine_tiles"))
        found.append({"network": net, "development_chips": n, "arrays": q[0]["arrays"], "choices": len(q), "limits": share, "width": width, "t_rel": t, "mean": float(a.mean()), "lowest": float(a.min()), "highest": float(a.max()),
                      "choices_above_level": float((a > e.level).mean()), "nine_mean": float(b.mean()), "nine_lowest": float(b.min()), "nine_highest": float(b.max())})
    net14.write_csv(run_dir / "choices.csv", rows)
    net14.write_csv(run_dir / "summary.csv", found)
    if not args.smoke or 8 in sizes:
        for net, run, rule in (("resnet", ROOT / E176_RUN, "probe_law"), ("vit", ROOT / E18_RUN, "law")):
            for name, col, mine in (("rates", "windows_reported", "mean"), ("nine", "nine_tiles" if net == "resnet" else "nine", "nine_mean")):
                with open(run / f"{name}.csv", newline="", encoding="utf-8") as fh:
                    ref = {(r["limits"], float(r["t_rel"])): float(r[col]) for r in csv.DictReader(fh) if r["rule"] == rule and r.get("chips", "all") == "all" and r.get("part", "network") == "network"}
                d = [abs(r[mine] - ref[r["limits"], r["t_rel"]]) for r in found if r["network"] == net and r["development_chips"] == 8 and r["width"] == "law" and (r["limits"], r["t_rel"]) in ref]
                log.info("R0: %s, all eight chips, law: %d values against %s.csv of %s, largest difference %.1e", net, len(d), name, run.parent.name, max(d) if d else float("nan"))
    for r in found:
        if r["width"] == "law":
            log.info("%s, %d chips (%d arrays, %d choices), limits %s, t/t0 %g: healthy windows reported %.4f, from %.4f to %.4f; nine faults %.3f, from %.3f to %.3f", r["network"], r["development_chips"], r["arrays"], r["choices"], r["limits"], r["t_rel"],
                     r["mean"], r["lowest"], r["highest"], r["nine_mean"], r["nine_lowest"], r["nine_highest"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
