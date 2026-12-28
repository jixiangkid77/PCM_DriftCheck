#!/usr/bin/env python3
"""E14.9, table added after the run: the loss layer by layer. Every site of a layer counts once; percentile intervals over the tiles of the layer and the 500
images, both drawn anew.

    python experiments/E14.9/E14_9_layers.py results/E14.9/<runstamp>      (writes layers.csv there)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E14_9_transient_cost as m  # noqa: E402


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    p = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["plan"]["e14_9"]
    with (run_dir / "sites.csv").open(encoding="utf-8") as f:
        layer = {int(r["tile"]): r["layer"] for r in csv.DictReader(f)}
    name, chips = np.array(list(layer.values())), [p["first_chip"] + d for d in range(p["chips"])]
    Z = [[np.load(q) for q in sorted((run_dir / "partial").glob(f"use_{c}_*.npz"), key=lambda q: int(q.stem.split("_")[-1]))] for c in chips]
    ref, lab = (np.stack([np.concatenate([z[x] for z in v]) for v in Z]) for x in ("ref", "label"))
    pred = np.stack([np.concatenate([z["pred"] for z in v], axis=-1) for v in Z], axis=2)            # tiles x cases x chips x images
    right, n = ref == lab, ref.shape[1]
    lost, won = right & (pred != lab), ~right & (pred == lab)
    I, rows = np.r_[np.ones((1, n)), np.random.default_rng(np.random.SeedSequence([p["seed_base"], 12])).multinomial(n, np.full(n, 1.0 / n), p["n_boot"])] / n, []  # noqa: E741
    W = m.e17.resamples(name, p["n_boot"], [p["seed_base"], 13]).astype(float)
    for ci, (b, length) in enumerate(m.CASES):
        x = 100.0 * I @ (lost[:, ci].astype(float) - won[:, ci]).mean(axis=1).T                      # replicates x tiles
        for k in dict.fromkeys(name):
            w = W * (name == k)
            rows.append({"bit": b, "inputs": length or "image", "layer": k, "tiles": int((name == k).sum()), "pairs": int((name == k).sum()) * ref.size, "right_to_wrong_images": int(lost[name == k, ci].sum()),
                         "wrong_to_right_images": int(won[name == k, ci].sum()), **dict(zip(("loss", "lo", "hi"), m.e17.interval((w * x).sum(axis=1) / w.sum(axis=1), p["level"])))})
    m.net14.write_csv(run_dir / "layers.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
