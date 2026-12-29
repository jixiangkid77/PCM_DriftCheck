#!/usr/bin/env python3
"""Independent check of an E17.13 run, written from experiments/E17.13/E17_13_protocol.md, the protocols of the runs that it reads and the plan; the
experiment code is not used. Arrays of the shared converters are those of the check of E17.8.

  A  hashed inputs of the run; limits from the development arrays
  B  rates, tiles, images, groups and histogram of the healthy groups of both networks from the records; group windows and products of an image from the networks
  C  the 34 fault classes from the records of E17.9
  D  shared converters: windows of two tiles per stage from the arrays, on a chip of either run; the table from the records of the run

    python experiments/E17.13/independent/e1713_check.py --run results/E17.13/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E16", "E16.2", "E17.8")]
import e17_check as c17  # noqa: E402
import e178_check as c178  # noqa: E402
from e17_check import close, line, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

RES, AGES = REPO / "results", (1.0, 1e2, 1e4, 1e6)
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}
CENTRE = {"law": "probe", "median": "probe", "measured": "probe", "t0": "probe", "constant": "zero"}
own = lambda ms: np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731


def ends(v):
    return [v[0], *np.quantile(v[1:], [0.025, 0.975])]


def growth(width, now, first, law):
    """Width in use over that of t0, chip x group."""
    if width in ("t0", "constant"):
        return np.ones(now.shape)
    if width == "law":
        return np.tile(law[:, None], (1, now.shape[1]))
    return own(now) / own(first) if width == "measured" else np.tile(np.median(np.sqrt(now / first), axis=1)[:, None], (1, now.shape[1]))


class Sample:
    """What both networks have in common: parts, weights, resampled tiles, limits."""

    def common(self, seed, net, n_boot):
        self.parts = list(dict.fromkeys(self.su))
        self.Wd, self.Wu = c17.draws(self.sd, n_boot, seed, 11, net, 0), c17.draws(self.su, n_boot, seed, 11, net, 1)
        self.lim = {}
        for centre, cal in self.cal.items():
            for name, share in SHARES.items():
                for p in self.parts:
                    ids = [i for i, s in enumerate(self.sd) if s == p]
                    L = []
                    for j in (0, 1):
                        v = np.concatenate([cal[i][..., j].ravel() for i in ids])
                        w = np.repeat(ids, [cal[i][..., j].size for i in ids])
                        o = np.argsort(v, kind="stable")
                        c = np.cumsum(self.Wd[:, w[o]], axis=1, dtype=np.int64)
                        # smallest value with at least one minus the share of the summed weight up to it
                        L.append(v[o][np.array([np.searchsorted(x, (1.0 - share) * x[-1], side="left") for x in c])])
                    self.lim[centre, name, p] = np.stack(L, axis=1).astype(np.float32)


class Resnet(Sample):
    name, windows = "resnet", 80

    def __init__(self, P, seed, n_boot):
        r = {k: RES / k / v for k, v in P["runs"].items()}
        J, p17 = json.loads((r["E17"] / "partial" / "blocks.json").read_text()), json.loads((r["E17"] / "config.json").read_text())["plan"]
        self.use, dev = J["blocks"]["use"], J["blocks"]["dev"]
        self.su, self.sd = ([b[0].split(".")[0] for b in v] for v in (self.use, dev))
        arm, names = [a[0] for a in p17["arms"]].index("timed"), [x[0] for x in p17["rules"]]
        cal = [np.load(r["E17"] / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(dev))]
        self.cal = {"probe": [c[names.index("p1_shrunk")][..., :2] for c in cal], "zero": [c[names.index("none_shrunk")][..., :2] for c in cal]}
        layer = [b[0] for b in self.use]
        net = c17.Net()
        shape = {n: v.shape for n, v in net.V.items()}
        self.tw = np.array([J["tiles"][n] / layer.count(n) for n in layer])
        self.R = []
        for b in range(len(self.use)):
            z = [np.load(r[k] / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
            h, ms, rho = (np.concatenate([x[k] for x in z], axis=a) for k, a in (("healthy", 2), ("ms", 2), ("rho", 3)))
            self.R.append({"zero": (h[0][..., :2], ms[0], rho[0, 1]), "probe": (h[1][..., :2], ms[1], rho[1, 1]), "group": np.concatenate([x["group"] for x in z])})
        # positions of the output of every layer per image: 32 x 32 in the first stage, halved from stage to stage
        side = lambda n: 32 if n.startswith(("conv1", "layer1")) else 32 // 2 ** (int(n[5]) - 1) if n.startswith("layer") else 1  # noqa: E731
        stage = lambda n: {"conv1": "layer1", "linear": "layer4"}.get(n, n.split(".")[0])  # noqa: E731
        self.per_image = {p: sum(math.ceil(a / 128) * math.ceil(b / 16) * side(n) ** 2 for n, (a, b) in shape.items() if stage(n) == p) / 100 for p in dict.fromkeys(self.su)}
        self.products = sum(a * b * side(n) ** 2 for n, (a, b) in shape.items())
        self.common(seed, 0, n_boot)


class Transformer(Sample):
    name, windows = "vit", 80

    def __init__(self, P, seed, n_boot):
        run = RES / "E18" / P["runs"]["E18"]
        shape, tiles, sd, su = {}, {}, [], []
        for r in table(run / "network.csv"):
            n = r["matrix"]
            shape[n] = int(r["rows"]), int(r["columns"]), int(r["inferences_per_image"])
            kind = n.rsplit(".", 1)[-1]
            sd += [kind] * int(r["development_tiles"])
            su += [(kind, n)] * int(r["evaluation_tiles"])
            tiles[n] = int(r["full_tiles"])
        self.sd, self.su, layer = sd, [k for k, _ in su], [n for _, n in su]
        self.tw = np.array([tiles[n] / layer.count(n) for n in layer])
        self.R = []
        for b in range(len(su)):
            z = np.load(run / "records" / f"use_{b}.npz")
            self.R.append({"probe": (z["healthy"][0], z["ms"][0], z["rho"][0]), "zero": (z["healthy"][1], z["ms"][1], z["rho"][1])})
        cal = [np.load(run / "records" / f"dev_{b}.npz")["healthy"] for b in range(len(sd))]
        self.cal = {"probe": [c[0] for c in cal], "zero": [c[1] for c in cal]}
        self.per_image = {p: sum(math.ceil(a / 128) * math.ceil(b / 16) * k for n, (a, b, k) in shape.items() if n.startswith("blocks") and n.endswith("." + p)) / 100 for p in dict.fromkeys(self.su)}
        self.products = sum(a * b * k for a, b, k in shape.values())
        self.common(seed, 1, n_boot)


def above(x, L):
    """Share of the rows of x with the first value above the first or the second above the second limit, for every row of L."""
    x = x.reshape(-1, 2)
    n, x = len(x), x[(x[:, 0] > L[:, 0].min()) | (x[:, 1] > L[:, 1].min())]
    out = np.zeros(len(L))
    for i in range(0, len(x), 4000):
        y = x[i:i + 4000]
        out += ((y[:, 0][:, None] > L[None, :, 0]) | (y[:, 1][:, None] > L[None, :, 1])).sum(axis=0)
    return out / n


def healthy(N, run, val, groups, histogram):
    for width, centre in CENTRE.items():
        for i, t in enumerate(AGES):
            X = []
            for r in N.R:
                h, ms, law = r[centre]
                k = 1.0 / growth(width, ms[i], ms[0], law[i])[:, None]
                X.append(np.stack([h[i][..., 0] * k.astype(np.float32), h[i][..., 1] * (k * k).astype(np.float32)], axis=-1))
            for name in SHARES:
                key, L = (N.name, width, name, t), [N.lim[centre, name, p] for p in N.su]
                share = {"group": np.stack([above(x, l_) for x, l_ in zip(X, L)], axis=1), "tile": np.stack([above(x.max(axis=2), l_) for x, l_ in zip(X, L)], axis=1)}
                on = {p: np.array([s == p for s in N.su]) for p in N.parts}
                M_ = {u: {p: (N.Wu * v)[:, on[p]].sum(axis=1) / N.Wu[:, on[p]].sum(axis=1) for p in N.parts} for u, v in share.items()}
                hit = [(x[..., 0] > l_[0, 0]) | (x[..., 1] > l_[0, 1]) for x, l_ in zip(X, L)]
                free = {p: float(np.mean([1 - (1 - h.mean()) ** h.shape[2] for h, s in zip(hit, N.su) if s == p])) for p in N.parts}
                total = sum(N.per_image.values())
                for p in N.parts:
                    val[(*key, p)] = [*ends(M_["group"][p]), *ends(M_["tile"][p]), free[p]]
                g, d = (sum(N.per_image[p] * M_[u][p] for p in N.parts) for u in ("group", "tile"))
                val[(*key, "network")] = [*ends(g / total), *ends(d / total), sum(N.per_image[p] * free[p] for p in N.parts) / total, *ends(g), g[0] * 8 * 2048 / N.products]
                n = np.concatenate([h.sum(axis=1).ravel() for h in hit])
                s, w = np.sort(n)[::-1], N.windows
                at = lambda q: s[::-1][math.ceil(q * n.size - 1e-9) - 1] / w  # noqa: E731,B023
                groups[key] = [n.size, w, (n == 0).mean(), *[(n > q * w).mean() for q in (0.01, 0.05, 0.1, 0.5)], *[at(q) for q in (0.5, 0.9, 0.95, 0.99)], n.max() / w, s[:round(0.1 * n.size)].sum() / max(n.sum(), 1), n[n > 0.1 * w].sum() / max(n.sum(), 1)]
                for j in np.unique(n):
                    histogram[(*key, int(j))] = int((n == j).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e17_13"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]), sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    nets = [c(P, e["seed_base"], e["n_boot"]) for c in (Resnet, Transformer)]
    rows = table(run / "limits.csv")
    close("A limits.csv", [N.lim[r["centre"], r["limits"], r["part"]][0] for r in rows for N in nets if N.name == r["network"]], [[float(r["running_sum"]), float(r["sum_of_squares"])] for r in rows], 1e-6)
    line("A limits.csv: every row once", len(rows), abs(len(rows) - 2 * 3 * 4 * 2) + len(rows) - len({(r["network"], r["part"], r["centre"], r["limits"]) for r in rows}))
    val, groups, histogram = {}, {}, {}
    for N in nets:
        healthy(N, run, val, groups, histogram)
    key = lambda r: (r["network"], r["width"], r["limits"], float(r["t_rel"]))  # noqa: E731
    rows = table(run / "rates.csv")
    line("B rates.csv: every row once", len(rows), len(rows) - len({(*key(r), r["part"]) for r in rows}) + len(set(val) ^ {(*key(r), r["part"]) for r in rows}))
    cols = [f"{u}{x}" for u in ("group_windows", "tile_windows") for x in ("", "_lo", "_hi")] + ["tile_windows_if_independent", "reports_per_image", "reports_per_image_lo", "reports_per_image_hi", "products_of_the_verification"]
    close("B rates.csv with its intervals", np.concatenate([val[(*key(r), r["part"])] for r in rows]), np.concatenate([[float(r[c]) for c in (cols if r["part"] == "network" else cols[:7])] for r in rows]), 1e-7)
    line("B rates.csv: verdicts", len(rows), sum(r["one_percent"] != ("kept" if v[2] <= 0.01 else "exceeded" if v[1] > 0.01 else "open") for r in rows for v in [val[(*key(r), r["part"])]]))
    rows = table(run / "groups.csv")
    close("B groups.csv", np.concatenate([groups[key(r)] for r in rows]), np.concatenate([[float(x) for x in list(r.values())[4:]] for r in rows]))
    line("B groups.csv: every row once", len(rows), len(set(groups) ^ {key(r) for r in rows}) + len(rows) - len(groups))
    rows = table(run / "histogram.csv")
    line("B histogram.csv", len(rows), sum(histogram.get((*key(r), int(r["reports"]))) != int(r["groups"]) for r in rows) + abs(len(rows) - len(histogram)))
    n = bad = 0
    for r in table(run / "network.csv"):
        N = next(x for x in nets if x.name == r["network"])
        w = sum(N.per_image.values()) if r["part"] == "network" else N.per_image[r["part"]]
        n, bad = n + 2, bad + (abs(float(r["group_windows_per_image"]) - w) > 1e-9 * w) + (int(r["tiles"]) != (len(N.su) if r["part"] == "network" else N.su.count(r["part"])))
        if r["part"] == "network":
            n, bad = n + 1, bad + (float(r["products_per_image"]) != N.products)
    line("B network.csv: group windows and products of an image from the shapes of the layers", n, bad)
    # C
    N, faults, val = nets[0], P["faults"], {}
    F = [np.load(RES / "E17.9" / P["runs"]["E17.9"] / "renewal" / "records" / f"tile_{b}.npz") for b in range(len(N.su))]
    F = [(z["faulty"], z["ms"]) for z in F]
    tiled = lambda v: (N.Wu * N.tw * v).sum(axis=1) / (N.Wu * N.tw).sum(axis=1)  # noqa: E731
    for width in P["widths_faults"]:
        centre = CENTRE[width]
        for wi, when in enumerate(("after", "before")[:1 if width == "constant" else 2]):
            for tf, t in enumerate(e["t_faults"]):
                i = AGES.index(t)
                got = {k: [] for k in ("full", "quarter")}
                for fi in range(len(faults)):
                    s = {k: [] for k in got}
                    for r, (y, msf), p in zip(N.R, F, N.su):
                        _, ms, law = r[centre]
                        c, g = np.arange(16), r["group"]
                        k = 1.0 / growth(width, ms[i] if wi == 0 else msf[tf, :, fi], ms[0], law[i])[c, g][:, None]
                        x = y[0 if centre == "zero" else 1 + wi, tf, :, :, fi].astype(np.float32)
                        x = np.stack([x[..., 0] * k.astype(np.float32), x[..., 1] * (k * k).astype(np.float32)], axis=-1)
                        for q in got:
                            s[q].append(above(x, N.lim[centre, q, p]))
                    for q in got:
                        got[q].append(tiled(np.stack(s[q], axis=1)))
                for q, v in got.items():
                    val.update({(width, when, t, q, f): ends(x) for f, x in zip(faults, v)})
                    val[width, when, t, q, "nine"] = ends(np.mean([v[faults.index(f)] for f in P["nine"]], axis=0))
    k5 = lambda r, f: (r["width"], r["fault_present"], float(r["t_rel"]), r["limits"], f)  # noqa: E731
    a, b = table(run / "detection.csv"), table(run / "nine.csv")
    close("C detection.csv with its intervals", [val[k5(r, r["fault"])] for r in a], [[float(r[c]) for c in ("tiles", "lo", "hi")] for r in a], 1e-7)
    close("C nine.csv with its intervals", [val[k5(r, "nine")] for r in b], [[float(r[c]) for c in ("nine_tiles", "lo", "hi")] for r in b], 1e-7)
    line("C every row once", len(a) + len(b), len(set(val) ^ ({k5(r, r["fault"]) for r in a} | {k5(r, "nine") for r in b})) + len(a) + len(b) - len(val))
    # D
    r17, r2, r6 = (RES / k / P["runs"][k] for k in ("E17", "E17.2", "E17.6"))
    p17, e2 = json.loads((r17 / "config.json").read_text())["plan"], json.loads((r2 / "config.json").read_text())["plan"]["e17_2"]
    ref = {(r["stage"], float(r["t_rel"])): tuple(float(r[k]) for k in ("cap", "typical", "most")) for r in table(RES / "E17.9" / P["runs"]["E17.9"] / "shared" / "references.csv")}
    net, des, ages, cases = c17.Net(), np.load(r17 / "partial" / "design.npz"), [1e2, 1e4, 1e6], [tuple(x) for x in P["cases"]]
    have = [b for b in range(len(N.su)) if (run / "records" / f"shared_{b}.npz").exists()]
    H = {}
    for b in have:
        z = np.load(run / "records" / f"shared_{b}.npz")
        H[b] = np.unpackbits(z["hit"], count=int(np.prod(z["shape"]))).reshape(z["shape"]).astype(bool)
    n = bad = edge = 0
    for j, s in enumerate(N.parts):
        ids = [b for b in have if N.su[b] == s]
        for b, c in ((ids[0], 8 + j), (ids[-1], 16 + j)) if len(ids) > 1 else ((ids[0], 16 + j),):
            U, L = np.load((r2 if c < 16 else r6) / "partial" / f"chip_{c}.npz"), N.lim["probe", "quarter", s][0].astype(float)
            _, ms, law = N.R[b]["probe"]
            w, msf, ew, em, _ = c178.rebuild(net, des, N.use, b, c, U, ms[0, c - 8], L, p17["e17"]["seed_base"], ages, e2, list(AGES), p17["e15"]["n_learn"])
            for i, t in enumerate(ages):
                i2 = AGES.index(t)
                now = np.repeat(ms[i2, c - 8][None], len(cases), axis=0)
                for vi, m in enumerate((now, msf[i])):
                    k, _ = c178.growth(m, np.repeat(ms[0, c - 8][None], len(cases), axis=0), np.full(len(cases), law[i2, c - 8]), ref[s, t])
                    for wi, width in enumerate(P["widths_shared"]):
                        x = w[vi, i] / k[width][None]
                        d = (x > 1) != H[b][wi, vi, i, c - 8]
                        soft = (np.abs(x - 1) < 1e-5) | np.asarray(ew[vi, i], bool) | (np.asarray(em[i], bool)[None] if vi else False)
                        n, bad, edge = n + x.size, bad + int((d & ~soft).sum()), edge + int((d & soft).sum())
    line("D windows of the shared converters from the arrays, two tiles per stage", n, bad, f"({edge} at the edge of a code or a limit)")
    val, tw, W = {}, N.tw[have], N.Wu[:, have]
    for wi, width in enumerate(P["widths_shared"]):
        for vi, when in enumerate(("after", "before")):
            for i, t in enumerate(ages):
                h = np.array([[H[b][wi, vi, i].mean(axis=(0, 1, 3)), H[b][wi, vi, i].any(axis=3).mean(axis=(0, 1))] for b in have])          # tile x unit x case
                v = np.einsum("rb,b,buc->ruc", W, tw, h) / (W @ tw)[:, None, None]
                for ci, c in enumerate(cases):
                    val[(width, when, t, *c)] = [*ends(v[:, 0, ci]), *ends(v[:, 1, ci])]
                for where in ("across", "tile", "checksum"):
                    on = [ci for ci, (x, f) in enumerate(cases) if x == where and f.startswith(("adc_", "ckadc_"))]
                    val[width, when, t, where, "bits"] = [*ends(v[:, 0, on].mean(axis=1)), *ends(v[:, 1, on].mean(axis=1))]
    rows = table(run / "shared.csv")
    k6 = lambda r: (r["width"], r["fault_present"], float(r["t_rel"]), r["columns"], r["fault"])  # noqa: E731
    close("D shared.csv with its intervals", [val[k6(r)] for r in rows], [[float(r[f"{u}_windows{x}"]) for u in ("group", "tile") for x in ("", "_lo", "_hi")] for r in rows])
    line("D shared.csv: every row once", len(rows), len(set(val) ^ {k6(r) for r in rows}) + len(rows) - len(val))
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
