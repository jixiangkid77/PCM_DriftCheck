#!/usr/bin/env python3
"""Independent check of an E14.10 run, written from experiments/E14.10/E14_10_protocol.md, those of E14.7, E14.8, E18 and E18.1, and the plan; the experiment code is
not used. Devices and sites are those of the check of E17, own tiles those of the check of E14.8, the network with a fault that of the check of E14.7.

  A  hashed inputs of the run, its plan, shape of the records, labels
  B  own tiles of --chips new chips with the check: converter steps, mean squares, factor of the law, window sums. Two new chips with faults of a column and one with
     faults of a row carried through a network of its own: the lead of the right class (its score minus the best of the others), its change by a fault, and the classes.
     The experiment sums in another order, so that a sum at the edge between two codes can fall to the other side; what such steps do is measured by two orders of
     summation in this network
  C  which case ran on which images; cases.csv and row_cases.csv: losses, and reports in both networks; R0: with the full share those of E14.8 and E18.1
  D  coverage.csv, healthy.csv, rest.csv, sizes.csv and rows.csv with their intervals, limits set again in every replicate
  E  primary.csv

    python experiments/E14.10/independent/e1410_check.py results/E14.10/<runstamp> [--chips 3]"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library on every processor, that of the run

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), *[str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E14.7", "E14.8")]]
import e148_check as c148  # noqa: E402
import e17_check as c17  # noqa: E402
from e147_check import Chip, lead, rms  # noqa: E402
from e17_check import M, draws, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E17.6": "20261225_1704", "E14.7": "20261226_1658", "E14.8": "20261227_0020", "E18": "20261228_0318", "E18.1": "20261228_0551"}
FULL = {"seed_base": 20261370, "chips": 8, "n_further": 2000, "n_boot": 1000}
ALWAYS = {"new_chip": 16, "row_chips": [12, 13, 14, 15, 16], "third": 500, "first_look": 0.004, "hidden": 0.5, "matched": [0.01, 0.05], "corr": 0.65, "level": 0.95}
FAULTS = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
ROWS_ = ["word_line_open", "dac_7_1", "dac_7_0"]                             # faults of a row, numbered after those of a column
EVERY, PARTS = FAULTS + ROWS_, {"use": "use", "more": "more", "row": "use", "rowmore": "more"}         # kind of partial file -> images
RULES = {"constant": ("zero", "t0"), "law": ("probe", "law"), "median": ("probe", "median")}         # centre, width in use
SHARES, SPANS, HARM = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}, (1, 10), (0.01, 0.02)
LIMITS = ("full", "matched", "half", "quarter")
OLD, AGE, VIT_IMAGES, KINDS = range(8, 16), 1e4, 2000, ("qkv", "proj", "fc1", "fc2")                 # chips of E14.7; age; further images in the transformer
ROWS, TOKENS, EMPTY = 128, 65, 0.05                                          # share of the replicates and the sample without a case above which there is no interval
# ---- what may differ ----
EXACT, NEAR = 1e-6, 3e-7                                                     # shares, which the run may keep in 32 bits; a window no further from its limit can fall to either side
IMAGES, PER_FAULT, FURTHER = 25, 2, 8                                        # part B: images of a batch; cases per fault in use and in all on further images
CASE_TOL, MORE = 2.5, (2, 3, 4, 5)                                           # scatter of the change of the lead against the record over that between orders of summation, as in the check of E14.7; further orders for a case beyond it


class Log:
    def __init__(self, path):
        self.file, self.bad = open(path, "w", encoding="utf-8"), []

    def say(self, x):
        print(x, flush=True)
        print(x, file=self.file, flush=True)

    def item(self, what, n, bad, largest=None, note=""):
        d = "" if largest is None else f"largest difference {largest:.1e}, "
        self.say(f"{what:<104s} {n:>9d} values, {d}{int(bad)} differ{' ' + note if note else ''} {'FAIL' if bad else 'PASS'}")
        if bad:
            self.bad.append(what)

    def close(self, what, mine, old, tol=EXACT):
        """Values against those of the run; an empty value equals only another one."""
        a, b = [np.nan_to_num(np.asarray(x, float).ravel(), nan=1e99) for x in (mine, old)]
        if a.size != b.size:
            return self.item(what, a.size, abs(a.size - b.size))
        d = np.abs(a - b) / np.maximum(1.0, np.abs(a))
        self.item(what, a.size, (~(d <= tol)).sum(), d.max() if d.size else 0.0)


def num(x):
    return float(x) if x != "" else math.nan


def plan_of(k):
    return json.loads((REPO / "results" / k / RUNS[k] / "config.json").read_text(encoding="utf-8"))["plan"]


def arrays(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


class Run:
    def __init__(self, path):
        self.path, self.cfg = path, json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.P, self.e = self.cfg["plan"], self.cfg["plan"]["e14_10"]
        e, self.smoke = self.e, self.P["smoke"]
        self.D = {k: REPO / "results" / k / v for k, v in RUNS.items()}
        self.p17, self.p176, self.J = plan_of("E17"), plan_of("E17.6"), json.loads((self.D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.bd, self.bu = self.J["blocks"]["dev"], self.J["blocks"]["use"]
        self.net, a = c17.Net(), self.p17["e17"]["first_image"] + self.p17["e17"]["n_store"]
        self.order = ss(20261236, 1).permutation(len(self.net.y))
        self.images = {"use": self.order[a:a + 500], "more": self.order[a + 500:a + 500 + e["n_further"]]}                       # in use, and the 2000 after them
        self.new, self.batch = range(e["new_chip"], e["new_chip"] + e["chips"]), 50
        self.Z = {}
        for f in sorted((path / "partial").glob("*.npz")):                                            # kind, chip -> batch -> classes and leads
            k, c, i = f.stem.split("_")
            self.Z.setdefault((k, int(c)), {})[int(i)] = arrays(f)
        # kind, chip -> tile, fault -> batch -> images lost
        self.lost = {k: {} for k in self.Z}
        for k, v in self.Z.items():
            for i, z in v.items():
                for (b, f), n in zip(z["cases"].tolist(), (z["ref"] == z["label"]).sum() - (z["pred"] == z["label"]).sum(axis=1)):
                    self.lost[k].setdefault((b, EVERY[f]), {})[i] = int(n)
        self.own = {c: arrays(path / "records" / f"own_{c}.npz") for c in self.new}
        self.cases, self.tiles = table(path / "cases.csv"), sorted({b for b, _ in self.lost["use", self.new[0]]})


# ---- A ----
def check_plan(R, L):
    known = {k: v for k, v in R.cfg["input_sha256"].items() if not R.smoke or k.startswith(("data", "results", "src"))}
    L.item("A hashed inputs of config.json equal the files or a version of them in the history", len(known), sum(not (v and same_version(REPO, k, v)) for k, v in known.items()))
    want = ALWAYS | ({} if R.smoke else FULL)
    x = [R.P["faults"] == FAULTS, [r[0] for r in R.P["rules"]] == list(RULES), [r[2] for r in R.P["rules"]] == [w for _, w in RULES.values()], [r[1] for r in R.P["rules"]] == ["none", "p1", "p1"],
         R.P["shares"] == SHARES, tuple(R.P["spans"]) == SPANS, tuple(R.P["harm"]) == HARM, R.P["runs"] == RUNS, R.smoke or R.tiles == list(range(len(R.bu)))]
    L.item("A plan: seed, chips, images, replicates; faults, rules, shares, spans, harm, source runs, tiles", len(want) + len(x), sum(R.e[k] != v for k, v in want.items()) + x.count(False))
    bad = n = 0
    for (k, _), v in R.Z.items():
        for i, z in v.items():
            n += 1
            bad += int((z["label"] != R.net.y[R.images[PARTS[k]][i * R.batch:(i + 1) * R.batch]]).sum()) + (z["pred"].shape != (len(z["cases"]), R.batch)) + (len(z["cases"]) > 0 and z["whole"][1] != 1)
    L.item("A batches: labels of the images, whole pass with a fault equal", n, bad)
    old, bad, n = {}, 0, 0
    i = R.p176["e17_2"]["t"].index(AGE)
    for c in R.new:
        old = arrays(R.D["E17.6"] / "partial" / f"chip_{c}.npz")[f"pred_{i}"]
        d = int((np.concatenate([z["ref"] for _, z in sorted(R.Z["use", c].items())]) != old).sum())
        bad, n = bad + d, n + len(old)
    L.item("A classes without a fault against those of E17.6", n, bad if bad > max(2, 0.005 * n) else 0, None, f"({bad} images at the edge between two classes, up to 0.5 % allowed)" if bad else "")


# ---- B ----
def check_chips(R, L, chips):
    ranges = c17.Ranges(R.net, R.order[:500], R.p17["e17"]["n_store"])
    P = {"e14_7": {"t": AGE}, "e14_8": {"corr": R.e["corr"]}, "column": FAULTS}
    c148.line = lambda what, n, bad, note="": L.item(what, n, bad, None, note)
    c148.own_tiles(P, {"E17": R.D["E17"], "E17.2": R.D["E17.6"]}, R.p17, R.p176, R.net, ranges, chips, R.tiles, R.bu, R.own, c148.unrounded(R.net, ranges, R.order[:R.p17["e17"]["n_store"]]))
    e17, seed, stage = R.p17["e17"], R.p17["e17"]["seed_base"], [b[0].split(".")[0] for b in R.bu]
    rows, plain, width, bad, again, two = [], [[], []], 0.0, 0, 0, list(dict.fromkeys((R.new[0], R.new[-1])))
    rowed = sorted(c for k, c in R.Z if k == "row")
    visits = [(c, k) for c in two for k in ("use", "more")] + [(rowed[len(rowed) // 2], k) for k in ("row", "rowmore")]
    for c in dict.fromkeys(c for c, _ in visits):
        chip = Chip(R.net, ranges, (seed, 9, 1, c), AGE, 1 + 2 * e17["t"].index(AGE))
        for kind in [k for d, k in visits if d == c and (k, c) in R.Z]:
            v = R.Z[kind, c]
            i = max(sorted(v), key=lambda i: (v[i]["pred"][:, :IMAGES] != v[i]["ref"][:IMAGES]).sum())                   # the batch with most changed classes
            z, x = v[i], R.net.x(R.images[PARTS[kind]][i * R.batch:i * R.batch + IMAGES])
            y, (s0, k0), (s1, k1) = z["label"][:IMAGES].astype(int), chip.run(x), chip.run(x, order=1)
            L0, L1, ref = lead(s0, y), lead(s1, y), z["ref_lead"][:IMAGES].astype(float)
            plain[0].append(L0 - ref)
            plain[1].append(L0 - L1)
            width = max(width, float(((s0 - s1).max(axis=1) - (s0 - s1).min(axis=1)).max()))
            rows.append({"s": None, "a": s0, "pred": z["ref"][:IMAGES]})
            moved, seen = z["pred_lead"][:, :IMAGES].astype(float) - ref, {}
            for j in np.argsort(-rms(moved, axis=1), kind="stable"):
                b, f = int(z["cases"][j, 0]), EVERY[z["cases"][j, 1]]
                key = f if PARTS[kind] == "use" else 0
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > (PER_FAULT if PARTS[kind] == "use" else FURTHER):
                    continue
                ln, r0, c0, cb = R.bu[b]
                p = c17.site(seed, b, c, len(R.net.V[ln][r0:r0 + 128]), cb // M)
                fault = (f, r0, c0, cb, p["i1"], p["g"] * M + p["j1"], p["pol"])
                a, o = chip.run(x, ln, fault, k0)[0], chip.run(x, ln, fault, k1, 1)[0]
                width = max(width, float(((a - o).max(axis=1) - (a - o).min(axis=1)).max()))
                rows.append({"s": stage[b], "b": b, "c": c, "f": f, "a": a, "pred": z["pred"][j, :IMAGES], "d0": lead(a, y) - L0, "d1": lead(o, y) - L1, "d": moved[j], "at": (ln, fault)})
            # case by case. What rounding does differs much from case to case, so a case beyond the bound is run in further orders and compared with its own scatter
            here, other = [r for r in rows[-sum(min(n, PER_FAULT if PARTS[kind] == "use" else FURTHER) for n in seen.values()):] if r["s"]], {}
            for r in here:
                level = rms([rms(q["d0"] - q["d1"]) for q in here if q["s"] == r["s"]])
                if rms(r["d"] - r["d0"]) <= CASE_TOL * max(level, rms(L0 - L1)):
                    continue
                every = [r["d0"], r["d1"]]
                for o in MORE:
                    if o not in other:
                        s2, k2 = chip.run(x, order=o)
                        other[o] = lead(s2, y), k2
                    every.append(lead(chip.run(x, *r["at"], other[o][1], o)[0], y) - other[o][0])
                own, off = rms([rms(p - q) for k, p in enumerate(every) for q in every[:k]]), rms(r["d"] - np.mean(every, axis=0))
                again, bad = again + 1, bad + (off > CASE_TOL * own)
                if off > CASE_TOL * own:
                    L.say(f"    tile {r['b']} ({R.bu[r['b']][0]}), chip {c}, {r['f']}: change of the lead {rms(r['d']):.3f}, here {rms(np.mean(every, axis=0)):.3f}, scatter {off:.3f}, between orders {own:.3f}")
    where = f"B {sum(r['s'] is not None for r in rows)} cases on the chips {', '.join(map(str, dict.fromkeys(c for c, _ in visits)))}"
    a, b = [rms(np.concatenate(v)) for v in plain]
    L.item(f"{where}: lead without a fault", sum(map(len, plain[0])), a > 2 * b, None, f"(scatter {a:.3f}, between two orders of summation {b:.3f})")
    n = [0, 0, 0]
    for r in rows:
        k, mine = np.arange(len(r["a"])), r["a"].argmax(axis=1)
        n = [n[0] + len(k), n[1] + int((mine != r["pred"]).sum()), n[2] + int((r["a"][k, mine] - r["a"][k, r["pred"]] > 2 * width).sum())]
    L.item(f"{where}: classes without a fault and with one", n[0], n[2], None, f"({n[1] - n[2]} at the edge between two classes, two scores within {2 * width:.2f})")
    rows = [r for r in rows if r["s"]]
    L.item(f"{where}: change of the lead by a fault, case by case", len(rows), bad, None, f"({again} of them in {2 + len(MORE)} orders of summation)" if again else "")
    def size(q):
        """Change in the run along the change here, over the same between the two orders. Tolerance: four standard errors, and rounding that both orders share."""
        both = sum(float((x * y).sum()) for x, y, _ in q)
        tol = 0.02 + (4 * math.sqrt(sum(float((((x + y) / 2 * (x - y)) ** 2).sum()) for x, y, _ in q)) + sum(float(((x - y) ** 2).sum()) / 2 for x, y, _ in q)) / abs(both)
        return sum(float(((x + y) / 2 * z).sum()) for x, y, z in q) / both, tol, sum(len(x) for x, *_ in q)
    for f in [f for f in EVERY if any(r["f"] == f for r in rows)]:
        (v, tol, n), note = size([(r["d0"], r["d1"], r["d"]) for r in rows if r["f"] == f]), ""
        if abs(v - 1) > tol:                                                 # a kind of fault beyond the bound is judged on all images in use, for the same cases
            note, q = f"; {n} values gave {v:.3f}", []
            for c in dict.fromkeys(r["c"] for r in rows if r["f"] == f and ("use", r["c"]) in R.Z):
                chip = Chip(R.net, ranges, (seed, 9, 1, c), AGE, 1 + 2 * e17["t"].index(AGE))
                for i, z in sorted(R.Z["use", c].items()):
                    x, y, place = R.net.x(R.images["use"][i * R.batch:(i + 1) * R.batch]), z["label"].astype(int), {tuple(k): j for j, k in enumerate(z["cases"].tolist())}
                    (s0, k0), (s1, k1) = chip.run(x), chip.run(x, order=1)
                    for r in [r for r in rows if r["f"] == f and r["c"] == c]:
                        j = place.get((r["b"], EVERY.index(f)))
                        if j is not None:
                            a, o = chip.run(x, *r["at"], k0)[0], chip.run(x, *r["at"], k1, 1)[0]
                            q.append((lead(a, y) - lead(s0, y), lead(o, y) - lead(s1, y), (z["pred_lead"][j] - z["ref_lead"]).astype(float)))
            v, tol, n = size(q)
        L.item(f"B {f}: size of the change of the lead over that here", n, not abs(v - 1) <= tol, None, f"({v:.3f}, 1 within {tol:.3f}{'; too small a change to tell' if tol >= 1 else ''}{note})")


# ---- losses ----
def losses(R):
    """Every case: network, tile, chip, fault -> further images, images lost on them. Those of a row: tile, chip, fault -> images lost in use, further images, lost on them."""
    out, rows, n = {}, {}, R.e["n_further"]
    e7, e8 = table(R.D["E14.7"] / "cases.csv"), table(R.D["E14.8"] / "cases.csv")
    first = {}
    if R.smoke:                                                              # chips 8 to 15 on the first images only, from the classes of E14.7 and E14.8
        for c in OLD:
            for k, name in (("E14.7", "further"), ("E14.8", "third")):
                z = [arrays(R.D[k] / "partial" / f"{name}_{c}_{i}.npz") for i in range(n // R.batch)]
                lost = sum((x["ref"] == x["label"]).sum() - (x["pred"] == x["label"]).sum(axis=1) for x in z)
                first.update({(int(b), c, EVERY[f]): (n, int(v)) for (b, f), v in zip(z[0]["cases"], lost) if b in R.tiles})
    else:
        first = {(int(r["tile"]), int(r["chip"]), r["fault"]): (int(r["further_images"]), int(r["lost_further"])) for r in e8}
    for (b, c, f), v in first.items():
        if f in FAULTS:
            out["resnet", b, c, f] = v
    for (k, c), v in R.lost.items():
        for (b, f), x in v.items():
            if k == "use":
                out.setdefault(("resnet", b, c, f), (0, 0))
            if k == "more":                                                  # added to what the case had before
                y = out.get(("resnet", b, c, f), (0, 0))
                out["resnet", b, c, f] = y[0] + R.batch * len(x), y[1] + sum(x.values())
            if k == "row":
                m = R.lost.get(("rowmore", c), {}).get((b, f), {})
                rows[b, c, f] = sum(x.values()), R.batch * len(m), sum(m.values())
    for r in e7:
        k = int(r["tile"]), int(r["chip"]), r["fault"]
        if r["fault"] in ROWS_ and k in first:
            rows[k] = int(r["lost_in_use"]), *first[k]
    for r in table(R.D["E18.1"] / "cases.csv"):
        if r["fault"] in FAULTS:
            out["vit", int(r["tile"]), int(r["chip"]), r["fault"]] = (VIT_IMAGES, int(r["loss_further"])) if r["loss_further"] != "" else (0, 0)
    return out, rows


def check_looks(R, L, missed):
    """Which case ran on which images. missed: tile, chip, fault of the cases that `law` reports in less than half of their runs with the quarter share."""
    e, n, bad = R.e, 0, 0
    last, third = range(e["n_further"] // R.batch), range(min(e["third"], e["n_further"]) // R.batch)
    look = round(e["first_look"] * 500)
    old = {(int(r["tile"]), int(r["chip"]), r["fault"]): int(r["further_images"]) for r in table(R.D["E14.8"] / "cases.csv")}
    every = {(b, f) for b in R.tiles for f in FAULTS}
    for c in [*OLD, *R.new]:
        use, more, want = R.lost.get(("use", c), {}), R.lost.get(("more", c), {}), {}
        for b, f in every:
            hidden = (b, c, f) in missed
            if c in OLD:
                on = set(last) - set(third) if hidden and old[b, c, f] == 500 else set()
            else:
                on = set(last) if sum(use[b, f].values()) >= look else set()
                if c == R.new[0]:
                    seen = sum(use[b, f].values()) + sum(more.get((b, f), {}).get(i, 0) for i in third)
                    on = set(last) if on or hidden or seen >= 2 * look else set(third)
            want[b, f] = on
        n, bad = n + len(every), bad + sum(set(more.get(k, {})) != v for k, v in want.items()) + len(set(more) - every)
        if c in R.new:
            bad += sum(set(use.get(k, {})) != set(range(10)) for k in every)
    L.item("C cases of a column: on the images that the protocol says", n, bad)
    n = bad = 0
    for c in sorted(c for k, c in R.Z if k == "row"):
        row, more = R.lost["row", c], R.lost.get(("rowmore", c), {})
        every = {(b, f) for b in R.tiles for f in ROWS_}
        n += len(every)
        bad += sum(set(row.get(k, {})) != set(range(10)) or set(more.get(k, {})) != (set(last) if sum(row[k].values()) >= look else set()) for k in every) + len(set(row) ^ every)
    L.item("C cases of a row: on the images that the protocol says", n, bad)


# ---- reports ----
class Network:
    """Windows of a network at 10^4 t0: development arrays, arrays in use, their stages or kinds of matrix."""

    def __init__(self, R, name):
        self.name, net = name, ("resnet", "vit").index(name)
        if name == "resnet":
            arm, rules, i = [a[0] for a in R.p17["arms"]].index("timed"), [r[0] for r in R.p17["rules"]], ("none_shrunk", "p1_shrunk")
            stage = [b[0].split(".")[0] for b in R.bu]
            self.tiles, self.chips, self.dkind = R.tiles, [*OLD, *R.new], [b[0].split(".")[0] for b in R.bd]
            cal = [arrays(R.D["E17"] / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(R.bd))]
            self.dev = {o: [x[rules.index(r)][..., :2] for x in cal] for o, r in zip(("zero", "probe"), i)}
            own = {c: arrays(R.D["E14.8"] / "records" / f"own_{c}.npz") for c in OLD} | R.own
            self.kind, self.use = [stage[b] for b in self.tiles], []
            for b in self.tiles:
                z = {k: np.stack([own[c][f"{k}_{b}"] for c in self.chips]) for k in ("healthy", "faulty", "ms", "rho")}            # chip first
                grown = np.median(np.sqrt(z["ms"][:, 1, 1] / z["ms"][:, 1, 0]), axis=-1)
                self.use.append({o: (z["healthy"][:, j], z["faulty"][:, j]) for j, o in enumerate(("zero", "probe"))} | {"t0": np.ones(len(self.chips)), "law": z["rho"][:, 1], "median": grown})
            self.checks = {s: float(R.J["checks"][s]) for s in dict.fromkeys(self.kind)}
        else:
            w = np.load(REPO / "data" / "E18" / "weights_vit_hwa.npz")
            names = [k[:-7] for k in w.files if k.endswith(".weight") and w[k].ndim > 1][1:-1]           # without patch embedding and classifier
            shape = {n: (w[n + ".weight"][0].size, len(w[n + ".weight"])) for n in names}                # rows x columns
            both = [[n.split(".")[-1] for n in names for _ in range(2 if (shape[n][0] // ROWS) * (shape[n][1] // ROWS) > 1 else 1)] for _ in (0, 1)]      # two tiles each for the limits and the evaluation
            (self.dkind, self.kind), self.chips = both, list(range(8))
            self.tiles, p18 = list(range(len(self.kind))), plan_of("E18")
            i, faults = p18["e18"]["t"].index(AGE), [p18["faults"].index(f) for f in FAULTS]
            dev = [arrays(R.D["E18"] / "records" / f"dev_{b}.npz")["healthy"][:, 0] for b in range(len(self.dkind))]
            self.dev, self.use = {o: [x[j] for x in dev] for j, o in enumerate(("probe", "zero"))}, []
            for b in self.tiles:
                z = arrays(R.D["E18"] / "records" / f"use_{b}.npz")
                self.use.append({o: (z["healthy"][j, i], z["faulty"][j, i][..., faults, :]) for j, o in enumerate(("probe", "zero"))}
                                | {"t0": np.ones(8), "law": z["rho"][0, i], "median": np.median(np.sqrt(z["ms"][0, i] / z["ms"][0, 0]), axis=-1)})
            self.checks = {k: sum(math.ceil(r / ROWS) * c / M * TOKENS for n, (r, c) in shape.items() if n.endswith("." + k)) for k in KINDS}
        self.W = [draws(k, R.e["n_boot"], R.e["seed_base"], 11, net, j) for j, k in enumerate((self.dkind, self.kind))]


def largest(W, v, of, shares):
    """Per share and replicate the smallest of the values v with at most this share of the weight above it. of: tile of every value; W: replicate x tile."""
    i, m, total = np.argsort(v, kind="stable")[::-1], max(len(v) // 20, 1), W @ np.bincount(of, minlength=W.shape[1])
    while True:                                                              # the largest values are enough, unless a replicate leaves most of them out
        c = W[:, of[i[:m]]].cumsum(axis=1)
        k = [(c <= a * total[:, None] + 1e-9).sum(axis=1) for a in shares]
        if max(x.max() for x in k) < m:
            return [v[i[x]] for x in k]
        m = min(2 * m, len(v))


def limits(N, near):
    """Centre, share, stage -> per replicate the smallest value of either sum with at most this share of the development windows of t0 above it."""
    out = {}
    for o, s in ((o, s) for o in ("zero", "probe") for s in dict.fromkeys(N.dkind)):
        on = [b for b, k in enumerate(N.dkind) if k == s]
        for j in (0, 1):
            v = [N.dev[o][b][..., j].astype(float).ravel() for b in on]
            for name, x in zip(SHARES, largest(N.W[0], np.concatenate(v), np.repeat(on, [y.size for y in v]), SHARES.values())):
                out.setdefault((o, name, s), np.empty((len(x), 2)))[:, j] = x * (1 + near)
    return out


def reports(R, N, sets, near=0.0):
    """Reports of every case with the limits of the sample; per tile and replicate the summed reports of the cases of every set, and the healthy windows and runs. sets: name -> tile x chip x fault."""
    L, B, nt = limits(N, near), R.e["n_boot"], len(N.tiles)
    first, single, total, healthy = {k: v[0] / (1 + near) for k, v in L.items()}, {}, {}, {}
    for rule, (o, w) in RULES.items():
        for name in LIMITS:
            for sp in SPANS:
                k = rule, name, sp
                single[k], healthy[k] = np.empty((nt, len(N.chips), len(FAULTS))), np.empty((B + 1, nt))
                total[k] = {s: np.zeros((B + 1, nt)) for s in sets}
            if name == "matched":
                continue
            for b, z in enumerate(N.use):
                pairs, back = np.unique(L[o, name, N.kind[b]], axis=0, return_inverse=True)
                width = np.stack([z[w], z[w] ** 2], axis=-1)[:, None, None]
                h, f = [np.moveaxis(x.astype(float) / width, 1, 2) for x in z[o]]                    # chip x group or fault x window x sum
                for sp in SPANS:
                    for x, faulty in ((h, False), (f, True)):
                        # windows between the lowest and the highest limit depend on the replicate
                        hit = (x[..., None, 0] > pairs[:, 0]) | (x[..., None, 1] > pairs[:, 1])
                        hit = hit.reshape(*x.shape[:2], -1, sp, len(pairs)).any(axis=3).mean(axis=2)
                        if not faulty:
                            healthy[rule, name, sp][:, b] = hit.mean(axis=(0, 1))[back.ravel()]
                            continue
                        single[rule, name, sp][b] = hit[..., back.ravel()[0]]
                        for s, on in sets.items():
                            total[rule, name, sp][s][:, b] = hit[on[b]].sum(axis=0)[back.ravel()]
        # `matched`: one factor per stage or kind on the width with the limits of the sample, set again in every replicate
        level = []
        for b, z in enumerate(N.use):
            q, width = first[o, "full", N.kind[b]], z[w][:, None, None]
            level.append([np.moveaxis(np.maximum(x[..., 0] / width / q[0], np.sqrt(x[..., 1] / q[1]) / width), 1, 2) for x in (y.astype(float) for y in z[o])])        # chip x group or fault x window
        for sp, alpha in zip(SPANS, R.e["matched"]):
            top = lambda x: x.reshape(*x.shape[:2], -1, sp).max(axis=3)  # noqa: B023, E731
            for kind in dict.fromkeys(N.kind):
                on = [b for b, k in enumerate(N.kind) if k == kind]
                v = [top(level[b][0]).ravel() for b in on]
                factor = largest(N.W[1], np.concatenate(v), np.repeat(on, [x.size for x in v]), [alpha])[0] * (1 + near)
                some, back = np.unique(factor, return_inverse=True)
                for b in on:
                    h, f = [(top(x)[..., None] > some).mean(axis=2) for x in level[b]]
                    healthy[rule, "matched", sp][:, b], single[rule, "matched", sp][b] = h.mean(axis=(0, 1))[back], f[..., back[0]]
                    for s, m in sets.items():
                        total[rule, "matched", sp][s][:, b] = f[m[b]].sum(axis=0)[back]
    return single, total, healthy


# ---- C, D, E ----
def check_tables(R, L):
    e, (loss, of_rows), old = R.e, losses(R), {}
    key = [(r["network"], int(r["tile"]), int(r["chip"]), r["fault"]) for r in R.cases]
    L.item("C cases.csv: every case of both networks once", len(loss), len(set(key) ^ set(loss)) + len(key) - len(set(key)))
    rows = [(r, k) for r, k in zip(R.cases, key) if k in loss]
    L.close("C cases.csv: further images and images lost on them", [[loss[k][0], loss[k][1] if loss[k][0] else math.nan] for _, k in rows], [[num(r["further_images"]), num(r["lost_further"])] for r, _ in rows])
    for r in table(R.D["E14.8"] / "cases.csv"):
        old["resnet", int(r["tile"]), int(r["chip"]), r["fault"]] = {(a, 100 * s): num(r[f"own_{a}_{100 * s}"]) for a in RULES for s in SPANS}
    for r in table(R.D["E18.1"] / "cases.csv"):
        old["vit", int(r["tile"]), int(r["chip"]), r["fault"]] = {(a, 100 * s): num(r[f"{a}_{100 * s}"]) for a in RULES for s in SPANS}
    both = [(r, old[k]) for r, k in rows if k in old]
    L.close("C R0: reports with the full share, those of E14.8 (own tile, chips 8 to 15) and of E18.1", [list(o.values()) for _, o in both], [[num(r[f"{a}_full_{n}"]) for a, n in o] for r, o in both])
    N, mask, where = {n: Network(R, n) for n in ("resnet", "vit")}, {}, {}
    for n, v in N.items():
        lost, seen = np.zeros((len(v.tiles), len(v.chips), len(FAULTS)), int), np.zeros((len(v.tiles), len(v.chips), len(FAULTS)), int)
        for (m, b, c, f), (i, x) in loss.items():
            if m == n:
                at = v.tiles.index(b), v.chips.index(c), FAULTS.index(f)
                lost[at], seen[at], where[m, b, c, f] = x, i, at
        most = VIT_IMAGES if n == "vit" else e["n_further"]
        harm = [(seen == most) & (lost > round(h * most)) for h in HARM]
        chips = np.array(v.chips)[None, :, None]
        parts = {"all": chips >= 0} | ({"8 to 15": chips < 16, "16 to 23": chips >= 16} if n == "resnet" else {})
        mask[n] = {(p, g): on & x for p, on in parts.items() for g, x in (("more than 1 point", harm[0]), ("more than 2 points", harm[1]), ("every fault", np.ones_like(harm[0])))}
        v.lost, v.seen, v.harm, v.most = lost, seen, harm, most
    done = {}

    def all_tables(near):
        """Every table with all limits raised by a share."""
        if near in done:
            return done[near]
        a, one = (1 - e["level"]) / 2, {}
        T = {"cases": {}, "coverage": {}, "healthy": {}, "rest": {}, "sizes": {}, "primary": {}, "p": {}, "counts": {}, "empty": {}}

        def ends(v):
            u = v[1:][~np.isnan(v[1:])]                                                               # replicates without a case of the set are left out; with too many of them there is no interval
            return [v[0], *(np.quantile(u, [a, 1 - a]) if np.isnan(v).mean() <= EMPTY else (np.nan, np.nan))]
        for n, v in N.items():
            single, total, healthy = reports(R, v, mask[n], near)
            W, kind = v.W[1], np.array(v.kind)
            for (rule, name, sp), s in single.items():
                k = n, rule, name, 100 * sp
                T["cases"][k] = s
                h = healthy[rule, name, sp]
                part = {x: (W * h)[:, kind == x].sum(axis=1) / W[:, kind == x].sum(axis=1) for x in v.checks}
                T["healthy"][k] = ends(sum(part[x] * c for x, c in v.checks.items()) / sum(v.checks.values()))
                for g, on in mask[n].items():
                    m = W @ on.sum(axis=(1, 2))
                    with np.errstate(invalid="ignore"):
                        q = (W * total[rule, name, sp][g]).sum(axis=1) / m
                    one[*k, *g] = q
                    T["coverage"][*k, *g], T["empty"][*k, *g] = ends(q), int((m[1:] == 0).sum())
                    T["counts"][*k, *g] = [int(on.sum()), int((s[on] == 1).sum()), int((s[on] < 0.5).sum())]
                if sp == SPANS[1]:
                    on = (s < e["hidden"]) & (np.array(v.chips)[None, :, None] <= R.new[0])
                    seen, m, full = v.seen > 0, W @ on.sum(axis=(1, 2)), on & (v.seen == v.most)
                    x = np.where(on & seen, 100.0 * v.lost / np.maximum(v.seen, 1), 0).sum(axis=(1, 2))
                    mean = ends((W @ x) / m) if (seen | ~on).all() else [math.nan] * 3
                    T["rest"][k] = [int(on.sum()), int((on & seen).sum()), int(full.sum()), int((full & v.harm[0]).sum()), int((full & v.harm[1]).sum()), 100.0 * v.lost[full].max() / v.most, *mean]
        for (n, rule, name, sp, *g), v in one.items():
            if name in ("half", "quarter") and g[0] == "all" and g[1] != "every fault":
                T["sizes"][n, rule, f"{name} minus full", sp, g[1]] = ends(v - one[n, rule, "full", sp, *g])
        g = 100, "all", "more than 1 point"
        est = {f"P{i + 1}": one[n, "law", name, *g] - one[n, "constant", name, *g] for i, (name, n) in enumerate((x, y) for x in ("matched", "quarter") for y in ("resnet", "vit"))}
        tie = {k: np.round(v[1:][~np.isnan(v[1:])], 7) for k, v in est.items()}
        p, h = {k: max(2 / e["n_boot"], min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in tie.items()}, 0.0
        for i, k in enumerate(sorted(p, key=lambda k: p[k])):
            h = max(h, min(1.0, p[k] * (len(p) - i)))
            T["p"][k] = [p[k], h]
        T["primary"] = {k: ends(v) for k, v in est.items()}
        done[near] = T
        return T

    def within(what, get, was, tol=EXACT):
        """Values against those of the run; one that differs may be that with every limit a little higher or lower."""
        mine, was = np.array(get(all_tables(0.0)), float), np.array(was, float)
        far = lambda a: ~((np.abs(a - was) <= tol * np.maximum(1, np.abs(was))) | (np.isnan(a) & np.isnan(was)))  # noqa: E731
        off, soft = far(mine), np.zeros(mine.shape, bool)
        if off.any():
            y = np.sort([np.array(get(all_tables(x)), float) for x in (-NEAR, 0.0, NEAR)], axis=0)
            soft = off & (was >= y[0] - tol) & (was <= y[2] + tol)
        d = np.abs(np.nan_to_num(mine, nan=1e9) - np.nan_to_num(was, nan=1e9))
        L.item(what, mine.size, (off & ~soft).sum(), np.where(soft, 0, d).max(), f"({int(soft.sum())} from a window at its limit)" if soft.any() else "")
    names = [(a, s, 100 * sp) for a in RULES for s in LIMITS for sp in SPANS]
    within("C cases.csv: reports of every case, every rule, share and span", lambda T: [[T["cases"][k[0], *x][where[k]] for x in names] for _, k in rows], [[num(r["_".join(map(str, x))]) for x in names] for r, _ in rows])
    group = lambda r: (r["network"], r["rule"], r["limits"], int(r["inferences"]))  # noqa: E731
    full = all_tables(0.0)
    s, v = full["cases"]["resnet", "law", "quarter", 1000], N["resnet"]
    check_looks(R, L, {(v.tiles[b], v.chips[c], FAULTS[f]) for b, c, f in np.argwhere(s < e["hidden"])})
    for name, key in (("coverage", lambda r: (*group(r), r["chips"], r["faults"])), ("healthy", group), ("rest", group),
                      ("sizes", lambda r: (*group(r), r["faults"])), ("primary", lambda r: r["id"])):
        t = table(R.path / f"{name}.csv")
        k = [key(r) for r in t]
        L.item(f"{'E' if name == 'primary' else 'D'} {name}.csv: every row once", len(full[name]), len(set(k) ^ set(full[name])) + len(k) - len(set(k)))
        t, k = zip(*[(r, x) for r, x in zip(t, k) if x in full[name]])
        if name == "coverage":
            L.close("D coverage.csv: cases of every set, reported every time, in less than half, replicates without a case", [[*full["counts"][x], full["empty"][x]] for x in k],
                    [[num(r[c]) for c in ("cases", "every_time", "less_than_half", "undefined")] for r in t])
            some = [i for i, x in enumerate(k) if full["empty"][x]]
            for what, on in (("sets with a case in every replicate", [i for i in range(len(k)) if i not in some]), ("sets that some replicates leave empty", some)):
                if on:
                    within(f"D coverage.csv, {what}: reports with their intervals", lambda T: [T["coverage"][k[i]] for i in on], [[num(t[i][c]) for c in ("reported", "reported_lo", "reported_hi")] for i in on])  # noqa: B023
        elif name == "healthy":
            within("D healthy.csv with its intervals", lambda T: [T["healthy"][x] for x in k], [[num(r[c]) for c in ("reported", "reported_lo", "reported_hi")] for r in t])  # noqa: B023
        elif name == "sizes":
            within("D sizes.csv with its intervals", lambda T: [T["sizes"][x] for x in k], [[num(r[c]) for c in ("difference", "difference_lo", "difference_hi")] for r in t])  # noqa: B023
        elif name == "rest":
            within("D rest.csv: hidden faults, those above 1 and 2 points, largest loss, mean loss with its interval", lambda T: [T["rest"][x] for x in k],  # noqa: B023
                   [[num(r[c]) for c in ("hidden", "hidden_measured", "hidden_on_all_images", "hidden_above_1", "hidden_above_2", "largest_loss", "mean_loss", "mean_loss_lo", "mean_loss_hi")] for r in t])
        else:
            within("E primary.csv: estimates and intervals", lambda T: [T["primary"][x] for x in k], [[num(r[c]) for c in ("estimate", "lo", "hi")] for r in t])  # noqa: B023
            L.close("E primary.csv: p values, Holm", [full["p"][x] for x in k], [[num(r[c]) for c in ("p_at_most", "p_holm")] for r in t], 1e-9)
    # faults of a row
    t = table(R.path / "row_cases.csv")
    k = [(int(r["tile"]), int(r["chip"]), r["fault"]) for r in t]
    L.item("C row_cases.csv: every case once", len(of_rows), len(set(k) ^ set(of_rows)) + len(k) - len(set(k)))
    L.close("C row_cases.csv: images lost in use, further images and images lost on them", [[of_rows[x][0], of_rows[x][1], of_rows[x][2] if of_rows[x][1] else math.nan] for x in k if x in of_rows],
            [[num(r[c]) for c in ("lost_in_use", "further_images", "lost_further")] for r, x in zip(t, k) if x in of_rows])
    chips, W = sorted({c for _, c, _ in of_rows}), draws(N["resnet"].kind, e["n_boot"], e["seed_base"], 11, 2)
    mine, t = [], table(R.path / "rows.csv")
    L.item("D rows.csv: every fault once", len(ROWS_), len({r["fault"] for r in t} ^ set(ROWS_)) + abs(len(t) - len(ROWS_)))
    for r in t:
        x = np.array([[of_rows[b, c, r["fault"]] for c in chips] for b in R.tiles])                   # tile x chip x (lost in use, further images, lost on them)
        v, on = 100 * (W @ x[..., 0].sum(axis=1)) / (500 * len(chips) * W.sum(axis=1)), x[..., 1] == e["n_further"]
        y = x[..., 2][on]
        mine.append([x[..., 0].size, v[0], *np.quantile(v[1:], [(1 - e["level"]) / 2, (1 + e["level"]) / 2]), on.sum(), *[(y > round(h * e["n_further"])).sum() for h in HARM], 100 * y.max() / e["n_further"]])
    L.close("D rows.csv with its intervals", mine, [[num(r[c]) for c in ("arrays", "mean_loss", "lo", "hi", "on_all_images", "above_1", "above_2", "largest_loss")] for r in t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--chips", type=int, default=3, help="new chips with their own tiles rebuilt; 0: records and tables only")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    L = Log(R.path / "independent_check.txt")
    check_plan(R, L)
    if a.chips:
        check_chips(R, L, [R.new[int(x)] for x in np.linspace(0, len(R.new) - 1, min(a.chips, len(R.new))).round()])
    L.say(f"  {time.time() - t0:.0f} s")
    check_tables(R, L)
    L.say(f"  {time.time() - t0:.0f} s")
    L.say(f"OVERALL {'FAIL' if L.bad else 'PASS'}")
    return int(bool(L.bad))


if __name__ == "__main__":
    sys.exit(main())
