#!/usr/bin/env python3
"""Independent check of an E14.9 run, written from experiments/E14.9/E14_9_protocol.md and the plan; the experiment code is not used.
Network, devices, converters and sites are those of the check of E17, the pass that starts again at a layer that of the check of E14.7.

  A  hashed inputs of the run, its plan, shape of the records, labels, inputs with the error per image
  B  R0: classes without an error against those of E17.2 and E17.6. Where all positions of a layer have the error, `100` and `image` are the same case
     --visits batches, each on another chip: one case of every stage, length and bit through a network of its own. The experiment sums in another order, so that a
     sum at the edge between two codes can fall to the other side; what such steps do to the scores is measured by two orders of summation in this network. The
     lead is the score of the right class minus the best of the others, its change by an error that with the error minus that without. The starts of the next image
     in place of the own ones have to fit worse
  C  sites.csv, accuracy.csv, effect.csv and primary.csv from the records, with intervals and Holm

    python experiments/E14.9/independent/e149_check.py results/E14.9/<runstamp> [--visits 4]"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), *[str(REPO / "experiments" / x / "independent") for x in ("E17", "E14.7")]]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, adc, draws, set_bit, ss, table  # noqa: E402
from e147_check import Chip, lead, rms  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E17.6": "20261225_1704"}
FULL = {"seed_base": 20261355, "chips": 9, "images": 500, "batch": 50, "n_boot": 1000}
ALWAYS = {"t": 1e4, "first_chip": 8, "level": 0.95}
BITS, LENGTHS = [7, 6], [1, 10, 100, 0]                                      # 0: every input of the image
CASES = [(b, n) for b in BITS for n in LENGTHS]
SCALES, WHAT = ("tiles", "conversions"), ("loss", "right_to_wrong", "wrong_to_right", "classes_changed", "change_of_lead", "images_lost_per_100_errors")
EXACT, LEADS = 1e-9, 1e-6                                                    # tables and p values, 64 bits; means of the lead, which the records hold in 32 bits
IMAGES = 25                                                                  # part B: images of a batch, at most
CASE_TOL, MORE = 2.5, (2, 3, 4, 5)                                           # scatter of the change of the lead against the record over that between orders of summation, as in the check of E14.7; further orders for a case beyond it


class Log:
    def __init__(self, path):
        self.file, self.bad = open(path, "w", encoding="utf-8"), []

    def say(self, x):
        print(x, flush=True)
        print(x, file=self.file, flush=True)

    def item(self, what, n, bad, largest=None, note=""):
        d = "" if largest is None else f"largest difference {largest:.1e}, "
        self.say(f"{what:<112s} {n:>8d} values, {d}{int(bad)} differ{' ' + note if note else ''} {'FAIL' if bad else 'PASS'}")
        if bad:
            self.bad.append(what)

    def close(self, what, mine, old, tol=EXACT):
        a, b = np.asarray(mine, float).ravel(), np.asarray(old, float).ravel()
        if a.size != b.size:
            return self.item(what, a.size, abs(a.size - b.size))
        d = np.abs(a - b) / np.maximum(1.0, np.abs(a))
        self.item(what, a.size, (~(d <= tol)).sum(), d.max() if d.size else 0.0)


class Run:
    def __init__(self, path):
        self.path, self.cfg = path, json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.P, self.e = self.cfg["plan"], self.cfg["plan"]["e14_9"]
        e, res = self.e, REPO / "results"
        self.r17 = res / "E17" / RUNS["E17"]
        self.p17 = json.loads((self.r17 / "config.json").read_text(encoding="utf-8"))["plan"]
        self.J = json.loads((self.r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.bu, self.chips, self.batches = self.J["blocks"]["use"], range(e["first_chip"], e["first_chip"] + e["chips"]), range(math.ceil(e["images"] / e["batch"]))
        self.sites = table(path / "sites.csv")
        self.tiles = sorted({int(r["tile"]) for r in self.sites})
        self.stage = np.array([self.bu[b][0].split(".")[0] for b in self.tiles])
        self.net, a = c17.Net(), self.p17["e17"]["first_image"] + self.p17["e17"]["n_store"]
        order = ss(20261236, 1).permutation(len(self.net.y))
        self.images, self.calibration, seen = order[a:a + e["images"]], order[:500], {}
        self.net.run(self.net.x(np.arange(1)), self.net.plain(lambda n, x: seen.setdefault(n, self.net.cols(n, x)[1:])))
        self.pos = np.array([seen[self.bu[b][0]][0] * seen[self.bu[b][0]][1] for b in self.tiles])                 # output positions per image of the layer
        self.Z = {}
        for c in self.chips:
            for i in self.batches:
                with np.load(path / "partial" / f"use_{c}_{i}.npz") as z:
                    self.Z[c, i] = {k: z[k] for k in z.files}

    def all(self, k):
        """A record of every chip, the batches one after the other: chip x ... x image."""
        return np.stack([np.concatenate([self.Z[c, i][k] for i in self.batches], axis=-1) for c in self.chips])


# ---- A ----
def check_plan(R, L):
    known = {k: v for k, v in R.cfg["input_sha256"].items() if not R.P["smoke"] or k.startswith(("data", "results", "src"))}
    L.item("A hashed inputs of config.json equal the files or a version of them in the history", len(known), sum(not (v and same_version(REPO, k, v)) for k, v in known.items()))
    want = ALWAYS | ({} if R.P["smoke"] else FULL)
    x = [R.P["bits"] == BITS, R.P["lengths"] == LENGTHS, all(R.P["runs"].get(k) == v for k, v in RUNS.items()), R.P["smoke"] or R.tiles == list(range(len(R.bu)))]
    L.item("A plan: seed, age, chips, images, replicates; bits, lengths, source runs, tiles", len(want) + len(x), sum(R.e[k] != v for k, v in want.items()) + x.count(False))
    bad, nb, T = 0, R.e["batch"], len(R.tiles)
    for z in R.Z.values():
        shape = {"ref": (nb,), "label": (nb,), "ref_lead": (nb,), "pred": (T, len(CASES), nb), "lead": (T, len(CASES), nb), "inputs": (T, len(CASES))}
        bad += sum(k not in z or z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items())
    there = {x.name for x in (R.path / "partial").glob("use_*.npz")} ^ {f"use_{c}_{i}.npz" for c, i in R.Z}
    L.item("A records: one of every batch and chip, shapes, finite values", len(R.Z), bad + len(there))
    L.item("A labels are those of the images in use", len(R.chips) * len(R.images), int((R.all("label") != R.net.y[R.images]).sum()))
    want = np.array([[min(n, p) if n else p for _, n in CASES] for p in R.pos])
    L.item("A inputs with the error per image", len(R.Z) * want.size, sum(int((z["inputs"] != want).sum()) for z in R.Z.values()))


# ---- B ----
class Short(Chip):
    """A chip on which a bit of one converter is inverted for some inputs of its tile."""

    def error(self, n, inp, kept, r0, j, bit, on, order):
        """Output of layer n with the bit inverted in the column j of the row of tiles from r0 on, at the positions `on` of all images."""
        out, h, w = kept
        x = self.net.cols(n, self.R.dac(n, inp))[0][on, r0:r0 + 128]
        k, i = np.arange(x.shape[1]) if order is None else ss(order, self.at[n], r0 // 128).permutation(x.shape[1]), r0 // 128
        q = self.R.q[n][i][j]
        c = adc(x[:, k] @ self.G[n][r0:r0 + 128][k][:, j], q, 8)
        up = (c.astype(np.int64) >> bit) & 1
        new = np.where(up == 1, set_bit(c, bit, 0), set_bit(c, bit, 1))
        out = out.copy()
        out[on, j] += ((new - c) * q * (self.gain[n] * self.R.a[n] * self.net.big[n] / (1 - GMIN))).astype(np.float32)
        return out, h, w

    def again(self, x, n, where, kept, order=None):
        """Class scores with an error in layer n; the layers before it are taken from kept."""
        def f(m, inp):
            if self.at[m] < self.at[n]:
                return kept[m]
            return self.error(n, inp, kept[n], *where, order) if m == n else self.layer(m, inp, None, order)
        return self.net.run(x, f)


def positions(R, t, c, batch, n, count, turn=0):
    """Positions with the error in the images of a batch, counted over all of them. turn: takes the start of a later image, for the comparison."""
    p, starts = R.pos[t], None
    if n == 0 or n >= p:
        starts, n = np.zeros(count, int), p
    else:
        starts = np.roll(ss(R.e["seed_base"], 1, R.tiles[t], c, batch, LENGTHS.index(n)).integers(0, p - n + 1, size=R.e["batch"]), -turn)[:count]
    return (np.arange(count)[:, None] * p + starts[:, None] + np.arange(n)).ravel()


def check_network(R, L, visits):
    ref, old = R.all("ref"), []
    for c in R.chips:
        k, d = ("E17.2", "partial") if c < 16 else ("E17.6", "partial")
        plan = json.loads((REPO / "results" / k / RUNS[k] / "config.json").read_text(encoding="utf-8"))["plan"]["e17_2"]["t"]
        with np.load(REPO / "results" / k / RUNS[k] / d / f"chip_{c}.npz") as z:
            old.append(z[f"pred_{plan.index(R.e['t'])}"][:len(R.images)])
    n = int((ref != np.array(old)).sum())
    L.item("B R0: classes without an error against those of E17.2 and E17.6", ref.size, n if n > max(2, 0.005 * ref.size) else 0, None, f"({n} images at the edge between two classes, up to 0.5 % allowed)" if n else "")
    few, a, b = R.pos <= 100, CASES.index((7, 100)), CASES.index((7, 0))
    pairs = [(a, b), (a + len(LENGTHS), b + len(LENGTHS))]
    L.item("B layers with at most 100 positions: `100` and `image` are the same case", int(few.sum()) * 2 * ref.size * 2,
           sum(int((z[k][few][:, x] != z[k][few][:, y]).sum()) for z in R.Z.values() for k in ("pred", "lead") for x, y in pairs))
    if not visits:
        return
    net, e17, seed = R.net, R.p17["e17"], R.p17["e17"]["seed_base"]
    ranges = c17.Ranges(net, R.calibration, e17["n_store"])
    chips = [R.chips[int(x)] for x in np.linspace(0, len(R.chips) - 1, visits).round()]
    rows, plain, bad, again, width = [], [[], []], 0, 0, 0.0
    m = min(IMAGES, R.e["batch"])
    for v, c in enumerate(chips):
        moved = {i: R.Z[c, i]["lead"][..., :m].astype(float) - R.Z[c, i]["ref_lead"][:m] for i in R.batches}
        # the batch in which one inverted input moves the lead most, since that is the hardest to tell from rounding; the next one, if the chip comes again
        i = sorted(R.batches, key=lambda i: -sum(rms(moved[i][R.stage == s][:, CASES.index((7, 1))], axis=1).max() for s in dict.fromkeys(R.stage)))[chips[:v].count(c) % len(R.batches)]
        chip, x, y = Short(net, ranges, (seed, 9, 1, c), R.e["t"], 1 + 2 * e17["t"].index(R.e["t"])), net.x(R.images[i * R.e["batch"]:i * R.e["batch"] + m]), R.Z[c, i]["label"][:m].astype(int)
        (s0, k0), (s1, k1) = chip.run(x), chip.run(x, order=1)
        L0, L1 = lead(s0, y), lead(s1, y)
        plain[0].append(L0 - R.Z[c, i]["ref_lead"][:m])
        plain[1].append(L0 - L1)
        width = max(width, float((s0 - s1).max(axis=1).max() - (s0 - s1).min(axis=1).min()))
        for s in dict.fromkeys(R.stage):
            on = np.nonzero(R.stage == s)[0]
            for j, (bit, n) in enumerate(CASES):
                t = on[np.argsort(-rms(moved[i][on, j], axis=1), kind="stable")[(v + (bit == 6)) % len(on)]]                  # the case with the largest change, on the next visit the second largest
                b = R.tiles[t]
                ln, r0, c0, cb = R.bu[b]
                p = c17.site(seed, b, c, len(net.V[ln][r0:r0 + 128]), cb // M)
                col = c0 + p["g"] * M + p["j1"]
                at = lambda turn: (r0, col, bit, positions(R, t, c, i, n, m, turn))  # noqa: B023, E731
                a, o = chip.again(x, ln, at(0), k0), chip.again(x, ln, at(0), k1, 1)
                wrong = None if n == 0 or n >= R.pos[t] else lead(chip.again(x, ln, at(1), k0), y) - L0
                rows.append({"s": s, "b": b, "c": c, "bit": bit, "n": n, "d0": lead(a, y) - L0, "d1": lead(o, y) - L1, "d": moved[i][t, j], "wrong": wrong, "a": a, "o": o, "pred": R.Z[c, i]["pred"][t, j, :m], "at": (ln, at(0))})
        # case by case: an error of a few inputs changes few codes, and rounding then moves the lead as much as it does between two passes without an error. What it does
        # differs much from case to case, so a case beyond the bound is run in further orders and compared with its own scatter
        here, other = rows[-len(CASES) * len(set(R.stage)):], {}
        for r in here:
            level = rms([rms(q["d0"] - q["d1"]) for q in here if (q["s"], q["n"]) == (r["s"], r["n"])])
            if rms(r["d"] - r["d0"]) <= CASE_TOL * max(level, rms(L0 - L1)):
                continue
            every = [r["d0"], r["d1"]]
            for o in MORE:
                if o not in other:
                    s2, k2 = chip.run(x, order=o)
                    other[o] = lead(s2, y), k2
                every.append(lead(chip.again(x, *r["at"], other[o][1], o), y) - other[o][0])
            own, off = rms([rms(p - q) for k, p in enumerate(every) for q in every[:k]]), rms(r["d"] - np.mean(every, axis=0))
            again, bad = again + 1, bad + (off > CASE_TOL * own)
            if off > CASE_TOL * own:
                L.say(f"    tile {r['b']} ({R.bu[r['b']][0]}), chip {c}, bit {r['bit']}, {r['n'] or 'all'} inputs: change of the lead {rms(r['d']):.3f}, here {rms(np.mean(every, axis=0)):.3f}, scatter {off:.3f}, between orders {own:.3f}")
    width = 2 * max([width] + [float((r["a"] - r["o"]).max(axis=1).max() - (r["a"] - r["o"]).min(axis=1).min()) for r in rows])
    where = f"B {len(rows)} cases on the chips {', '.join(map(str, dict.fromkeys(chips)))}"
    a, b = rms(np.concatenate(plain[0])), rms(np.concatenate(plain[1]))
    L.item(f"{where}: lead without an error", sum(map(len, plain[0])), a > 2 * b, None, f"(scatter {a:.3f}, between two orders of summation {b:.3f})")
    n = [0, 0, 0]
    for r in rows:
        k, mine = np.arange(len(r["a"])), r["a"].argmax(axis=1)
        gap = r["a"][k, mine] - r["a"][k, r["pred"]]
        n = [n[0] + len(k), n[1] + int((mine != r["pred"]).sum()), n[2] + int((gap > width).sum())]
    L.item(f"{where}: classes with an error", n[0], n[2], None, f"({n[1] - n[2]} at the edge between two classes, two scores within {width:.2f})")
    L.item(f"{where}: change of the lead by the error, case by case", len(rows), bad, None, f"({again} of them in {2 + len(MORE)} orders of summation)" if again else "")
    for bit, n in CASES:
        # change in the run along the change here, over the same between the two orders. Tolerance: four standard errors, and rounding that both orders share
        q = [(r["d0"], r["d1"], r["d"]) for r in rows if (r["bit"], r["n"]) == (bit, n)]
        both = sum(float((x * y).sum()) for x, y, _ in q)
        size = sum(float(((x + y) / 2 * z).sum()) for x, y, z in q) / both
        tol = 0.02 + (4 * math.sqrt(sum(float((((x + y) / 2 * (x - y)) ** 2).sum()) for x, y, _ in q)) + sum(float(((x - y) ** 2).sum()) / 2 for x, y, _ in q)) / abs(both)
        r = np.corrcoef(np.concatenate([(x + y) / 2 for x, y, _ in q]), np.concatenate([z for *_, z in q]))[0, 1]
        L.item(f"B bit {bit}, {n or 'all'} inputs: size of the change of the lead over that here", sum(len(x) for x, *_ in q), not abs(size - 1) <= tol, None,
               f"({size:.3f}, 1 within {tol:.3f}, correlation {r:.3f}{'; too small a change to tell' if tol >= 1 else ''})")
    for n in LENGTHS[:3]:
        q = [r for r in rows if r["n"] == n and r["wrong"] is not None]
        if q:
            v = [np.concatenate([r["d"] - r[k] for r in q]) for k in ("d0", "wrong")]
            gain = v[1] ** 2 - v[0] ** 2                                                              # by how much the other starts fit worse, image by image
            sure = float(gain.sum() / math.sqrt((gain ** 2).sum()))
            # one input moves the lead hardly more than rounding does: there only a clear preference for the other starts counts as an error
            L.item(f"B {n} inputs: starts of the protocol against those of the next image", len(q), sure < -2 if n == 1 else not sure > 0, None,
                   f"(scatter {rms(v[0]):.3f} against {rms(v[1]):.3f}, {sure:.1f} standard errors)")


# ---- C ----
def check_tables(R, L):
    e, layer = R.e, [R.bu[b][0] for b in R.tiles]
    B, n, T = e["n_boot"], len(R.images), len(R.tiles)
    label, ref, pred = R.all("label"), R.all("ref"), np.moveaxis(R.all("pred"), 0, 1)                 # pred: tile x chip x case x image
    ok, was = pred == label[:, None], (ref == label)[None, :, None]
    lost, won = was & ~ok, ~was & ok
    key = [(int(r["tile"]), int(r["chip"]), int(r["bit"]), 0 if r["inputs"] == "image" else int(r["inputs"])) for r in R.sites]
    want = {(b, c, *k): (t, i, j) for t, b in enumerate(R.tiles) for i, c in enumerate(R.chips) for j, k in enumerate(CASES)}
    L.item("C sites.csv: every site, bit and length once", len(want), len(set(key) ^ set(want)) + len(key) - len(set(key)))
    rows = [(r, want[k]) for r, k in zip(R.sites, key) if k in want]
    L.item("C sites.csv: layers, images right to wrong and wrong to right", 3 * len(rows), sum((r["layer"] != layer[k[0]]) + (int(r["right_to_wrong"]) != lost[k].sum()) + (int(r["wrong_to_right"]) != won[k].sum()) for r, k in rows))
    A = table(R.path / "accuracy.csv")
    L.close("C accuracy.csv: images, right ones and mean lead without an error", [[c, n, (ref == label)[i].sum(), R.all("ref_lead")[i].astype(float).mean()] for i, c in enumerate(R.chips)],
            [[float(r[k]) for k in ("chip", "images", "right_without_an_error", "mean_lead")] for r in A], LEADS)
    # replicates: tiles within every stage, images; the same draw of the images for every chip
    Wt = draws(list(R.stage), B, e["seed_base"], 11)
    Wi = np.concatenate([np.ones((1, n)), ss(e["seed_base"], 12).multinomial(n, np.full(n, 1 / n), size=B)]) / n
    D = np.moveaxis(R.all("lead"), 0, 1).astype(float) - R.all("ref_lead").astype(float)[None, :, None]
    site = {"right_to_wrong": 100.0 * lost, "wrong_to_right": 100.0 * won, "classes_changed": 100.0 * (pred != ref[:, None]), "change_of_lead": D}
    site = {k: np.einsum("tcji,ri->jtr", v, Wi) / len(R.chips) for k, v in site.items()}                # case x tile x replicate
    site["loss"] = site["right_to_wrong"] - site["wrong_to_right"]
    reach = np.array([[max(1.0, (k or p) / p) for p in R.pos] for _, k in CASES])                       # images that one error reaches
    site["images_lost_per_100_errors"] = site["loss"] * reach[..., None]
    tw = np.array([R.J["tiles"][x] / layer.count(x) for x in layer])
    weight = {"tiles": tw, "conversions": tw * R.pos}
    ends = lambda v: [float(v[0]), *np.quantile(v[1:], [(1 - e["level"]) / 2, (1 + e["level"]) / 2])]  # noqa: E731

    def mean(what, case, scale, part):
        on = R.stage == part if part != "network" else np.ones(T, bool)
        w = (Wt * weight[scale])[:, on].T
        return (site[what][case][on] * w).sum(axis=0) / w.sum(axis=0)
    E, parts = table(R.path / "effect.csv"), ["network", *dict.fromkeys(R.stage)]
    key = [(int(r["bit"]), 0 if r["inputs"] == "image" else int(r["inputs"]), r["scale"], r["part"]) for r in E]
    want = {(*k, s, p) for k in CASES for s in SCALES for p in parts}
    L.item("C effect.csv: every bit, length, scale and part once", len(want), len(set(key) ^ want) + len(key) - len(set(key)))
    rows = [(r, k) for r, k in zip(E, key) if k in want]
    given = []
    for r, (b, k, s, p) in rows:
        on = R.stage == p if p != "network" else np.ones(T, bool)
        given.append(np.average([min(k, x) if k else x for x in R.pos[on]], weights=weight[s][on]))
    L.close("C effect.csv: inputs with the error per image", given, [float(r["inputs_with_the_error_per_image"]) for r, _ in rows])
    for w in WHAT:
        L.close(f"C effect.csv: {w} with its intervals", [ends(mean(w, CASES.index(k[:2]), *k[2:])) for _, k in rows], [[float(r[w + x]) for x in ("", "_lo", "_hi")] for r, _ in rows], LEADS if w == "change_of_lead" else EXACT)
    # images that change sides in a row, whatever the weights; the bound of no event in the pairs of chip and image of the tile with the largest weight (3 events, 95 %), in points
    count, bound = [], []
    for _, (b, k, s, p) in rows:
        on, j = R.stage == p if p != "network" else np.ones(T, bool), CASES.index((b, k))
        x = [int(v[on][:, :, j].sum()) for v in (lost, won)]
        count.append([*x, int(on.sum()) * len(R.chips) * n])
        w = weight[s][on]
        bound.append(100 * 3 / (len(R.chips) * n) * w.max() / w.sum())
    L.close("C effect.csv: images right to wrong and wrong to right, pairs of site and image", count, [[float(r[k]) for k in ("right_to_wrong_images", "wrong_to_right_images", "pairs")] for r, _ in rows])
    L.close("C effect.csv: bound without an event", bound, [float(r["bound_without_an_event"]) for r, _ in rows])
    est = {f"P{i + 1}": mean("loss", CASES.index((7, k)), "tiles", "network") for i, k in enumerate(LENGTHS)}
    est["P5"] = est["P4"] - mean("loss", CASES.index((6, 0)), "tiles", "network")
    p = {k: max(2 / B, min(1.0, 2 * min((np.round(v[1:], 9) <= 0).mean(), (np.round(v[1:], 9) >= 0).mean()))) for k, v in est.items()}
    holm, h = {}, 0.0
    for i, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - i)))
        holm[k] = h
    Q = table(R.path / "primary.csv")
    L.item("C primary.csv: the five claims", len(est), [r["id"] for r in Q] != list(est))
    Q = [r for r in Q if r["id"] in est]
    L.close("C primary.csv: estimates and intervals", [ends(est[r["id"]]) for r in Q], [[float(r[k]) for k in ("estimate", "lo", "hi")] for r in Q])
    L.close("C primary.csv: p values, Holm", [[p[r["id"]], holm[r["id"]]] for r in Q], [[float(r[k]) for k in ("p_at_most", "p_holm")] for r in Q])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--visits", type=int, default=4, help="batches that are carried through the network again; 0: records and tables only")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    L = Log(R.path / "independent_check.txt")
    check_plan(R, L)
    check_network(R, L, min(a.visits, len(R.Z)))
    L.say(f"  {time.time() - t0:.0f} s")
    check_tables(R, L)
    L.say(f"  {time.time() - t0:.0f} s")
    L.say(f"OVERALL {'FAIL' if L.bad else 'PASS'}")
    return int(bool(L.bad))


if __name__ == "__main__":
    sys.exit(main())
