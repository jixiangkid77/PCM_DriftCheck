#!/usr/bin/env python3
"""Independent check of an E14.11 run, written from experiments/E14.11/E14_11_protocol.md and the plan; the experiment code is not used. Own tiles, networks with a
fault, development windows and averages are those of the checks of E14.8, E14.7, E18.1 and E17.12.

  A  plan against the protocol, hashed inputs, the harmful faults of E14.10, which batches were run
  B  own tiles of two chips of the ResNet-18 at every other age: converter steps, mean squares, factor of the law, window sums
  C  one batch of images of each network at each age with new losses, through a network of its own: classes, and by how much a fault changes the lead of the right class
     (its score minus the best of the others). The order of summation moves a sum at the edge between two codes, so this is compared with two orders of summation
  D  losses, reports and every table from the records, with intervals, p values and Holm

    python experiments/E14.11/independent/e1411_check.py results/E14.11/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E17.12", "E14.7", "E14.8", "E18", "E18.1")]
import e148_check as c148  # noqa: E402
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
import e181_check as c181  # noqa: E402
from e147_check import Chip, lead, rms  # noqa: E402
from e17_check import ss  # noqa: E402
from e1711_check import Log, compare, hashes, plan_of, table  # noqa: E402
from e1712_check import NEAR, Sample, check_table, claims, ends, resnet_sample  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E17.6": "20261225_1704", "E14.7": "20261226_1658", "E14.8": "20261227_0020", "E18": "20261228_0318", "E18.1": "20261228_0551", "E14.10": "20261229_0444"}
FULL = {"seed_base": 20261430, "n_further": 2000, "n_boot": 1000}
ALWAYS = {"t": [1.0, 1e2, 1e4, 1e6], "t_known": 1e4, "t_loss": [1.0, 1e6], "batch": 50, "corr": 0.65, "claim": 0.9, "level": 0.95}
FAULTS = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
RULES, QUARTERS, SPANS, HARM, M, ROWS = [["constant", "none", "t0"], ["law", "p1", "law"], ["median", "p1", "median"]], {"full": 0.005, "quarter": 0.00125}, [1, 10], 0.01, 16, 128
MOST = 12                                                                    # faults per batch of part C
at_ = lambda k: REPO / "results" / k / RUNS[k]  # noqa: E731


def sizes(log, name, pairs, base):
    """Change of the lead in the run along the change here, over the same between the two orders of summation; tolerance as in the check of E14.10."""
    both = sum(float((x * y).sum()) for x, y, _ in pairs)
    tol = 0.02 + (4 * math.sqrt(sum(float((((x + y) / 2 * (x - y)) ** 2).sum()) for x, y, _ in pairs)) + sum(float(((x - y) ** 2).sum()) / 2 for x, y, _ in pairs)) / abs(both)
    v = sum(float(((x + y) / 2 * z).sum()) for x, y, z in pairs) / both
    # the two orders share most of their rounding, whose square stays in the sum below the fraction: with the scatter to the run without a fault as its size the fraction falls to 1 - noise
    a, b = base
    n = sum(len(x) for x, *_ in pairs)
    noise = n * rms(a) ** 2 / both
    log.item(f"{name}: size of the change of the lead by a fault over that here", n, int(not 1 - noise - tol <= v <= 1 + tol), None, f"{v:.3f}, 1 within {tol:.3f}, less by up to {noise:.3f} for rounding")
    # the order of the sums differs everywhere from that of the run, so most images have a code that fell to the other side; the difference has to be small against what a fault does
    m, o = float(np.median(np.abs(a))), rms(np.concatenate([x for x, *_ in pairs]))
    log.item(f"{name}: lead without a fault", len(a), int(m > 0.25 * o), None, f"median difference {m:.3f}, change by a fault {o:.2f} (root mean square); scatter {rms(a):.3f}, between two orders of summation here {rms(b):.3f}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e14_11"], P["smoke"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, images, replicates, rules, shares, spans, faults, runs", len(want) + 6, sum(e[k] != v for k, v in want.items()) + (P["rules"] != RULES) + (P["shares"] != QUARTERS) + (P["spans"] != SPANS)
             + (P["faults"] != FAULTS) + (P["harm"] != HARM) + (P["runs"] != RUNS))
    hashes(log, cfg, smoke)
    harmful, old = {"resnet": [], "vit": []}, {}
    for r in table(at_("E14.10") / "cases.csv"):
        if r["further_images"] == "2000" and int(r["lost_further"]) > HARM * 2000:
            k = int(r["tile"]), int(r["chip"]), FAULTS.index(r["fault"])
            harmful[r["network"]].append(k)
            old[(r["network"], *k)] = r
    T, n_batch = e["t"], e["n_further"] // e["batch"]
    known, new = T.index(e["t_known"]), [T.index(t) for t in e["t_loss"]]
    for n in harmful:
        harmful[n].sort()
        harmful[n] = [k for k in harmful[n] if not smoke or k[1] == harmful[n][0][1]]
    mine = lambda n: sorted({c for _, c, _ in harmful[n]})  # noqa: E731
    jobs = {f"loss_{n}_{ti}_{c}_{k}" for n in harmful for ti in new for c in mine(n) for k in range(n_batch)} | {f"loss_{n}_{known}_{mine(n)[0]}_{k}" for n in harmful for k in range(2)}
    log.item("A batches of images, own tiles", len(jobs), len(jobs ^ {p.stem for p in (run / "partial").glob("*.npz")}) + len({f"own_resnet_{ti}_{c}_0" for ti in range(4) if ti != known for c in mine("resnet")} ^ {p.stem for p in (run / "records").glob("*.npz")}))
    # inputs
    p17, p2 = plan_of(at_("E17")), plan_of(at_("E17.2"))
    J = json.loads((at_("E17") / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bu, seed = J["blocks"]["use"], p17["e17"]["seed_base"]
    net = c17.Net()
    order = ss(20261236, 1).permutation(len(net.y))
    ranges = c17.Ranges(net, order[:p17["e14"]["n_cal_img"]], p17["e17"]["n_store"])
    R18 = c18.Run(at_("E18"))
    N18 = c18.Net(R18)
    tiles18, D18 = N18.tiles[1], {n: R18.design()[n + ".step"].astype(float) for n in N18.names}
    # B
    # the check of E14.8 knows the sums of the healthy columns at an edge between two codes, not those of an open line: up to one window in a thousand may differ by a step
    c148.line = lambda what, n, bad, note="": log.item(what, n, 0 if "window sums" in what and bad <= 1e-3 * n else bad, None, note.strip("[]") + (f"; {bad} above the tolerance" if bad else ""))
    raw = c148.unrounded(net, ranges, order[:p17["e17"]["n_store"]])
    for c in dict.fromkeys(mine("resnet")[:: max(len(mine("resnet")) - 1, 1)]):
        for ti in [i for i in range(4) if i != known]:
            own = {c: dict(np.load(run / "records" / f"own_resnet_{ti}_{c}_0.npz"))}
            log.item(f"B chip {c}, {T[ti]:g} t0:", 1, 0)
            c148.own_tiles({"e14_7": {"t": T[ti]}, "e14_8": {"corr": e["corr"]}, "column": FAULTS}, {"E17": at_("E17"), "E17.2": at_("E17.2" if c < 16 else "E17.6")}, p17, p2, net, ranges, [c], sorted({b for b, d, _ in harmful["resnet"] if d == c}), bu, own, raw)
    # C
    a0 = p17["e17"]["first_image"] + p17["e17"]["n_store"] + p17["e17"]["n_use"]
    images = {"resnet": order[a0:a0 + e["n_further"]], "vit": ss(R18.seed, 0).permutation(len(N18.y))[len(N18.cal) + sum(len(v) for v in N18.images):][:e["n_further"]]}
    for ti in new:
        for n in harmful:
            c = mine(n)[len(mine(n)) // 2]
            k = max(range(n_batch), key=lambda k: (lambda z: (z["pred"] != z["ref"]).sum())(np.load(run / "partial" / f"loss_{n}_{ti}_{c}_{k}.npz")))              # the batch with most changed classes
            z, idx, name = np.load(run / "partial" / f"loss_{n}_{ti}_{c}_{k}.npz"), images[n][k * e["batch"]:(k + 1) * e["batch"]], f"C {n}, chip {c}, {T[ti]:g} t0"
            y = (net.y if n == "resnet" else N18.y)[idx].astype(int)
            log.item(f"{name}: labels", len(y), int((y != z["label"]).sum()))
            moved = z["pred_lead"].astype(float) - z["ref_lead"]
            pick = np.argsort(-rms(moved, axis=1), kind="stable")[:MOST]
            if n == "resnet":
                chip, x = Chip(net, ranges, (seed, 9, 1, c), T[ti], 1 + 2 * p17["e17"]["t"].index(T[ti])), net.x(idx)
                (s0, k0), (s1, k1) = chip.run(x), chip.run(x, order=1)
            else:
                R = SimpleNamespace(net=N18, e18=R18, age=ti, e={"t": T[ti]}, tiles=tiles18)
                chip, k0, k1 = c181.Chip(R, D18, c), [], []
                s0, s1 = [chip.run(chip.start(idx, o), o, None, q) for o, q in ((0, k0), (1, k1))]
            L0, L1, pairs, cases = lead(s0, y), lead(s1, y), [], P["cases_vit"] if n == "vit" else FAULTS
            other = int((s0.argmax(axis=1) != z["ref"]).sum())
            for j in pick:
                b, f = int(z["cases"][j, 0]), cases[int(z["cases"][j, 1])]
                if n == "resnet":
                    ln, r0, c0, cb = bu[b]
                    p = c17.site(seed, b, c, len(net.V[ln][r0:r0 + ROWS]), cb // M)
                    fault = (f, r0, c0, cb, p["i1"], p["g"] * M + p["j1"], p["pol"])
                    a, o = chip.run(x, ln, fault, k0)[0], chip.run(x, ln, fault, k1, 1)[0]
                else:
                    fault = c181.fault_of(R, b, c, c181.FAULTS.index(f))
                    d = int(fault[0].split(".")[1])
                    a, o = chip.run(k0[d], 0, fault), chip.run(k1[d], 1, fault)
                other += int((a.argmax(axis=1) != z["pred"][j]).sum())
                pairs.append((lead(a, y) - L0, lead(o, y) - L1, moved[j]))
            sizes(log, name, pairs, (L0 - z["ref_lead"], L0 - L1))
            log.item(f"{name}: classes without a fault and with {len(pick)}", len(y) * (len(pick) + 1), other if other > 0.1 * len(y) * (len(pick) + 1) else 0, None, f"{other} other, up to 10 % allowed")
    # D
    lost, right = {}, {}
    for n in harmful:
        at, name = {k: i for i, k in enumerate(harmful[n])}, P["cases_vit"] if n == "vit" else None
        dirs = {known: [at_(k) / "partial" for k in (("E14.7", "E14.8", "E14.10") if n == "resnet" else ("E18.1",))]} | {ti: [run / "partial"] for ti in new}
        for ti, ds in dirs.items():
            v, seen, ok = np.zeros(len(at), int), np.zeros(len(at), int), np.zeros(len(at), int)
            for p in (p for d in ds for p in sorted(d.glob("*.npz"))):
                s = p.stem.split("_")
                if s[0] in ("use", "row") or (s[0] == "loss" and s[1:3] != [n, str(ti)]) or int(s[-1]) >= n_batch:
                    continue
                with np.load(p) as z:
                    fine = z["ref"] == z["label"]
                    for j, (b, f) in enumerate(z["cases"].tolist()):
                        f = f if name is None else (FAULTS.index(name[f]) if name[f] in FAULTS else -1)
                        i = at.get((b, int(s[-2]), f))
                        if i is not None:
                            v[i], seen[i], ok[i] = v[i] + int(fine.sum()) - int((z["pred"][j] == z["label"]).sum()), seen[i] + 1, ok[i] + int(fine.sum())
            log.item(f"D {n}, {T[ti]:g} t0: every fault on every batch of images", len(at), int((seen != n_batch).sum()))
            lost[n, ti], right[n, ti] = v, ok
        if not smoke:
            log.item(f"D {n}: losses at {T[known]:g} t0 are those of E14.10", len(at), int((lost[n, known] != [int(old[(n, *k)]["lost_further"]) for k in harmful[n]]).sum()))
    arm, rule_ = [a[0] for a in p17["arms"]].index("timed"), [a[0] for a in p17["rules"]]
    kind = [[x[0].split(".")[-1] for x in N18.tiles[s]] for s in (0, 1)]
    val, est, loss_ = {}, {}, {}
    n_img = n_batch * e["batch"]
    for n in harmful:
        s = list(harmful).index(n)
        if n == "resnet":
            S = resnet_sample(J, 0, 2)
            stage = S.stage
            cal = {o: [np.load(at_("E17") / "records" / f"cal_{b}.npz")["cal"][arm, rule_.index(f"{o}_shrunk")][..., :2].reshape(-1, 2) for b in range(len(stage[0]))] for o in ("none", "p1")}
        else:
            stage = kind
            cal = {o: [R18.record(0, b)["healthy"][c, 0].reshape(-1, 2) for b in range(len(kind[0]))] for o, c in (("p1", c18.PROBE), ("none", 1 - c18.PROBE))}
        S = Sample(stage, np.ones(len(stage[1])), {k: 1.0 for k in dict.fromkeys(stage[0])}, e["seed_base"], e["n_boot"])
        S.W = [c17.draws(list(q), e["n_boot"], e["seed_base"], 11, s, k) for k, q in enumerate(stage)]
        tile = np.array([b for b, *_ in harmful[n]])
        w = S.W[1][:, tile].astype(float)
        mean = lambda x, m: np.divide((x * w)[..., m].sum(axis=-1), w[:, m].sum(axis=1), out=np.full(np.shape(x)[:-1] if np.ndim(x) > 1 else len(w), np.nan), where=w[:, m].sum(axis=1) > 0)  # noqa: E731,B023
        every = np.ones(len(tile), bool)
        for ti in (known, *new):
            m = lost[n, ti] > HARM * n_img
            loss_[n, ti] = np.repeat(mean(np.broadcast_to(lost[n, ti] / n_img, w.shape), every)[None], 3, axis=0)
            val["cost", n, T[ti]] = [loss_[n, ti], np.repeat(mean(np.broadcast_to(m, w.shape), every)[None], 3, axis=0),
                                     [len(m), right[n, ti].mean() / n_img, np.median(lost[n, ti] / n_img), int((lost[n, ti] > HARM / 2 * n_img).sum()), int(m.sum())]]
        for rule, off, width in RULES:
            o = ("none", "p1").index(off)
            X = {}
            for ti in range(4):
                X[ti] = []
                for b, c, f in harmful[n]:
                    if n == "resnet":
                        with np.load(run / "records" / f"own_resnet_{ti}_{c}_0.npz" if ti != known else at_("E14.8" if c < 16 else "E14.10") / "records" / f"own_{c}.npz") as z:
                            x, a, m, rho = z[f"faulty_{b}"][o][:, f], z[f"ms_{b}"][o, 0], z[f"ms_{b}"][o, 1], float(z[f"rho_{b}"][o])
                    else:
                        z, i = R18.record(1, b), c18.PROBE if off == "p1" else 1 - c18.PROBE
                        x, a, m, rho = z["faulty"][i, ti, c][:, P["faults_e15"].index(FAULTS[f])], z["ms"][i, 0, c], z["ms"][i, ti, c], float(z["rho"][i, ti, c])
                    u = {"t0": 1.0, "law": rho, "median": float(np.median(np.sqrt(m / a)))}[width]
                    X[ti].append(x.astype(float) / [u, u * u])
                X[ti] = np.array(X[ti])
            for share, alpha in QUARTERS.items():
                lim = S.limits(cal[off], alpha)
                q = np.stack([lim[stage[1][b]] for b in tile], axis=1)                               # replicate x fault x 2
                for ti in range(4):
                    for span in SPANS:
                        D = np.empty((3, *q.shape[:2]))
                        for i, x in enumerate(X[ti]):
                            u, back = np.unique(q[:, i], axis=0, return_inverse=True)
                            for m, near in enumerate(NEAR):
                                D[m, :, i] = np.array([((x[:, 0] > a * (1 + near)) | (x[:, 1] > b * (1 + near))).reshape(-1, span).any(axis=1).mean() for a, b in u])[back.ravel()]
                        for which, m in [("at 1e4 t0", every)] + ([("at this age", lost[n, ti] > HARM * n_img)] if ti == known or ti in new else []):
                            val["coverage", n, rule, share, 100 * span, T[ti], which] = [mean(D, m), [int(m.sum()), int((D[1, 0][m] == 1).sum()), int((D[1, 0][m] < 0.5).sum())], float((D[1, 0] * lost[n, ti])[m].sum() / lost[n, ti][m].sum()) if (n, ti) in lost else None]
                        if rule == "law" and share == "quarter" and span == SPANS[-1]:
                            val["cases", n, T[ti]] = D[1, 0]
        low = np.min([val["coverage", n, "law", "quarter", 1000, T[ti], "at this age"][0] for ti in (known, *new)], axis=0)
        est[n] = [low - e["claim"], loss_[n, new[0]] - loss_[n, known]]
    whole = lambda v: v[:, np.isfinite(v).all(axis=0)]                       # a replicate in which no tile with such a fault was drawn has no share
    key = lambda x: (x["network"], x["rule"], x["limits"], int(x["inferences"]), float(x["t_rel"]), x["harmful"])  # noqa: E731
    C = {k[1:]: v for k, v in val.items() if k[0] == "coverage"}
    rows = check_table(log, run, "coverage", key, {k: whole(v[0]) for k, v in C.items()}, ("reported", "lo", "hi"), level=e["level"])
    log.item("D coverage.csv: numbers of faults", 3 * len(rows), sum([int(x[k]) for k in ("cases", "every_time", "less_than_half")] != C[key(x)][1] for x in rows))
    on = [x for x in rows if C[key(x)][2] is not None]
    log.item("D coverage.csv: share of the loss only where it was measured", len(rows), sum((x["loss_reported"] == "") != (C[key(x)][2] is None) for x in rows))
    compare(log, "D coverage.csv: share of the loss", [C[key(x)][2] for x in on], [float(x["loss_reported"]) for x in on])
    K = table(run / "cost.csv")
    log.item("D cost.csv: every row once", len(K), len({(x["network"], float(x["t_rel"])) for x in K} ^ {k[1:] for k in val if k[0] == "cost"}))
    names = ("cases", "accuracy_without", "lost_median", "above_half_a_point", "harmful")
    compare(log, "D cost.csv: values and intervals", [[*ends(whole(v[0]), e["level"])[1], *ends(whole(v[1]), e["level"])[1], *v[2]] for x in K for v in [val["cost", x["network"], float(x["t_rel"])]]],
            [[float(x[k]) for k in ("lost_mean", "lo", "hi", "harmful_share", "harmful_share_lo", "harmful_share_hi", *names)] for x in K])
    A = table(run / "cases.csv")
    where = {(n, *k): i for n in harmful for i, k in enumerate(harmful[n])}
    log.item("D cases.csv: every row once", 4 * len(where), len({(x["network"], float(x["t_rel"]), x["tile"], x["chip"], x["fault"]) for x in A} ^ {(n, t, str(b), str(c), FAULTS[f]) for n, b, c, f in where for t in T}) + abs(len(A) - 4 * len(where)))
    i = lambda x: where[x["network"], int(x["tile"]), int(x["chip"]), FAULTS.index(x["fault"])]  # noqa: E731
    compare(log, "D cases.csv: reports", [val["cases", x["network"], float(x["t_rel"])][i(x)] for x in A], [float(x["reported"]) for x in A])
    A = [x for x in A if (x["network"], T.index(float(x["t_rel"]))) in lost]
    log.item("D cases.csv: images lost", len(A), sum(int(x["lost"]) != lost[x["network"], T.index(float(x["t_rel"]))][i(x)] for x in A))
    claims(log, run / "primary.csv", {f"P{k + 1}": whole(v) for k, v in enumerate(est["resnet"] + est["vit"])}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
