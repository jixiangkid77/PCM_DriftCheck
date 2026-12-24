#!/usr/bin/env python3
"""E14: the DAC codes of rebuilt blocks, in the run's arithmetic and in the check's.

For the given blocks this computes the block inputs twice: with the forward pass of
E14_workload.py (the run) and with the forward pass of e14_check.py (the check), both before
rounding to DAC codes. It lists every entry whose code differs, with both values in code units
and their distance to the rounding boundary, and rebuilds the block in the check's own block
routine with the run's codes, which must then equal the records exactly.

    python experiments/E14/independent/code_boundary.py --run results/E14/<runstamp> --blocks hwa:28 plain:14

The report is written to code_boundary.txt in the run directory.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
sys.path.insert(0, str(HERE))

import E14_workload as W  # noqa: E402
import e14_check as C  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import E14Config  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402


def run_raw(net, blocks, sel, idx, pos, aq, e14):
    """The run's layer inputs at the block entries, before the DAC (float32), and its codes."""
    Wt, T, R = W.load_inputs(net)
    specs = W.layer_specs(Wt)
    M0 = {n: W.as_matrix(Wt[sp[0]]) for n, sp in specs.items()}
    raw = {bi: np.zeros((len(pos[bi]), e14.tile), np.float32) for bi in sel}
    for i0 in range(0, len(idx), e14.batch):
        n_b = len(idx[i0:i0 + e14.batch])

        def hook(name, inp):
            for bi in sel:
                if blocks[bi][0] != name:
                    continue
                _, k, s, pad, _, _ = specs[name]
                xp = np.pad(inp, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else inp
                p = pos[bi]
                ii = np.nonzero((p[:, 0] >= i0) & (p[:, 0] < i0 + n_b))[0]
                if ii.size == 0:
                    continue
                j = np.arange(blocks[bi][1], blocks[bi][1] + e14.tile)
                ch, ky, kx = j // (k * k), (j // k) % k, j % k
                im = (p[ii, 0] - i0)[:, None]
                raw[bi][ii] = xp[im, ch[None, :], (p[ii, 1] * s)[:, None] + ky[None, :], (p[ii, 2] * s)[:, None] + kx[None, :]]

        W.forward(W.images(T, R, idx[i0:i0 + e14.batch]), Wt, M0, specs, None, e14.dac_bits, hook)
    return raw


def run_codes(net, bi, blocks, aq, e14):
    """Calibration and evaluation codes of one block in the run's arithmetic, and the values before rounding."""
    Wt, T, R = W.load_inputs(net)
    specs = W.layer_specs(Wt)
    M0 = {n: W.as_matrix(Wt[sp[0]]) for n, sp in specs.items()}
    cal_idx, ev_idx, _ = W.splits(e14, len(T["y"]))
    hw = W.output_sizes(Wt, M0, specs, T, R, cal_idx)
    out = []
    for part, (idx, n) in enumerate(((cal_idx, e14.n_cal), (ev_idx, e14.n_eval))):
        pos = W.sample_positions(blocks, specs, hw, len(idx), n, e14, part)
        u = np.clip(run_raw(net, blocks, [bi], idx, pos, aq, e14)[bi] / aq[blocks[bi][0]], 0.0, 1.0) * (2 ** e14.dac_bits - 1)
        out.append((np.round(u).astype(np.uint8), u))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--blocks", nargs="+", required=True, metavar="NET:BLOCK")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    e14 = E14Config()
    t_grid = list(cfg["plan"]["t_grid"])
    meta = json.loads((run / "partial" / "detection.json").read_text(encoding="utf-8"))
    blocks = [tuple(b) for b in meta["blocks"]]
    Z = np.load(run / "records" / "detection.npz")
    P = C.Plan(cfg["plan"]["e14"])
    dev = MODELS[e14.model]
    e9 = E9Config()
    laws = build_laws(0, E11_VARIANTS[0], e9, E11Config(), t_grid)
    th_e11 = {(k.split("|")[0], k.split("|")[1]): v for k, v in meta["theta_e11"].items()}
    lv = 2 ** e14.dac_bits - 1
    out = [f"# E14 DAC codes of rebuilt blocks, run arithmetic against check arithmetic ({run.name})"]
    ok_all = True
    want = {}
    for s in args.blocks:
        n, b = s.split(":")
        want.setdefault(n, []).append(int(b))
    for net, sel in want.items():
        T = dict(np.load(W.DATA / "test_set.npz"))
        cal_idx, ev_idx, _ = W.splits(e14, len(T["y"]))
        Wt, _, R = W.load_inputs(net)
        specs = W.layer_specs(Wt)
        M0 = {n: W.as_matrix(Wt[sp[0]]) for n, sp in specs.items()}
        hw = W.output_sizes(Wt, M0, specs, T, R, cal_idx)
        pc = W.sample_positions(blocks, specs, hw, len(cal_idx), e14.n_cal, e14, 0)
        pe = W.sample_positions(blocks, specs, hw, len(ev_idx), e14.n_eval, e14, 1)
        aq = meta["aq"][net]
        rc = run_raw(net, blocks, sel, cal_idx, pc, aq, e14)
        re_ = run_raw(net, blocks, sel, ev_idx, pe, aq, e14)
        cnet = C.Network(net)
        _, kc = C.image_pass(cnet, T, cal_idx, P, False, {bi: (blocks[bi][0], blocks[bi][1], pc[bi]) for bi in sel})
        _, ke = C.image_pass(cnet, T, ev_idx, P, False, {bi: (blocks[bi][0], blocks[bi][1], pe[bi]) for bi in sel})
        for bi in sel:
            layer = blocks[bi][0]
            a = aq[layer]
            run_codes, chk_codes = {}, {}
            for part, r_, k_ in (("calibration", rc, kc), ("evaluation", re_, ke)):
                u_run = np.clip(r_[bi] / a, 0.0, 1.0) * lv
                u_chk = np.clip(k_[bi] / a, 0.0, 1.0) * lv
                c_run = np.round(u_run).astype(np.uint8)
                c_chk = np.round(u_chk).astype(np.uint8)
                run_codes[part], chk_codes[part] = c_run, c_chk
                d = np.argwhere(c_run != c_chk)
                gap = np.abs(u_run - u_chk)
                out.append(f"{net} block {bi} ({layer}) {part}: {len(d)} of {c_run.size} codes differ; "
                           f"largest |run - check| before rounding {float(gap.max()):.2e} codes")
                for (i, j) in d:
                    out.append(f"    inference {i} row {j}: run {u_run[i, j]:.7f}, check {u_chk[i, j]:.7f}, "
                               f"codes {c_run[i, j]} / {c_chk[i, j]}, distance of the run value to the boundary "
                               f"{abs(u_run[i, j] - np.floor(u_run[i, j]) - 0.5):.2e}")
            Wm = M0[layer].astype(np.float64)
            Wn = Wm / float(np.abs(Wm).max())
            mine = C.rebuild_block(bi, blocks[bi], Wn, run_codes["calibration"], run_codes["evaluation"], dev, t_grid,
                                   laws, th_e11, P, e9.g_ref)
            ok = C.agrees(mine, C.record_of(Z, net, bi))
            ok_all &= ok
            out.append(f"{net} block {bi}: the check's block routine with the run's codes equals the records: {ok}")
    out.append(f"code boundary check: {'PASS' if ok_all else 'FAIL'}")
    (run / "code_boundary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
