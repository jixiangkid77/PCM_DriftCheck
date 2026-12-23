#!/usr/bin/env python3
"""E9 check G1: the device models against the aihwkit source on the same draws.

I run the unmodified aihwkit 1.2.0 noise-model files in third_party (the
HERMES model with one and with two devices, and the earlier PCM model) and the
models of `pcm_drift.devices` on the same standard normal draws, over a grid of
targets (including the branch points of the fitted curves) and read times, plus
one pass without programming noise so that the programmed conductance sits
exactly on the branch points of the read-noise curve, and
compare the programmed conductance, the drift exponent and the read
conductance value by value. The aihwkit files import torch only for
elementwise tensor operations; I give them a small numpy stand-in with the
same semantics for those operations (no gradient, no device), so the check
does not need torch.

Run from the project root:

    python experiments/E9/E9_g1_aihwkit.py [--out results/E9_G1]

Writes results/E9_G1/<runstamp>/g1.json and logs/E9_G1/E9_G1_<runstamp>.log; exit
status 0 when every value agrees to relative 1e-12 (absolute 1e-15 near 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402

THIRD = ROOT / "third_party" / "aihwkit_1_2_0_noise"


class _T(np.ndarray):
    """numpy array with the two torch methods the noise models call."""

    def clamp(self, min=None, max=None):  # noqa: A002
        return np.clip(self, min, max).view(_T)

    def clamp_(self, min=None, max=None):  # noqa: A002
        np.clip(self, min, max, out=self)
        return self


_DRAWS: deque = deque()


def _randn_like(x):
    d = _DRAWS.popleft()
    assert d.shape == np.shape(x), (d.shape, np.shape(x))
    return np.array(d, dtype=float).view(_T)


def _install_stand_ins():
    torch = types.ModuleType("torch")
    torch.Tensor = _T
    torch.abs = lambda x: np.abs(x)
    torch.clamp = lambda x, min=None, max=None: np.clip(x, min, max).view(_T)  # noqa: A002
    torch.log = lambda x: np.log(x)
    torch.zeros_like = lambda x: np.zeros_like(x)
    torch.randn_like = _randn_like
    # imported by pcm.py for its custom-drift class, which this check does not use
    torch.min, torch.max, torch.sort = np.min, np.max, np.sort
    torch.from_numpy = lambda x: np.asarray(x).view(_T)
    torch.equal = lambda a, b: bool(np.array_equal(a, b))
    autograd = types.ModuleType("torch.autograd")
    autograd.no_grad = lambda: (lambda f: f)
    torch.autograd = autograd
    sys.modules["torch"] = torch
    sys.modules["torch.autograd"] = autograd

    class BaseConductanceConverter:  # the models only need g_max from it
        pass

    class SinglePairConductanceConverter(BaseConductanceConverter):
        # defaults of aihwkit 1.2.0 (converter/conductance.py): g_max 25 uS, g_min 0
        def __init__(self, g_max=None, g_min=None):
            self.g_max = 25.0 if g_max is None else g_max
            self.g_min = 0.0 if g_min is None else g_min

    class BaseNoiseModel:
        def __init__(self, g_converter=None):
            self.g_converter = g_converter

    for name, attrs in (
        ("aihwkit", {}), ("aihwkit.inference", {}), ("aihwkit.inference.converter", {}),
        ("aihwkit.inference.converter.base", {"BaseConductanceConverter": BaseConductanceConverter}),
        ("aihwkit.inference.converter.conductance",
         {"SinglePairConductanceConverter": SinglePairConductanceConverter}),
        ("aihwkit.inference.noise", {}),
        ("aihwkit.inference.noise.base", {"BaseNoiseModel": BaseNoiseModel}),
    ):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod


def _load(fname):
    ns = {"__name__": f"aihwkit_third_party_{fname[:-3]}"}
    exec(compile((THIRD / fname).read_text(encoding="utf-8"), str(THIRD / fname), "exec"), ns)
    return ns


def _close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b) <= np.maximum(1e-12 * np.maximum(np.abs(a), np.abs(b)), 1e-15)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/E9_G1")
    args = ap.parse_args()
    paths = io_utils.resolve_paths(args.out, exp="E9_G1")
    log = io_utils.get_logger("E9_G1", paths.logs / f"E9_G1_{paths.runstamp}.log")
    log.info("E9 G1 run %s starting", paths.runstamp)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(THIRD.glob("*.py"))}
    log.info("aihwkit files: %s", ", ".join(f"{k} {v[:16]}" for k, v in hashes.items()))

    _install_stand_ins()
    hermes = _load("hermes.py")["HermesNoiseModel"]
    pcm = _load("pcm.py")["PCMLikeNoiseModel"]
    ref = {"hermes1": hermes(num_devices=1), "hermes2": hermes(num_devices=2), "pcmlike": pcm()}

    # targets: a dense grid, very small values and both sides of every branch point
    br = [0.0945, 0.1591, 0.16, 0.3039, 0.3055]
    g = np.unique(np.concatenate([np.linspace(0.0, 1.0, 201), [1e-9, 1e-7, 1e-4, 0.001, 0.01],
                                  [b * (1 + s) for b in br for s in (-1e-9, 0.0, 1e-9)]]))
    t_rels = [1.0, 1.0 + 1e-6, 10.0, 1e3, 1e6, 1e7]
    # one more pass at 1e3 with no programming noise: the programmed conductance then equals
    # the target, so the branch points of the read-noise curve are hit exactly as well
    passes = [(t, False) for t in t_rels] + [(1e3, True)]
    rep = 64
    G = np.repeat(g, rep)
    rng = np.random.default_rng(20261222)
    out, ok_all = {}, True
    for name, dev in MODELS.items():
        model = ref[name]
        g_uS = G * dev.g_max_uS
        res = {"programmed": 0, "nu": 0, "read": 0, "values": 0}
        for t_rel, no_prog in passes:
            xi, zeta, eta = rng.standard_normal((3, G.size))
            if no_prog:
                xi = np.zeros_like(xi)
            _DRAWS.clear()
            _DRAWS.extend([xi, zeta, eta])
            t_inf = (t_rel - 1.0) * dev.t0_s
            with np.errstate(divide="ignore", invalid="ignore"):  # log(0) on targets at 0, as in torch
                gp_a = np.asarray(model.apply_programming_noise_to_conductance(g_uS.copy().view(_T)))
                nu_a = np.asarray(model.generate_drift_coefficients(g_uS.copy().view(_T)))
                gr_a = np.asarray(model.apply_drift_noise_to_conductance(
                    gp_a.copy().view(_T), nu_a.view(_T), t_inf))
            gp_m = dev.program(G, xi)
            nu_m = dev.drift_nu(G, zeta)
            gr_m = dev.read(gp_m, dev.drifted(gp_m, nu_m, (t_inf + dev.t0_s) / dev.t0_s),
                            (t_inf + dev.t0_s) / dev.t0_s, eta)
            res["programmed"] += int((~_close(gp_a, gp_m * dev.g_max_uS)).sum())
            res["nu"] += int((~_close(nu_a, nu_m)).sum())
            res["read"] += int((~_close(gr_a, gr_m * dev.g_max_uS)).sum())
            res["values"] += 3 * G.size
        ok = res["programmed"] == res["nu"] == res["read"] == 0
        ok_all &= ok
        out[name] = res
        log.info("G1 %s: %d values over %d targets x %d draws x %d passes; differing: programmed %d, "
                 "drift exponent %d, read %d: %s", name, res["values"], g.size, rep, len(passes),
                 res["programmed"], res["nu"], res["read"], "PASS" if ok else "FAIL")
    io_utils.save_json({"runstamp": paths.runstamp, "aihwkit_sha256": hashes, "targets": g.tolist(),
                        "passes": passes, "draws_per_target": rep, "results": out},
                       paths.run_dir / "g1.json")
    log.info("G1 device models against the aihwkit source: %s", "PASS" if ok_all else "FAIL")
    log.info("E9 G1 run %s complete; every number above traces to %s", paths.runstamp, paths.run_dir)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
