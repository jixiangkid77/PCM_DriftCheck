"""Measurement-fitted PCM device statistics for the E9 series.

Three published models, written as the noise models of the IBM Analog Hardware
Acceleration Kit (aihwkit 1.2.0, `aihwkit/inference/noise/hermes.py` and
`pcm.py`) define them:

  hermes1   one device per polarity on the HERMES chip (Le Gallo et al.,
            Nat. Electron. 2023): g_max 10.35 uS, t0 = 200 s, t_read = 512 ns
  hermes2   two devices per polarity, treated as one device of twice the range
            as aihwkit does (Vasilopoulos et al., TED 2023 for the programming):
            g_max 20.7 uS, t0 = 300 s
  pcmlike   the earlier statistical PCM model (Nandakumar et al., ICECS 2019):
            g_max 25 uS, t0 = 20 s, t_read = 250 ns

Conductances are relative to g_max of the model. A device programmed to the
target g is

  g_p   = max(g + sigma_p(g) xi, 0)                 programming
  nu    = |mu_nu(g) + sigma_nu(g) zeta|             drift exponent, drawn from the target
  G(t)  = g_p (t / t0)^(-nu)                        drift, t >= t0 (t in seconds)
  G_r   = max(G + |G| q(g_p) F(t) eta, 0)           read: accumulated 1/f noise
  F(t)  = sqrt(ln((t + t_read) / (2 t_read)))

with xi, zeta, eta standard normal. These are the formulas of aihwkit; the
check E9 G1 runs the aihwkit source itself on the same normal draws.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DeviceModel", "MODELS", "read_factor"]

_ZERO_CLIP = 1e-7


@dataclass(frozen=True)
class DeviceModel:
    name: str
    g_max_uS: float
    t0_s: float
    t_read_s: float
    prog_coeff: tuple      # polynomial in g/g_max, result in uS at the reference g_max
    prog_ref_uS: float
    family: str            # "hermes1", "hermes2" or "pcmlike"

    # ---- programming -------------------------------------------------------
    def sigma_prog(self, g):
        """Programming standard deviation, relative to g_max, at target g (relative)."""
        g = np.asarray(g, dtype=float)
        s = np.full_like(g, self.prog_coeff[0])
        mat = np.ones_like(g)
        for coeff in self.prog_coeff[1:]:
            mat = mat * g
            s = s + mat * coeff
        # aihwkit: sig = poly(g) * g_max / ref (uS); relative to g_max: poly(g) / ref
        return s / self.prog_ref_uS

    def program(self, g, xi):
        return np.maximum(g + self.sigma_prog(g) * xi, 0.0)

    # ---- drift exponent ----------------------------------------------------
    def nu_params(self, g):
        """(mu_nu, sigma_nu) at target g (relative)."""
        g = np.maximum(np.abs(np.asarray(g, dtype=float)), _ZERO_CLIP)
        if self.family == "pcmlike":
            mu = np.clip(-0.0155 * np.log(g) + 0.0244, 0.049, 0.1)
            sd = np.clip(-0.0125 * np.log(g) - 0.0059, 0.008, 0.045)
            return mu, sd
        mu = np.where(g < 0.0945, np.clip(-0.0387 * np.log(g) - 0.0182, 0.0720, 0.13),
                      -0.0436 * g ** 2 - 0.0126 * g + 0.0736)
        if self.family == "hermes1":
            sd = np.where(g < 0.3039, np.clip(-0.0120 * np.log(g) - 0.0023, 0.0124, 0.04),
                          -0.0165 * g ** 2 + 0.0116 * g + 0.0104)
        else:  # hermes2
            sd = np.where(g < 0.3055, np.clip(-0.0117 * np.log(g) - 0.0057, 0.0091, 0.04),
                          -0.0118 * g ** 2 + 0.0093 * g + 0.0073)
        return mu, sd

    def drift_nu(self, g, zeta):
        mu, sd = self.nu_params(g)
        return np.maximum(np.abs(mu + sd * zeta), 0.0)

    # ---- read noise --------------------------------------------------------
    def q_read(self, g_p):
        """Relative read-noise amplitude q at programmed conductance g_p (relative)."""
        g = np.abs(np.asarray(g_p, dtype=float))
        if self.family == "pcmlike":
            with np.errstate(divide="ignore"):
                return np.minimum(0.0088 / np.maximum(g ** 0.65, 1e-3), 0.2)
        if self.family == "hermes1":
            with np.errstate(divide="ignore", invalid="ignore"):
                lo = np.clip(-0.0078 * np.log(g) + 0.0038, 0.0179, 0.04)
            hi = 0.0664 * g ** 3 - 0.1352 * g ** 2 + 0.0768 * g + 0.0088
            return np.where(g < 0.1591, lo, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.clip(-0.0117 * np.log(g) - 0.0069, 0.015, 0.04)
        hi = 0.0069 * g ** 3 - 0.0280 * g ** 2 + 0.0211 * g + 0.0123
        return np.where(g < 0.16, lo, hi)

    def read_factor(self, t_rel):
        return read_factor(self.t0_s * np.asarray(t_rel, dtype=float), self.t_read_s)

    # ---- conductance at a read ---------------------------------------------
    def drifted(self, g_p, nu, t_rel):
        t_rel = float(t_rel)
        return g_p if t_rel <= 1.0 else g_p * t_rel ** (-nu)

    def read(self, g_p, G, t_rel, eta):
        return np.maximum(G + np.abs(G) * self.q_read(g_p) * self.read_factor(t_rel) * eta, 0.0)


def read_factor(t_s, t_read_s):
    """F(t) = sqrt(ln((t + t_read) / (2 t_read))), t in seconds."""
    return np.sqrt(np.log((np.asarray(t_s, dtype=float) + t_read_s) / (2.0 * t_read_s)))


MODELS = {
    "hermes1": DeviceModel("hermes1", 10.35, 200.0, 512e-9,
                           (0.15781817, 2.32443916, -2.16310839, 0.68841818), 10.35, "hermes1"),
    "hermes2": DeviceModel("hermes2", 20.7, 300.0, 512e-9,
                           (0.16603222, 4.71806468, -8.48101252, 4.68961419), 20.7, "hermes2"),
    "pcmlike": DeviceModel("pcmlike", 25.0, 20.0, 250e-9,
                           (0.26348, 1.9650, -1.1731), 25.0, "pcmlike"),
}
