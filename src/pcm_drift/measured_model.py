"""Residual variance law of the differential encoding under measured device statistics.

The extension of the two-component law (device part + value part) used by E9.
For a logical value v the two devices of the pair have the targets
g+ = g_min + (1 - g_min) max(v, 0) and g- = g_min + (1 - g_min) max(-v, 0)
(relative to g_max). With the device model of `devices.py`,

  m1(g, t) = E[g_p] E[tau^-nu]                          tau = t / t0
  m2(g, t) = E[g_p^2 (1 + q(g_p)^2 F(t)^2)] E[tau^-2nu]

(the zero clamp of a read is not applied; it moves E[Delta^2] by less than
0.1 % for pcmlike and not at all for the HERMES models). Per logical cell
h(v, t) = m1(g+) - m1(g-) and Ve(v, t) = var(g+) + var(g-). The group defect
Delta = L_ck - lam sum_j L_j of a row, with the checksum value
u = clip(lam sum_j w_j), lam = c/m, has zero mean and

  E[Delta^2] = E[Ve(u)] + lam^2 m E[Ve(w)] + E[(h(u) - lam sum_j h(w_j))^2]

(device part, value part). Rows are independent and x_i is uniform on [0, 1),
so the pooled direct-readout residual has variance R E[x^2] E[Delta^2] with
E[x^2] = 1/3. The ratio readout multiplies it by E[s^2], s = G_ref(t0) / G_ref(t)
for a reference cell programmed to g_ref and read at t0 and at t with
independent read draws (s = 1 at t0, where the stored reading is the t0
reading).

The device expectations are evaluated on dense Gaussian grids, the value part
by a fixed-seed Monte Carlo over weight rows that is shared by all time points.
"""

from __future__ import annotations

import numpy as np

from .devices import DeviceModel, read_factor

__all__ = ["MeasuredLaw"]

_Z = np.linspace(-8.0, 8.0, 1601)
_WZ = np.exp(-0.5 * _Z ** 2)
_WZ /= _WZ.sum()
_ZR = np.linspace(-6.0, 6.0, 1201)      # read draws inside s, truncated at 6 standard deviations
_WR = np.exp(-0.5 * _ZR ** 2)
_WR /= _WR.sum()


class MeasuredLaw:
    def __init__(self, dev: DeviceModel, g_min: float, w_sigma: float = 0.5, R: int = 128,
                 g_ref: float = 0.5, n_rows: int = 400_000, seed: int = 20261220,
                 read_noise: bool = True, drift: bool = True, prog_noise: bool = True):
        self.dev, self.g_min, self.w_sigma, self.R, self.g_ref = dev, g_min, w_sigma, R, g_ref
        self.n_rows, self.seed = n_rows, seed
        self.read_noise, self.drift, self.prog_noise = read_noise, drift, prog_noise
        self._v = np.linspace(-1.0, 1.0, 4001)   # value grid for h and Ve
        self._cache = {}

    # ---- one device ----------------------------------------------------------
    def _prog_moments(self, g, F):
        """E[g_p], E[g_p^2 (1 + q(g_p)^2 F^2)] on the target grid g (vector)."""
        sp = self.dev.sigma_prog(g) if self.prog_noise else np.zeros_like(g)
        gp = np.maximum(g[:, None] + sp[:, None] * _Z[None, :], 0.0)
        q = self.dev.q_read(gp) if self.read_noise else np.zeros_like(gp)
        e1 = gp @ _WZ
        e2 = (gp ** 2 * (1.0 + (q * F) ** 2)) @ _WZ
        return e1, e2

    def _drift_moments(self, g, tau):
        """E[tau^-nu], E[tau^-2nu] on the target grid g."""
        if tau <= 1.0 or not self.drift:
            one = np.ones_like(g)
            return one, one
        mu, sd = self.dev.nu_params(g)
        nu = np.abs(mu[:, None] + sd[:, None] * _Z[None, :])
        lt = np.log(tau)
        return np.exp(-nu * lt) @ _WZ, np.exp(-2.0 * nu * lt) @ _WZ

    def cell_moments(self, g, t_rel):
        F = float(self.dev.read_factor(t_rel))
        e1, e2 = self._prog_moments(g, F)
        d1, d2 = self._drift_moments(g, float(t_rel))
        m1 = e1 * d1
        return m1, e2 * d2 - m1 ** 2

    def logical(self, t_rel):
        """h(v) and Ve(v) on the value grid."""
        v = self._v
        gp_t = self.g_min + (1.0 - self.g_min) * np.maximum(v, 0.0)
        gn_t = self.g_min + (1.0 - self.g_min) * np.maximum(-v, 0.0)
        m1p, vp = self.cell_moments(gp_t, t_rel)
        m1n, vn = self.cell_moments(gn_t, t_rel)
        return m1p - m1n, vp + vn

    # ---- group defect --------------------------------------------------------
    def _rows(self, m, c):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, m, c]))
        w = np.clip(rng.normal(0.0, self.w_sigma, (self.n_rows, m)), -1.0, 1.0)
        u = np.clip((c / m) * w.sum(axis=1), -1.0, 1.0)
        return w, u

    def defect_moments(self, m, c, t_grid):
        """Per t: E[Delta^2], its device part and its value part."""
        key = (m, c, tuple(float(t) for t in t_grid))
        if key in self._cache:
            return self._cache[key]
        lam = c / m
        w, u = self._rows(m, c)
        out = []
        for t in t_grid:
            h, ve = self.logical(t)
            hw = np.interp(w, self._v, h)
            hu = np.interp(u, self._v, h)
            vw = np.interp(w, self._v, ve)
            vu = np.interp(u, self._v, ve)
            dev_part = float(vu.mean() + lam ** 2 * vw.sum(axis=1).mean())
            val_part = float(np.mean((hu - lam * hw.sum(axis=1)) ** 2))
            out.append((dev_part + val_part, dev_part, val_part))
        self._cache[key] = out
        return out

    # ---- reference cell ------------------------------------------------------
    def es2(self, t_rel):
        """E[s^2], s = G_ref(t0) / G_ref(t)."""
        if t_rel <= 1.0:
            return 1.0
        g = np.array([self.g_ref])
        sp = self.dev.sigma_prog(g) if self.prog_noise else np.zeros(1)
        gp = np.maximum(g[0] + sp[0] * _Z, 0.0)
        q = self.dev.q_read(gp) if self.read_noise else np.zeros_like(gp)
        F0 = float(self.dev.read_factor(1.0))
        Ft = float(self.dev.read_factor(t_rel))
        num = 1.0 + (q * F0) ** 2                                            # E[(1 + a0 eta0)^2]
        den = (1.0 / (1.0 + np.outer(q * Ft, _ZR)) ** 2) @ _WR               # E[1 / (1 + at eta)^2]
        ratio = float((num * den) @ _WZ)
        if not self.drift:
            return ratio
        mu, sd = self.dev.nu_params(g)
        nu = np.abs(mu[0] + sd[0] * _Z)
        return ratio * float(np.exp(2.0 * nu * np.log(t_rel)) @ _WZ)

    def sigma_r(self, m, c, t_grid, ratio):
        """Pooled residual standard deviation per t (direct or ratio readout)."""
        out = []
        for t, (e2, _, _) in zip(t_grid, self.defect_moments(m, c, t_grid)):
            var = self.R * (1.0 / 3.0) * e2
            if ratio:
                var *= self.es2(t)
            out.append(float(np.sqrt(var)))
        return np.asarray(out)
