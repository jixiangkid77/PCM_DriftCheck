"""E13 parameters: device deviations shared by the devices of a row, of a column or of the whole
array, the covariance term they add to the residual variance (Proposition 1), and the band's
false-alarm rate with the law that ignores the term and with the law that includes it.

The provisional model (`E1Config`, encoding b, E3's arrays and laws) and the main measured model
(E9 and E11, `hermes1`, one read state per time point) are unchanged apart from the shared part of
the standard normal deviations; with a shared fraction f = 0 the arrays are those of E3.1 and E11.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E13Config", "MODELS", "STRUCTURES", "QUANTITIES", "READOUTS"]

READOUTS = ("ratio", "direct")
MODELS = ("provisional", "hermes1")
# the devices that share one standard normal component: one per row (every device of the row), one per
# physical column (every device of the column; the two devices of a pair are separate columns), or one
# for the array (every device and the reference cell)
STRUCTURES = ("row", "column", "array")
# the deviation that is shared: the drift exponent or the programming deviation
QUANTITIES = ("nu", "prog")


@dataclass(frozen=True)
class E13Config:
    m: int = 16
    c: int = 1
    sigma_nu: float = 0.02               # provisional model: E3.1's main configuration
    n_cal: int = 500
    n_eval: int = 500
    f_grid: tuple = (0.1, 0.2, 0.3, 0.5)  # shared variance fraction; f = 0 is the baseline
    fpr0: float = 0.01

    # shared components: SeedSequence([seed_base, branch, array, structure index, quantity index]),
    # branch 131 for calibration and 132 for evaluation arrays; the same draws for every f
    seed_base: int = 20261234
    branch_cal: int = 131
    branch_eval: int = 132
    branch_bootstrap: int = 133

    # the covariance term: Gauss-Hermite nodes over the shared component and over the two independent
    # deviations of a device, a grid of target conductances, Monte Carlo rows for the value distribution
    n_gh_shared: int = 40
    n_gh_device: int = 20
    n_g_grid: int = 401
    n_rows_law: int = 20_000
    law_seed: int = 20261235

    # reproduction
    r0_e31_run: str = "20261220_0404"
    r0_e11_run: str = "20261220_1107"
