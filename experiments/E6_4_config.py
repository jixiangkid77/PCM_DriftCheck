"""E6.4 parameters: the digitized checker of E6 with the checksum columns digitized at 10 bits and
the data columns at 8 bits, and with every column at 10 bits, both through the PWL band
evaluator, at ensemble scale.

The slice, bit widths of the evaluator, the gate (`E6Config`), the arrays and calibration of
E6.2 (`E62Config`, E3.1's branches) and the RTL helpers of E6 (`alarm_of`, `pwl_eval_int`,
`seg_u_of_L`, `LMAX`) are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E64Config", "VARIANTS"]

# (name, bits of the checksum columns, bits of the data columns, threshold mode)
#   pwl: the 32-segment PWL evaluator with coefficients formed for the variant
#   register: the rounded register value per time point (E6.2's mode at 6 and 10 bits)
VARIANTS = (
    ("b8_pwl", 8, 8, "pwl"),             # E6.2's main design
    ("b10_register", 10, 10, "register"),  # E6.2's 10-bit rows
    ("b10_pwl", 10, 10, "pwl"),
    ("ck10_d8_pwl", 10, 8, "pwl"),
    ("ck10_d8_register", 10, 8, "register"),
)


@dataclass(frozen=True)
class E64Config:
    r0_e62_run: str = "20261220_1350"
