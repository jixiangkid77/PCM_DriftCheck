#!/usr/bin/env python3
"""The E13 independent check again with the law tolerance at 1e-8 (relative to the block's
largest value) instead of 1e-9; every other tolerance unchanged. The report is written to
independent_check_law_tol_1e-8.txt next to independent_check.txt, which is left as it was.

    python experiments/E13/independent/law_tolerance.py --run results/E13/<runstamp>
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e13_check  # noqa: E402


def main() -> int:
    run = Path(sys.argv[sys.argv.index("--run") + 1])
    rep = run / "independent_check.txt"
    keep = run / "independent_check.first.txt"
    shutil.copyfile(rep, keep)
    e13_check.TOL_LAW = 1e-8
    try:
        code = e13_check.main()
        shutil.move(rep, run / "independent_check_law_tol_1e-8.txt")
    finally:
        shutil.move(keep, rep)
    return code


if __name__ == "__main__":
    sys.exit(main())
