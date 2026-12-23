#!/usr/bin/env python3
"""E6.1: synthesis of the self-contained checker with the verified evaluator.

Correction to E6 Phase S.
E6_checker_flow.py synthesized checker_top with chparam BY and LOGM only, so
the netlist took the RTL default NSL = 4: a 16-entry evaluator that keeps only
the first 16 of the 32 entries of rtl/E6/pwl_case.vh (t/t0 <= 1e4). The E6
testbench (tb/E6/tb_checker_top.v) and the PWL error budget (eps_f <= 1.78 %)
both use NSL = E6Config.n_seg_log = 5 (32 intervals of ln t).

This run synthesizes checker_top with NSL = 5 through the unchanged E6 flow
(same RTL, same yosys script, sky130_fd_sc_hd typical corner) and, as a
control, repeats the E6 call without NSL, which must reproduce the E6 record
(736 cells, 6944.16 um2). The realized evaluator width is read back from each
netlist. If OpenSTA ('sta') is available, the worst setup slack against the
10 ns clock of synth/E6/sta.tcl is reported for both netlists; otherwise timing is
logged as not run. The E6 code and record are left unchanged.

Run from the project root:

    python experiments/E6.1/E6_1_synth_fix.py            # yosys (and sta) native
    python experiments/E6.1/E6_1_synth_fix.py --eda wsl  # tools inside WSL

Outputs: results/E6.1/<runstamp>/{config.json, area.json},
synth/E6.1/gen_checker_top_8_4_nsl{4,5}.ys, synth/E6.1/out/checker_top_8_4_nsl{4,5}.{v,log},
synth/E6.1/out/sta_checker_top_8_4_nsl{4,5}.{tcl,txt} (when sta runs),
logs/E6.1/E6.1_<runstamp>.log.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

from pcm_drift import io_utils  # noqa: E402
from E6_config import E6Config  # noqa: E402

GE_UM2 = 3.7536                      # sky130_fd_sc_hd__nand2_1 area (1 GE)
E6_CONTROL = {"cells": 736, "area_um2": 6944.16}   # E6 log 20260830_1309, Phase S
CLOCK_NS = 10.0                      # synth/E6/sta.tcl


def wsl_path(p):
    """D:\\a\\b -> /mnt/d/a/b (identity on posix paths)."""
    s = str(Path(p).resolve())
    if len(s) > 1 and s[1] == ":":
        return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")
    return s.replace("\\", "/")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/E6.1")
    ap.add_argument("--eda", choices=("auto", "native", "wsl"), default="auto",
                    help="how to invoke yosys and sta (auto = wsl on Windows)")
    args = ap.parse_args()
    eda = (("wsl" if sys.platform.startswith("win") else "native")
           if args.eda == "auto" else args.eda)

    def tool(argv):
        if eda == "wsl":
            argv = ["wsl", "--cd", wsl_path(ROOT)] + argv
        return subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True)

    e6 = E6Config()
    by, logm, nsl = e6.by_main, {8: 3, 16: 4, 32: 5}[e6.m], e6.n_seg_log
    lib = e6.liberty.replace("\\", "/")
    if not (ROOT / e6.liberty).exists():
        raise FileNotFoundError(f"liberty not found: {ROOT / e6.liberty}")
    paths = io_utils.resolve_paths(args.out, exp="E6.1")
    log = io_utils.get_logger("E6.1", paths.logs / f"E6.1_{paths.runstamp}.log")
    t0 = time.perf_counter()
    ver = tool(["yosys", "-V"]).stdout.strip()
    has_sta = tool(["sh", "-c", "command -v sta"]).returncode == 0
    variants = [("checker_top_8_4_nsl4", {"BY": by, "LOGM": logm}),          # E6 call
                ("checker_top_8_4_nsl5", {"BY": by, "LOGM": logm, "NSL": nsl})]
    io_utils.save_json({"runstamp": paths.runstamp, "yosys": ver, "liberty": lib,
                        "variants": variants, "e6_control": E6_CONTROL,
                        "sta_available": has_sta, "clock_ns": CLOCK_NS, "eda": eda},
                       paths.run_dir / "config.json")
    log.info("E6.1 run %s starting; %s; eda=%s; sta %s", paths.runstamp, ver, eda,
             "available" if has_sta else "not found")
    (ROOT / "synth" / "E6.1" / "out").mkdir(exist_ok=True)

    area = {}
    for tag, params in variants:
        chp = " ".join(f"-set {k} {v}" for k, v in params.items())
        ys = ROOT / "synth" / "E6.1" / f"gen_{tag}.ys"
        ys.write_text("\n".join([          # E6 Phase S script, chparam aside
            "read_verilog rtl/E6/drift_checker.v rtl/E6/pwl_band.v rtl/E6/checker_top.v",
            f"chparam {chp} checker_top",
            "hierarchy -top checker_top",
            "synth -top checker_top",
            f"dfflibmap -liberty {lib}",
            f"abc -liberty {lib}",
            "opt_clean",
            f"stat -liberty {lib}",
            f"write_verilog -noattr synth/E6.1/out/{tag}.v",
        ]) + "\n", encoding="utf-8", newline="\n")
        rr = tool(["yosys", "-q", "-s", f"synth/E6.1/gen_{tag}.ys", "-l", f"synth/E6.1/out/{tag}.log"])
        if rr.returncode != 0:
            raise RuntimeError(f"yosys {tag}: {(rr.stderr or rr.stdout)[-600:]}")
        txt = (ROOT / "synth" / "E6.1" / "out" / f"{tag}.log").read_text(encoding="utf-8")
        cells = int(re.findall(r"Number of cells:\s+(\d+)", txt)[-1])
        a_um2 = float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", txt)[-1])
        net = (ROOT / "synth" / "E6.1" / "out" / f"{tag}.v").read_text(encoding="utf-8")
        mseg = re.search(r"input\s+\[(\d+):0\]\s+seg\s*;", net)
        nsl_net = int(mseg.group(1)) + 1 if mseg else None
        area[tag] = {"cells": cells, "area_um2": a_um2, "GE": a_um2 / GE_UM2,
                     "GE_per_col": a_um2 / GE_UM2 / (1 << logm),
                     "nsl_in_netlist": nsl_net, "pwl_entries": (1 << nsl_net) if nsl_net else None}
        log.info("Phase S %s: cells %d, area %.4f um2, %.1f GE, %.1f GE per column; "
                 "netlist seg width %s bits (%s PWL entries)", tag, cells, a_um2,
                 a_um2 / GE_UM2, a_um2 / GE_UM2 / (1 << logm), nsl_net,
                 area[tag]["pwl_entries"])

    ctrl = area["checker_top_8_4_nsl4"]
    same = (ctrl["cells"] == E6_CONTROL["cells"]
            and abs(ctrl["area_um2"] - E6_CONTROL["area_um2"]) < 0.01)
    log.info("control (E6 call, no NSL) vs E6 record %d cells / %.2f um2: %s",
             E6_CONTROL["cells"], E6_CONTROL["area_um2"], "MATCH" if same else "MISMATCH")
    fixed = area["checker_top_8_4_nsl5"]
    log.info("NSL check: control netlist %s bits, corrected netlist %s bits (expected %d): %s",
             ctrl["nsl_in_netlist"], fixed["nsl_in_netlist"], nsl,
             "PASS" if fixed["nsl_in_netlist"] == nsl else "FAIL")
    log.info("corrected self-contained checker: %.1f GE (%+.1f %% vs the E6 netlist)",
             fixed["GE"], 100.0 * (fixed["area_um2"] / ctrl["area_um2"] - 1.0))

    for tag in area:
        if not has_sta:
            log.info("Timing %s: not run (OpenSTA 'sta' not found)", tag)
            continue
        tcl = ROOT / "synth" / "E6.1" / "out" / f"sta_{tag}.tcl"
        tcl.write_text("\n".join([            # synth/E6/sta.tcl, netlist swapped
            f"read_liberty {lib}",
            f"read_verilog synth/E6.1/out/{tag}.v",
            "link_design checker_top",
            f"create_clock -name clk -period {CLOCK_NS:g} [get_ports clk]",
            "set_input_delay 0 -clock clk [all_inputs]",
            "set_output_delay 0 -clock clk [all_outputs]",
            "report_checks -path_delay max -digits 3",
            "report_worst_slack -max -digits 3",
            "exit",
        ]) + "\n", encoding="utf-8", newline="\n")
        rs = tool(["sta", f"synth/E6.1/out/sta_{tag}.tcl"])
        out = rs.stdout + rs.stderr
        (ROOT / "synth" / "E6.1" / "out" / f"sta_{tag}.txt").write_text(out, encoding="utf-8")
        m = re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", out)
        if not m:
            log.info("Timing %s: sta ran but no worst slack found (exit %d); see "
                     "synth/E6.1/out/sta_%s.txt", tag, rs.returncode, tag)
            continue
        slack = float(m[-1])
        fmax = 1000.0 / (CLOCK_NS - slack)
        area[tag].update({"worst_slack_ns": slack, "fmax_mhz": fmax})
        log.info("Timing %s: worst setup slack %.3f ns at %.0f ns -> Fmax %.1f MHz "
                 "(typical corner, ideal clock, no parasitics, zero I/O delay)",
                 tag, slack, CLOCK_NS, fmax)

    io_utils.save_json(area, paths.run_dir / "area.json")
    log.info("E6.1 run %s complete in %.1f s; every number above traces to %s",
             paths.runstamp, time.perf_counter() - t0, paths.run_dir)
    return 0 if same and fixed["nsl_in_netlist"] == nsl else 1


if __name__ == "__main__":
    sys.exit(main())
