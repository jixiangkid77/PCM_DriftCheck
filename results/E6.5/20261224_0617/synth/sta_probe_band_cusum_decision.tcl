read_liberty synth/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog results/E6.5/20261224_0617/synth/probe_band_cusum_decision.v
link_design probe_checker
create_clock -name clk -period 10 [get_ports clk]
set_input_delay 0 -clock clk [all_inputs]
set_output_delay 0 -clock clk [all_outputs]
report_checks -path_delay max -digits 3
report_worst_slack -max -digits 3
set_power_activity -input -activity 0.2
report_power -digits 4
exit
