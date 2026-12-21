read_liberty synth/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog results/E6.3/20261221_1430/synth/checker_top_rf2_8_4_fb3_nsl3.v
link_design checker_top_rf2
create_clock -name clk -period 10 [get_ports clk]
set_input_delay 0 -clock clk [all_inputs]
set_output_delay 0 -clock clk [all_outputs]
report_checks -path_delay max -digits 3
report_worst_slack -max -digits 3
exit
