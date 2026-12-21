// Self-contained checker with the writable band table: pwl_band_rf + drift_checker.
module checker_top_rf #(
    parameter BY   = 8,
    parameter LOGM = 4,
    parameter NSL  = 5,
    parameter UB   = 8,
    parameter FB   = 3
)(
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    en,
    input  wire                    we,
    input  wire [NSL-1:0]          waddr,
    input  wire [BY+LOGM+1+FB:0]   wbase,
    input  wire signed [BY+LOGM+1+FB:0] wdlt,
    input  wire signed [BY-1:0]    y_ck,
    input  wire [(1<<LOGM)*BY-1:0] y_flat,
    input  wire [NSL-1:0]          seg,
    input  wire [UB-1:0]           u,
    output wire                    alarm,
    output wire [BY+LOGM+1:0]      r_abs
);
    wire [BY+LOGM+1+FB:0] f_band;
    pwl_band_rf #(.WR(BY+LOGM+2+FB), .NSL(NSL), .UB(UB)) u_pwl (
        .clk(clk), .we(we), .waddr(waddr), .wbase(wbase), .wdlt(wdlt),
        .seg(seg), .u(u), .f_band(f_band));
    drift_checker #(.BY(BY), .LOGM(LOGM), .CSC(1), .FB(FB)) u_chk (
        .clk(clk), .rst_n(rst_n), .en(en), .y_ck(y_ck), .y_flat(y_flat),
        .f_band(f_band), .alarm(alarm), .r_abs(r_abs));
endmodule
