module mlp_b6_ranker (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start_eval,
    input  wire [9:0]  bit_idx,
    input  wire signed [95:0] feat_flat,
    output reg         done_eval,
    output reg  [9:0]  top0_idx,
    output reg  signed [15:0] top0_score
);
    wire signed [7:0] f [0:11];
    genvar i;
    generate
        for (i = 0; i < 12; i = i + 1) begin : unpack_feat
            assign f[i] = feat_flat[i*8 +: 8];
        end
    endgenerate

    `include "mlp_b6_weights.vh"

    reg [4:0] state;
    reg [9:0] cur_idx;
    reg signed [23:0] out_acc;

    wire [3:0] h_idx = state[3:0] - 4'd1;
    wire signed [19:0] mac_h =
        f[0]*get_w1(h_idx, 4'd0)  + f[1]*get_w1(h_idx, 4'd1)  +
        f[2]*get_w1(h_idx, 4'd2)  + f[3]*get_w1(h_idx, 4'd3)  +
        f[4]*get_w1(h_idx, 4'd4)  + f[5]*get_w1(h_idx, 4'd5)  +
        f[6]*get_w1(h_idx, 4'd6)  + f[7]*get_w1(h_idx, 4'd7)  +
        f[8]*get_w1(h_idx, 4'd8)  + f[9]*get_w1(h_idx, 4'd9)  +
        f[10]*get_w1(h_idx, 4'd10) + f[11]*get_w1(h_idx, 4'd11);

    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [19:0] mac_unused = mac_h;
    /* verilator lint_on UNUSEDSIGNAL */

    wire signed [7:0] act_h = mac_h[19] ? 8'sd0 : mac_h[14:7];
    wire signed [15:0] prod_out = act_h * get_w2(h_idx);
    wire signed [15:0] final_logit = out_acc[21:6];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= 5'd0;
            done_eval  <= 1'b0;
            cur_idx    <= 10'd0;
            out_acc    <= 24'sd0;
            top0_idx   <= 10'd0;
            top0_score <= -16'sd32768;
        end else begin
            done_eval <= 1'b0;
            if (state == 5'd0) begin
                if (start_eval) begin
                    cur_idx <= bit_idx;
                    out_acc <= 24'sd0;
                    state   <= 5'd1;
                end
            end else if (state <= 5'd16) begin
                out_acc <= out_acc + {{8{prod_out[15]}}, prod_out};
                state   <= state + 5'd1;
            end else begin
                if (final_logit > top0_score) begin
                    top0_score <= final_logit;
                    top0_idx   <= cur_idx;
                end
                done_eval <= 1'b1;
                state     <= 5'd0;
            end
        end
    end
endmodule
