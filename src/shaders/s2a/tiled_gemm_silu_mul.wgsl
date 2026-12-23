// Dense tiled GEMM with fused SwiGLU product epilogue:
// y = (gate / (1 + exp(-gate))) * (x * w + bias), where gate is w1's output
// (same [m, n] layout as y) and y receives w3's output multiplied by
// silu(w1). Keeps tiled_gemm's 64x64 tile, 8x4 per thread, K-block order,
// bias-last and epilogue operation order.
struct LinParams { m: u32, n: u32, k: u32, ks: u32, dilation: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gate: array<vec4<f32>>;

var<workgroup> a_tile: array<vec4<f32>, 256>;
var<workgroup> w_tile: array<vec4<f32>, 256>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let col0 = wg.x * 64u;
    let row0 = wg.y * 64u;
    let base_row = wg.z * p.m;
    let n4 = p.n / 4u;
    let k4 = p.k / 4u;
    let tx = li % 16u;
    let row_loc = li / 16u;
    let arow0 = li / 4u;
    let ak4 = li % 4u;
    let arow1 = arow0 + 32u;
    let wk0 = li / 16u;
    let wn0 = li % 16u;
    let wk1 = wk0 + 8u;
    let gr_a0 = row0 + arow0;
    let gr_a1 = row0 + arow1;
    let col4 = col0 / 4u + tx;
    let wcol0 = col0 / 4u + wn0;
    let wcol1 = col0 / 4u + wn0;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);

        let valid0 = gr_a0 < p.m;
        let valid1 = gr_a1 < p.m;
        let xb0 = (base_row + gr_a0) * k4;
        let xb1 = (base_row + gr_a1) * k4;
        let wvalid0 = wcol0 < n4;
        let wvalid1 = wcol1 < n4;
        var a_reg0 = vec4<f32>(0.0);
        var a_reg1 = vec4<f32>(0.0);
        if (valid0 && ak4 * 4u < p.k) {
            a_reg0 = x[xb0 + ak4];
        }
        if (valid1 && ak4 * 4u < p.k) {
            a_reg1 = x[xb1 + ak4];
        }
        var w_reg0 = vec4<f32>(0.0);
        var w_reg1 = vec4<f32>(0.0);
        if (wk0 < p.k && wvalid0) {
            w_reg0 = w[wk0 * n4 + wcol0];
        }
        if (wk1 < p.k && wvalid1) {
            w_reg1 = w[wk1 * n4 + wcol1];
        }
        var k0 = 0u;
        loop {
            if (k0 >= p.k) { break; }
            a_tile[li] = a_reg0;
            a_tile[li + 128u] = a_reg1;
            w_tile[li] = w_reg0;
            w_tile[li + 128u] = w_reg1;
            workgroupBarrier();
            let next_k0 = k0 + 16u;
            if (next_k0 < p.k) {
                if (valid0 && next_k0 + ak4 * 4u < p.k) {
                    a_reg0 = x[xb0 + (next_k0 / 4u + ak4)];
                } else {
                    a_reg0 = vec4<f32>(0.0);
                }
                if (valid1 && next_k0 + ak4 * 4u < p.k) {
                    a_reg1 = x[xb1 + (next_k0 / 4u + ak4)];
                } else {
                    a_reg1 = vec4<f32>(0.0);
                }
                if (next_k0 + wk0 < p.k && wvalid0) {
                    w_reg0 = w[(next_k0 + wk0) * n4 + wcol0];
                } else {
                    w_reg0 = vec4<f32>(0.0);
                }
                if (next_k0 + wk1 < p.k && wvalid1) {
                    w_reg1 = w[(next_k0 + wk1) * n4 + wcol1];
                } else {
                    w_reg1 = vec4<f32>(0.0);
                }
            } else {
                a_reg0 = vec4<f32>(0.0);
                a_reg1 = vec4<f32>(0.0);
                w_reg0 = vec4<f32>(0.0);
                w_reg1 = vec4<f32>(0.0);
            }
            {
            let a0 = a_tile[(row_loc + 0u) * 4u + 0u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 0u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 0u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 0u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 0u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 0u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 0u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 0u];
            let kb = 0u * 4u;

            let w0 = w_tile[(kb + 0u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;

            let w1 = w_tile[(kb + 1u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;

            let w2 = w_tile[(kb + 2u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;

            let w3 = w_tile[(kb + 3u) * 16u + tx];
            acc0 = acc0 + a0.w * w3;
            acc1 = acc1 + a1.w * w3;
            acc2 = acc2 + a2.w * w3;
            acc3 = acc3 + a3.w * w3;
            acc4 = acc4 + a4.w * w3;
            acc5 = acc5 + a5.w * w3;
            acc6 = acc6 + a6.w * w3;
            acc7 = acc7 + a7.w * w3;
            }
            {
            let a0 = a_tile[(row_loc + 0u) * 4u + 1u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 1u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 1u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 1u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 1u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 1u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 1u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 1u];
            let kb = 1u * 4u;

            let w0 = w_tile[(kb + 0u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;

            let w1 = w_tile[(kb + 1u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;

            let w2 = w_tile[(kb + 2u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;

            let w3 = w_tile[(kb + 3u) * 16u + tx];
            acc0 = acc0 + a0.w * w3;
            acc1 = acc1 + a1.w * w3;
            acc2 = acc2 + a2.w * w3;
            acc3 = acc3 + a3.w * w3;
            acc4 = acc4 + a4.w * w3;
            acc5 = acc5 + a5.w * w3;
            acc6 = acc6 + a6.w * w3;
            acc7 = acc7 + a7.w * w3;
            }
            {
            let a0 = a_tile[(row_loc + 0u) * 4u + 2u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 2u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 2u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 2u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 2u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 2u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 2u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 2u];
            let kb = 2u * 4u;

            let w0 = w_tile[(kb + 0u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;

            let w1 = w_tile[(kb + 1u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;

            let w2 = w_tile[(kb + 2u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;

            let w3 = w_tile[(kb + 3u) * 16u + tx];
            acc0 = acc0 + a0.w * w3;
            acc1 = acc1 + a1.w * w3;
            acc2 = acc2 + a2.w * w3;
            acc3 = acc3 + a3.w * w3;
            acc4 = acc4 + a4.w * w3;
            acc5 = acc5 + a5.w * w3;
            acc6 = acc6 + a6.w * w3;
            acc7 = acc7 + a7.w * w3;
            }
            {
            let a0 = a_tile[(row_loc + 0u) * 4u + 3u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 3u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 3u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 3u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 3u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 3u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 3u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 3u];
            let kb = 3u * 4u;

            let w0 = w_tile[(kb + 0u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;

            let w1 = w_tile[(kb + 1u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;

            let w2 = w_tile[(kb + 2u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;

            let w3 = w_tile[(kb + 3u) * 16u + tx];
            acc0 = acc0 + a0.w * w3;
            acc1 = acc1 + a1.w * w3;
            acc2 = acc2 + a2.w * w3;
            acc3 = acc3 + a3.w * w3;
            acc4 = acc4 + a4.w * w3;
            acc5 = acc5 + a5.w * w3;
            acc6 = acc6 + a6.w * w3;
            acc7 = acc7 + a7.w * w3;
            }
            workgroupBarrier();
            k0 = next_k0;
        }
    if (col4 < n4) {
        let bias_v = b[col4];
        let r0 = row0 + row_loc;
        if (r0 < p.m) {
            let g = gate[(base_row + r0) * n4 + col4];
            let v = acc0 + bias_v;
            y[(base_row + r0) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 8u < p.m) {
            let g = gate[(base_row + r0 + 8u) * n4 + col4];
            let v = acc1 + bias_v;
            y[(base_row + r0 + 8u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 16u < p.m) {
            let g = gate[(base_row + r0 + 16u) * n4 + col4];
            let v = acc2 + bias_v;
            y[(base_row + r0 + 16u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 24u < p.m) {
            let g = gate[(base_row + r0 + 24u) * n4 + col4];
            let v = acc3 + bias_v;
            y[(base_row + r0 + 24u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 32u < p.m) {
            let g = gate[(base_row + r0 + 32u) * n4 + col4];
            let v = acc4 + bias_v;
            y[(base_row + r0 + 32u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 40u < p.m) {
            let g = gate[(base_row + r0 + 40u) * n4 + col4];
            let v = acc5 + bias_v;
            y[(base_row + r0 + 40u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 48u < p.m) {
            let g = gate[(base_row + r0 + 48u) * n4 + col4];
            let v = acc6 + bias_v;
            y[(base_row + r0 + 48u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
        if (r0 + 56u < p.m) {
            let g = gate[(base_row + r0 + 56u) * n4 + col4];
            let v = acc7 + bias_v;
            y[(base_row + r0 + 56u) * n4 + col4] = (g / (1.0 + exp(-g))) * v;
        }
    }
}
