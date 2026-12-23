// One 64x64 output tile per workgroup, 8 rows x 4 columns per thread.
// Dense and time-major Conv1d share the [tap, k, n] weight layout. Dense
// has one tap. The host specializes CONVOLUTION to remove its tap loop.
// Conv loads the input row span for all taps once per 16-channel block.
// Keep the original K-block -> tap -> channel order and add bias last.
// k and n are multiples of four. Only m may have an arbitrary tail.
// When add_residual is enabled the output accumulates onto its previous value.
override add_residual: bool = false;

struct LinParams { m: u32, n: u32, k: u32, ks: u32, dilation: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

// a_tile[row][k4], w_tile[k][col4]
var<workgroup> a_tile: array<vec4<f32>, 512>;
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
    // Rows are interleaved across the 8 row lanes; each lane owns 8 rows x
    // 4 columns. The two shared-memory halves are loaded by idx and idx + 128.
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

    if CONVOLUTION {
        let taps = p.ks;
        let dilation = p.dilation;
        let pad = ((taps - 1u) * dilation) / 2u;
        let span = 64u + 2u * pad;
        let span4 = span * 4u;
        let wn0 = li % 16u;
        let wcol0 = col0 / 4u + wn0;
        let ar0 = li;
        let ar1 = li + 128u;
        let ar2 = li + 256u;
        let ar3 = li + 384u;
        let arow0 = i32(row0) + i32(ar0 / 4u) - i32(pad);
        let arow1 = i32(row0) + i32(ar1 / 4u) - i32(pad);
        let arow2 = i32(row0) + i32(ar2 / 4u) - i32(pad);
        let arow3 = i32(row0) + i32(ar3 / 4u) - i32(pad);
        let acol0 = ar0 % 4u;
        let acol1 = ar1 % 4u;
        let acol2 = ar2 % 4u;
        let acol3 = ar3 % 4u;
        var a_reg0 = vec4<f32>(0.0);
        var a_reg1 = vec4<f32>(0.0);
        var a_reg2 = vec4<f32>(0.0);
        var a_reg3 = vec4<f32>(0.0);
        var w_reg0 = vec4<f32>(0.0);
        var w_reg1 = vec4<f32>(0.0);
        if (ar0 < span4 && arow0 >= 0 && arow0 < i32(p.m) && acol0 * 4u < p.k) {
            a_reg0 = x[(base_row + u32(arow0)) * k4 + acol0];
        }
        if (ar1 < span4 && arow1 >= 0 && arow1 < i32(p.m) && acol1 * 4u < p.k) {
            a_reg1 = x[(base_row + u32(arow1)) * k4 + acol1];
        }
        if (ar2 < span4 && arow2 >= 0 && arow2 < i32(p.m) && acol2 * 4u < p.k) {
            a_reg2 = x[(base_row + u32(arow2)) * k4 + acol2];
        }
        if (ar3 < span4 && arow3 >= 0 && arow3 < i32(p.m) && acol3 * 4u < p.k) {
            a_reg3 = x[(base_row + u32(arow3)) * k4 + acol3];
        }
        if (wk0 < p.k && wcol0 < n4) {
            w_reg0 = w[wk0 * n4 + wcol0];
        }
        if (wk1 < p.k && wcol0 < n4) {
            w_reg1 = w[wk1 * n4 + wcol0];
        }
        var k0 = 0u;
        var tap = 0u;
        loop {
            if (k0 >= p.k) { break; }
            if (tap == 0u) {
                if (ar0 < span4) { a_tile[ar0] = a_reg0; }
                if (ar1 < span4) { a_tile[ar1] = a_reg1; }
                if (ar2 < span4) { a_tile[ar2] = a_reg2; }
                if (ar3 < span4) { a_tile[ar3] = a_reg3; }
            }
            w_tile[li] = w_reg0;
            w_tile[li + 128u] = w_reg1;
            workgroupBarrier();
            var next_k0 = k0;
            var next_tap = tap + 1u;
            var load_a = false;
            if (next_tap >= taps) {
                next_tap = 0u;
                next_k0 = k0 + 16u;
                load_a = true;
            }
            if (next_k0 < p.k) {
                if (load_a) {
                    let nk4 = next_k0 / 4u;
                    if (ar0 < span4 && arow0 >= 0 && arow0 < i32(p.m) && next_k0 + acol0 * 4u < p.k) {
                        a_reg0 = x[(base_row + u32(arow0)) * k4 + (nk4 + acol0)];
                    } else {
                        a_reg0 = vec4<f32>(0.0);
                    }
                    if (ar1 < span4 && arow1 >= 0 && arow1 < i32(p.m) && next_k0 + acol1 * 4u < p.k) {
                        a_reg1 = x[(base_row + u32(arow1)) * k4 + (nk4 + acol1)];
                    } else {
                        a_reg1 = vec4<f32>(0.0);
                    }
                    if (ar2 < span4 && arow2 >= 0 && arow2 < i32(p.m) && next_k0 + acol2 * 4u < p.k) {
                        a_reg2 = x[(base_row + u32(arow2)) * k4 + (nk4 + acol2)];
                    } else {
                        a_reg2 = vec4<f32>(0.0);
                    }
                    if (ar3 < span4 && arow3 >= 0 && arow3 < i32(p.m) && next_k0 + acol3 * 4u < p.k) {
                        a_reg3 = x[(base_row + u32(arow3)) * k4 + (nk4 + acol3)];
                    } else {
                        a_reg3 = vec4<f32>(0.0);
                    }
                }
                let n_gk_w0 = next_k0 + wk0;
                if (n_gk_w0 < p.k && wcol0 < n4) {
                    w_reg0 = w[(next_tap * p.k + n_gk_w0) * n4 + wcol0];
                } else {
                    w_reg0 = vec4<f32>(0.0);
                }
                let n_gk_w1 = next_k0 + wk1;
                if (n_gk_w1 < p.k && wcol0 < n4) {
                    w_reg1 = w[(next_tap * p.k + n_gk_w1) * n4 + wcol0];
                } else {
                    w_reg1 = vec4<f32>(0.0);
                }
            } else {
                a_reg0 = vec4<f32>(0.0);
                a_reg1 = vec4<f32>(0.0);
                a_reg2 = vec4<f32>(0.0);
                a_reg3 = vec4<f32>(0.0);
                w_reg0 = vec4<f32>(0.0);
                w_reg1 = vec4<f32>(0.0);
            }
            let tap_off = tap * dilation;
            {
            let a0 = a_tile[(row_loc + 0u + tap_off) * 4u + 0u];
            let a1 = a_tile[(row_loc + 8u + tap_off) * 4u + 0u];
            let a2 = a_tile[(row_loc + 16u + tap_off) * 4u + 0u];
            let a3 = a_tile[(row_loc + 24u + tap_off) * 4u + 0u];
            let a4 = a_tile[(row_loc + 32u + tap_off) * 4u + 0u];
            let a5 = a_tile[(row_loc + 40u + tap_off) * 4u + 0u];
            let a6 = a_tile[(row_loc + 48u + tap_off) * 4u + 0u];
            let a7 = a_tile[(row_loc + 56u + tap_off) * 4u + 0u];
            let w0 = w_tile[(0u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;
            let w1 = w_tile[(1u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;
            let w2 = w_tile[(2u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;
            let w3 = w_tile[(3u) * 16u + tx];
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
            let a0 = a_tile[(row_loc + 0u + tap_off) * 4u + 1u];
            let a1 = a_tile[(row_loc + 8u + tap_off) * 4u + 1u];
            let a2 = a_tile[(row_loc + 16u + tap_off) * 4u + 1u];
            let a3 = a_tile[(row_loc + 24u + tap_off) * 4u + 1u];
            let a4 = a_tile[(row_loc + 32u + tap_off) * 4u + 1u];
            let a5 = a_tile[(row_loc + 40u + tap_off) * 4u + 1u];
            let a6 = a_tile[(row_loc + 48u + tap_off) * 4u + 1u];
            let a7 = a_tile[(row_loc + 56u + tap_off) * 4u + 1u];
            let w0 = w_tile[(4u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;
            let w1 = w_tile[(5u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;
            let w2 = w_tile[(6u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;
            let w3 = w_tile[(7u) * 16u + tx];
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
            let a0 = a_tile[(row_loc + 0u + tap_off) * 4u + 2u];
            let a1 = a_tile[(row_loc + 8u + tap_off) * 4u + 2u];
            let a2 = a_tile[(row_loc + 16u + tap_off) * 4u + 2u];
            let a3 = a_tile[(row_loc + 24u + tap_off) * 4u + 2u];
            let a4 = a_tile[(row_loc + 32u + tap_off) * 4u + 2u];
            let a5 = a_tile[(row_loc + 40u + tap_off) * 4u + 2u];
            let a6 = a_tile[(row_loc + 48u + tap_off) * 4u + 2u];
            let a7 = a_tile[(row_loc + 56u + tap_off) * 4u + 2u];
            let w0 = w_tile[(8u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;
            let w1 = w_tile[(9u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;
            let w2 = w_tile[(10u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;
            let w3 = w_tile[(11u) * 16u + tx];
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
            let a0 = a_tile[(row_loc + 0u + tap_off) * 4u + 3u];
            let a1 = a_tile[(row_loc + 8u + tap_off) * 4u + 3u];
            let a2 = a_tile[(row_loc + 16u + tap_off) * 4u + 3u];
            let a3 = a_tile[(row_loc + 24u + tap_off) * 4u + 3u];
            let a4 = a_tile[(row_loc + 32u + tap_off) * 4u + 3u];
            let a5 = a_tile[(row_loc + 40u + tap_off) * 4u + 3u];
            let a6 = a_tile[(row_loc + 48u + tap_off) * 4u + 3u];
            let a7 = a_tile[(row_loc + 56u + tap_off) * 4u + 3u];
            let w0 = w_tile[(12u) * 16u + tx];
            acc0 = acc0 + a0.x * w0;
            acc1 = acc1 + a1.x * w0;
            acc2 = acc2 + a2.x * w0;
            acc3 = acc3 + a3.x * w0;
            acc4 = acc4 + a4.x * w0;
            acc5 = acc5 + a5.x * w0;
            acc6 = acc6 + a6.x * w0;
            acc7 = acc7 + a7.x * w0;
            let w1 = w_tile[(13u) * 16u + tx];
            acc0 = acc0 + a0.y * w1;
            acc1 = acc1 + a1.y * w1;
            acc2 = acc2 + a2.y * w1;
            acc3 = acc3 + a3.y * w1;
            acc4 = acc4 + a4.y * w1;
            acc5 = acc5 + a5.y * w1;
            acc6 = acc6 + a6.y * w1;
            acc7 = acc7 + a7.y * w1;
            let w2 = w_tile[(14u) * 16u + tx];
            acc0 = acc0 + a0.z * w2;
            acc1 = acc1 + a1.z * w2;
            acc2 = acc2 + a2.z * w2;
            acc3 = acc3 + a3.z * w2;
            acc4 = acc4 + a4.z * w2;
            acc5 = acc5 + a5.z * w2;
            acc6 = acc6 + a6.z * w2;
            acc7 = acc7 + a7.z * w2;
            let w3 = w_tile[(15u) * 16u + tx];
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
            tap = next_tap;
        }
    } else {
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
    }

    if (col4 < n4) {
        let bias_v = b[col4];
        let r0 = row0 + row_loc;
        if (r0 < p.m) {
            let idx = (base_row + r0) * n4 + col4;
            var v = acc0 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 8u < p.m) {
            let idx = (base_row + r0 + 8u) * n4 + col4;
            var v = acc1 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 16u < p.m) {
            let idx = (base_row + r0 + 16u) * n4 + col4;
            var v = acc2 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 24u < p.m) {
            let idx = (base_row + r0 + 24u) * n4 + col4;
            var v = acc3 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 32u < p.m) {
            let idx = (base_row + r0 + 32u) * n4 + col4;
            var v = acc4 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 40u < p.m) {
            let idx = (base_row + r0 + 40u) * n4 + col4;
            var v = acc5 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 48u < p.m) {
            let idx = (base_row + r0 + 48u) * n4 + col4;
            var v = acc6 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
        if (r0 + 56u < p.m) {
            let idx = (base_row + r0 + 56u) * n4 + col4;
            var v = acc7 + bias_v;
            if (add_residual) { v = v + y[idx]; }
            y[idx] = v;
        }
    }
}
