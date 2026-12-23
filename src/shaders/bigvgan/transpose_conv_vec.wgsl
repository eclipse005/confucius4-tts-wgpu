// Phase-decomposed ConvTranspose1d on time-major activations [time, channels].
// For output phase p (output rows t_out = p + i*stride) the valid taps satisfy
// tap = r + j*stride with r = (p + pad) mod stride, and the source input row
// is i + c0 - j with c0 = floor((p + pad) / stride). One workgroup computes a
// 64x64 tile of (phase rows x output channels), 8 rows x 4 cols per thread,
// 128 threads. cin and cout must be multiples of four.
struct TransposeParams {
    in_rows: u32,
    out_rows: u32,
    cin: u32,
    cout: u32,
    ks: u32,
    stride: u32,
    pad: u32,
    pad0: u32,
}
@group(0) @binding(0) var<uniform> p: TransposeParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

var<workgroup> a_tile: array<vec4<f32>, 256>;
var<workgroup> w_tile: array<vec4<f32>, 256>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let phase = wg.z;
    if (phase >= p.out_rows) { return; }
    let col0 = wg.x * 64u;
    let row0 = wg.y * 64u;
    let cin4 = p.cin / 4u;
    let cout4 = p.cout / 4u;
    let pad_phase = phase + p.pad;
    let r = pad_phase % p.stride;
    let c0 = pad_phase / p.stride;
    let n_taps = (p.ks - r + p.stride - 1u) / p.stride;
    let phase_rows = (p.out_rows - phase + p.stride - 1u) / p.stride;
    let tx = li % 16u;
    let row_loc = li / 16u;
    let arow0 = li / 4u;
    let ak4 = li % 4u;
    let arow1 = arow0 + 32u;
    let wk0 = li / 16u;
    let wn0 = li % 16u;
    let wk1 = wk0 + 8u;
    let col4 = col0 / 4u + tx;
    let wcol = col0 / 4u + wn0;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);

    var a_reg0 = vec4<f32>(0.0);
    var a_reg1 = vec4<f32>(0.0);
    var w_reg0 = vec4<f32>(0.0);
    var w_reg1 = vec4<f32>(0.0);
    // Prefetch the first (k0=0, j=0) tile.
    {
        let i0 = i32(row0) + i32(arow0) + i32(c0);
        let i1 = i32(row0) + i32(arow1) + i32(c0);
        if (row0 + arow0 < phase_rows && i0 >= 0 && i0 < i32(p.in_rows) && ak4 * 4u < p.cin) {
            a_reg0 = x[u32(i0) * cin4 + ak4];
        }
        if (row0 + arow1 < phase_rows && i1 >= 0 && i1 < i32(p.in_rows) && ak4 * 4u < p.cin) {
            a_reg1 = x[u32(i1) * cin4 + ak4];
        }
        let tap = r;
        if (wk0 < p.cin && wcol < cout4) {
            w_reg0 = w[(tap * p.cin + wk0) * cout4 + wcol];
        }
        if (wk1 < p.cin && wcol < cout4) {
            w_reg1 = w[(tap * p.cin + wk1) * cout4 + wcol];
        }
    }
    var k0 = 0u;
    var j = 0u;
    loop {
        if (k0 >= p.cin) { break; }
        a_tile[li] = a_reg0;
        a_tile[li + 128u] = a_reg1;
        w_tile[li] = w_reg0;
        w_tile[li + 128u] = w_reg1;
        workgroupBarrier();

        var next_k0 = k0;
        var next_j = j + 1u;
        if (next_j >= n_taps) {
            next_j = 0u;
            next_k0 = k0 + 16u;
        }
        if (next_k0 < p.cin) {
            let row_idx0 = row0 + arow0;
            let row_idx1 = row0 + arow1;
            let i0 = i32(row_idx0) + i32(c0) - i32(next_j);
            let i1 = i32(row_idx1) + i32(c0) - i32(next_j);
            if (row_idx0 < phase_rows && i0 >= 0 && i0 < i32(p.in_rows)
                && next_k0 + ak4 * 4u < p.cin) {
                a_reg0 = x[u32(i0) * cin4 + (next_k0 / 4u + ak4)];
            } else {
                a_reg0 = vec4<f32>(0.0);
            }
            if (row_idx1 < phase_rows && i1 >= 0 && i1 < i32(p.in_rows)
                && next_k0 + ak4 * 4u < p.cin) {
                a_reg1 = x[u32(i1) * cin4 + (next_k0 / 4u + ak4)];
            } else {
                a_reg1 = vec4<f32>(0.0);
            }
            let tap = r + next_j * p.stride;
            if (next_k0 + wk0 < p.cin && wcol < cout4) {
                w_reg0 = w[(tap * p.cin + next_k0 + wk0) * cout4 + wcol];
            } else {
                w_reg0 = vec4<f32>(0.0);
            }
            if (next_k0 + wk1 < p.cin && wcol < cout4) {
                w_reg1 = w[(tap * p.cin + next_k0 + wk1) * cout4 + wcol];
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
            let a0 = a_tile[(row_loc + 0u) * 4u + 1u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 1u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 1u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 1u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 1u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 1u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 1u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 1u];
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
            let a0 = a_tile[(row_loc + 0u) * 4u + 2u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 2u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 2u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 2u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 2u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 2u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 2u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 2u];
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
            let a0 = a_tile[(row_loc + 0u) * 4u + 3u];
            let a1 = a_tile[(row_loc + 8u) * 4u + 3u];
            let a2 = a_tile[(row_loc + 16u) * 4u + 3u];
            let a3 = a_tile[(row_loc + 24u) * 4u + 3u];
            let a4 = a_tile[(row_loc + 32u) * 4u + 3u];
            let a5 = a_tile[(row_loc + 40u) * 4u + 3u];
            let a6 = a_tile[(row_loc + 48u) * 4u + 3u];
            let a7 = a_tile[(row_loc + 56u) * 4u + 3u];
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
        j = next_j;
    }

    if (col4 < cout4) {
        let bias_v = b[col4];
        let r0 = row0 + row_loc;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let ri = r0 + i * 8u;
            if (ri < phase_rows) {
                let t_out = phase + ri * p.stride;
                var acc = vec4<f32>(0.0);
                if (i == 0u) { acc = acc0; }
                else if (i == 1u) { acc = acc1; }
                else if (i == 2u) { acc = acc2; }
                else if (i == 3u) { acc = acc3; }
                else if (i == 4u) { acc = acc4; }
                else if (i == 5u) { acc = acc5; }
                else if (i == 6u) { acc = acc6; }
                else { acc = acc7; }
                y[t_out * cout4 + col4] = acc + bias_v;
            }
        }
    }
}
