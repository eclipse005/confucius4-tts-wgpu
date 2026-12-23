
// ConvTranspose1d on time-major activations [time, channels], PyTorch weights
// uploaded as [ks, cin, cout]:
// y[t_out, co] = bias[co] +
//   sum_{tap, ci: (t_out + pad - tap) % stride == 0} x[(t_out + pad - tap)/stride, ci] * w[tap, ci, co]
// Workgroup tile: 16 output rows x 64 output channels x 16 input channels.
struct TransposeParams {
    in_rows: u32,
    out_rows: u32,
    cin: u32,
    cout: u32,
    ks: u32,
    stride: u32,
    pad: u32,
    ntiles_x: u32,
    grid_x: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<uniform> p: TransposeParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> a_tile: array<f32, 256>;
var<workgroup> w_tile: array<f32, 1024>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let col_loc = li % 64u;
    let row_grp = li / 64u;
    let row_off = row_grp * 4u;
    let linear = wg.x + wg.y * p.grid_x;
    let col0 = (linear % p.ntiles_x) * 64u;
    let row0 = (linear / p.ntiles_x) * 16u;

    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;

    for (var k0 = 0u; k0 < p.cin; k0 = k0 + 16u) {
        for (var tap = 0u; tap < p.ks; tap = tap + 1u) {
            let ar = li / 16u;
            let ak = li % 16u;
            let lr = row0 + ar;
            let gk = k0 + ak;
            var av = 0.0;
            if (lr < p.out_rows && gk < p.cin) {
                let num = i32(lr) + i32(p.pad) - i32(tap);
                if (num >= 0) {
                    let strd = i32(p.stride);
                    if (num % strd == 0) {
                        let ti = u32(num / strd);
                        if (ti < p.in_rows) {
                            av = x[ti * p.cin + gk];
                        }
                    }
                }
            }
            a_tile[li] = av;
            for (var t = 0u; t < 4u; t = t + 1u) {
                let idx = li + t * 256u;
                let wk = idx / 64u;
                let wn = idx % 64u;
                let gcol = col0 + wn;
                let gk2 = k0 + wk;
                if (gk2 < p.cin && gcol < p.cout) {
                    w_tile[idx] = w[(tap * p.cin + gk2) * p.cout + gcol];
                } else {
                    w_tile[idx] = 0.0;
                }
            }
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                let wv = w_tile[kk * 64u + col_loc];
                a0 = a0 + a_tile[(row_off + 0u) * 16u + kk] * wv;
                a1 = a1 + a_tile[(row_off + 1u) * 16u + kk] * wv;
                a2 = a2 + a_tile[(row_off + 2u) * 16u + kk] * wv;
                a3 = a3 + a_tile[(row_off + 3u) * 16u + kk] * wv;
            }
            workgroupBarrier();
        }
    }

    let col = col0 + col_loc;
    let out_loc = row0 + row_off;
    if (col < p.cout) {
        let bias_v = b[col];
        if (out_loc + 0u < p.out_rows) { y[(out_loc + 0u) * p.cout + col] = a0 + bias_v; }
        if (out_loc + 1u < p.out_rows) { y[(out_loc + 1u) * p.cout + col] = a1 + bias_v; }
        if (out_loc + 2u < p.out_rows) { y[(out_loc + 2u) * p.cout + col] = a2 + bias_v; }
        if (out_loc + 3u < p.out_rows) { y[(out_loc + 3u) * p.cout + col] = a3 + bias_v; }
    }
}
