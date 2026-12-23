// Pointwise (1x1) linear for CAMPPlus: y[m, col] = bias[m] + sum_k x[m, k] * w[k, n],
// where x holds the [cout, cin] weights and w the channel-major [cin, t]
// activations, so m = cout, n = t and k = cin. Accumulation is bias-first in
// ascending k order, matching the conv1d 1x1 path bit for bit. p.relu applies
// the optional ReLU after accumulation.
struct LinParams { m: u32, n: u32, k: u32, relu: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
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
    let col0 = wg.x * 64u;
    let row0 = wg.y * 16u;
    let col = col0 + col_loc;
    let base_row = row0 + row_off;
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (base_row + 0u < p.m) { a0 = b[base_row + 0u]; }
    if (base_row + 1u < p.m) { a1 = b[base_row + 1u]; }
    if (base_row + 2u < p.m) { a2 = b[base_row + 2u]; }
    if (base_row + 3u < p.m) { a3 = b[base_row + 3u]; }

    for (var k0 = 0u; k0 < p.k; k0 = k0 + 16u) {
        let ar = li / 16u;
        let ak = li % 16u;
        let gr = row0 + ar;
        let gk = k0 + ak;
        if (gr < p.m && gk < p.k) {
            a_tile[li] = x[gr * p.k + gk];
        } else {
            a_tile[li] = 0.0;
        }
        for (var t = 0u; t < 4u; t = t + 1u) {
            let idx = li + t * 256u;
            let wk = idx / 64u;
            let wn = idx % 64u;
            let gcol = col0 + wn;
            let gk2 = k0 + wk;
            if (gk2 < p.k && gcol < p.n) {
                w_tile[wk * 64u + wn] = w[gk2 * p.n + gcol];
            } else {
                w_tile[wk * 64u + wn] = 0.0;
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

    if (col < p.n) {
        if (p.relu != 0u) {
            if (a0 < 0.0) { a0 = 0.0; }
            if (a1 < 0.0) { a1 = 0.0; }
            if (a2 < 0.0) { a2 = 0.0; }
            if (a3 < 0.0) { a3 = 0.0; }
        }
        if (base_row + 0u < p.m) { y[(base_row + 0u) * p.n + col] = a0; }
        if (base_row + 1u < p.m) { y[(base_row + 1u) * p.n + col] = a1; }
        if (base_row + 2u < p.m) { y[(base_row + 2u) * p.n + col] = a2; }
        if (base_row + 3u < p.m) { y[(base_row + 3u) * p.n + col] = a3; }
    }
}
