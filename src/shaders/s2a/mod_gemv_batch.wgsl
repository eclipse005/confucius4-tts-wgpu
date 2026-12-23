// Batched variant of the shared gemv kernel: one workgroup per
// (row, 64-column tile), preserving gemv's exact K-split accumulation order
// for every row so single-step and batched modulation are bit-identical.
struct LinParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y;
    if (row >= p.m) { return; }
    let tid = lid.x;
    let col_loc = tid % 64u;
    let kl = tid / 64u;
    let col = wg.x * 64u + col_loc;
    var acc = 0.0;
    if (col < p.n) {
        let xb = row * p.k;
        var kk = kl;
        loop {
            if (kk >= p.k) { break; }
            acc = acc + x[xb + kk] * w[kk * p.n + col];
            kk = kk + 4u;
        }
    }
    red[tid] = acc;
    workgroupBarrier();
    if (kl == 0u && col < p.n) {
        let s = red[col_loc] + red[64u + col_loc]
            + red[128u + col_loc] + red[192u + col_loc];
        y[row * p.n + col] = s + b[col];
    }
}
