// W8A32 grouped-int8 GEMM for prefill/teacher rows (>1).
// 32 rows x 64 columns per workgroup (16x8 threads, 4 rows x 4 columns each).
// Weights are the same packed int8 codes + per-(tile, group, column) scales as
// w8a8_gemm; activations stay FP32 (row-major [rows][k], bound as vec4 quads).
// Per K64 group the kernel stages 32 activation rows as vec4 k-quads and the
// 64-column weight tile, dequantizes each int8 weight in-register and
// accumulates FP32 FMA in k order, then adds the group result in ascending
// group order with bias last. No activation quantization.
struct GemmParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> sw4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
// block_a[row * 16 + j]: 4 k values of quad j for one row.
var<workgroup> block_a: array<vec4<f32>, 512>;
var<workgroup> block_w: array<vec4<u32>, 256>;
var<workgroup> block_s: array<vec4<f32>, 16>;

fn q_at(word: u32, t: u32) -> f32 {
    let sh = 24u - 8u * t;
    return f32(i32(word << sh) >> 24);
}

fn write4(row: u32, col: u32, v: vec4<f32>) {
    if (row >= p.m) { return; }
    if (col < p.n) { out[row * p.n + col] = v.x + bias[col]; }
    if (col + 1u < p.n) { out[row * p.n + col + 1u] = v.y + bias[col + 1u]; }
    if (col + 2u < p.n) { out[row * p.n + col + 2u] = v.z + bias[col + 2u]; }
    if (col + 3u < p.n) { out[row * p.n + col + 3u] = v.w + bias[col + 3u]; }
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row0 = wg.y * 32u;
    let col0 = wg.x * 64u;
    let tile0 = wg.x * 4u;
    let ng = (p.k + 63u) / 64u;
    let k4 = p.k / 4u;
    let n_tiles = (p.n + 15u) / 16u;
    var rows = p.m - row0;
    if (rows > 32u) { rows = 32u; }
    let cq = id.x;
    let rbase = id.y * 4u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        let tid = id.y * 16u + id.x;
        var idx = tid;
        loop {
            if (idx >= 512u) { break; }
            let r = idx / 16u;
            let j = idx % 16u;
            let kk4 = g * 16u + j;
            var v = vec4<f32>(0.0);
            if (r < rows && kk4 < k4) { v = x[(row0 + r) * k4 + kk4]; }
            block_a[idx] = v;
            idx = idx + 128u;
        }
        idx = tid;
        loop {
            if (idx >= 256u) { break; }
            let j = idx / 16u;
            let cqi = idx % 16u;
            let tile = tile0 + cqi / 4u;
            var v = vec4<u32>(0u);
            if (tile < n_tiles) { v = w4[(tile * ng + g) * 64u + j * 4u + (cqi % 4u)]; }
            block_w[idx] = v;
            idx = idx + 128u;
        }
        if (id.y == 0u) {
            let tile = tile0 + (id.x / 4u);
            var v = vec4<f32>(1.0);
            if (tile < n_tiles) { v = sw4[(tile * ng + g) * 4u + (id.x % 4u)]; }
            block_s[id.x] = v;
        }
        workgroupBarrier();
        var d0 = vec4<f32>(0.0);
        var d1 = vec4<f32>(0.0);
        var d2 = vec4<f32>(0.0);
        var d3 = vec4<f32>(0.0);
        for (var j = 0u; j < 16u; j++) {
            let wv = block_w[j * 16u + cq];
            let x0 = block_a[rbase * 16u + j];
            let x1 = block_a[(rbase + 1u) * 16u + j];
            let x2 = block_a[(rbase + 2u) * 16u + j];
            let x3 = block_a[(rbase + 3u) * 16u + j];
            let q0 = vec4<f32>(q_at(wv.x, 0u), q_at(wv.y, 0u), q_at(wv.z, 0u), q_at(wv.w, 0u));
            d0 = d0 + q0 * x0.x;
            d1 = d1 + q0 * x1.x;
            d2 = d2 + q0 * x2.x;
            d3 = d3 + q0 * x3.x;
            let q1 = vec4<f32>(q_at(wv.x, 1u), q_at(wv.y, 1u), q_at(wv.z, 1u), q_at(wv.w, 1u));
            d0 = d0 + q1 * x0.y;
            d1 = d1 + q1 * x1.y;
            d2 = d2 + q1 * x2.y;
            d3 = d3 + q1 * x3.y;
            let q2 = vec4<f32>(q_at(wv.x, 2u), q_at(wv.y, 2u), q_at(wv.z, 2u), q_at(wv.w, 2u));
            d0 = d0 + q2 * x0.z;
            d1 = d1 + q2 * x1.z;
            d2 = d2 + q2 * x2.z;
            d3 = d3 + q2 * x3.z;
            let q3 = vec4<f32>(q_at(wv.x, 3u), q_at(wv.y, 3u), q_at(wv.z, 3u), q_at(wv.w, 3u));
            d0 = d0 + q3 * x0.w;
            d1 = d1 + q3 * x1.w;
            d2 = d2 + q3 * x2.w;
            d3 = d3 + q3 * x3.w;
        }
        let swv = block_s[cq];
        acc0 = fma(d0, swv, acc0);
        acc1 = fma(d1, swv, acc1);
        acc2 = fma(d2, swv, acc2);
        acc3 = fma(d3, swv, acc3);
        workgroupBarrier();
    }
    let ccol = col0 + cq * 4u;
    write4(row0 + rbase, ccol, acc0);
    write4(row0 + rbase + 1u, ccol, acc1);
    write4(row0 + rbase + 2u, ccol, acc2);
    write4(row0 + rbase + 3u, ccol, acc3);
}
