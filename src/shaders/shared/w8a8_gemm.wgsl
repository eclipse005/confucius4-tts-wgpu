// W8A8 grouped-int8 GEMM for prefill/teacher rows (>1).
// 32 rows x 64 columns per workgroup (16x8 threads, 4 rows x 4 columns each).
// Per K64 group it stages 32 activation rows as 4 vec4<u32> quad vectors plus
// their scales, the 64-column weight tile (16 quads x 16 column-quads viewed
// as vec4<u32> from the same packed weight buffer) and the column scales,
// keeps dot4I8Packed sums per output, and applies the ordered FP32 group
// epilogue with the bias added last. Bounds guard partial M/N tiles.
override add_residual: bool = false;
struct GemmParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> aq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> asc: array<f32>;
@group(0) @binding(3) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sw4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
var<workgroup> block_a: array<vec4<u32>, 128>;
// Stride 17 (one padding quad per k-quad row) keeps both the coalesced
// store below and the broadcast reads conflict-free with constant offsets.
var<workgroup> block_w: array<vec4<u32>, 272>;
var<workgroup> block_s: array<vec4<f32>, 16>;
var<workgroup> block_as: array<f32, 32>;

fn write4(row: u32, col: u32, v: vec4<f32>) {
    if (row >= p.m) { return; }
    if (col < p.n) {
        let idx = row * p.n + col;
        let r = v.x + bias[col];
        if (add_residual) { out[idx] = out[idx] + r; } else { out[idx] = r; }
    }
    if (col + 1u < p.n) {
        let idx = row * p.n + col + 1u;
        let r = v.y + bias[col + 1u];
        if (add_residual) { out[idx] = out[idx] + r; } else { out[idx] = r; }
    }
    if (col + 2u < p.n) {
        let idx = row * p.n + col + 2u;
        let r = v.z + bias[col + 2u];
        if (add_residual) { out[idx] = out[idx] + r; } else { out[idx] = r; }
    }
    if (col + 3u < p.n) {
        let idx = row * p.n + col + 3u;
        let r = v.w + bias[col + 3u];
        if (add_residual) { out[idx] = out[idx] + r; } else { out[idx] = r; }
    }
}

// One packed int8 quad against all four output columns of a column-quad.
fn dpa(a: u32, w: vec4<u32>, d: vec4<i32>) -> vec4<i32> {
    return d + vec4<i32>(
        dot4I8Packed(a, w.x),
        dot4I8Packed(a, w.y),
        dot4I8Packed(a, w.z),
        dot4I8Packed(a, w.w),
    );
}

@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let row0 = wg.y * 32u;
    let col0 = wg.x * 64u;
    let tile0 = wg.x * 4u;
    let ng = (p.k + 63u) / 64u;
    let n_tiles = (p.n + 15u) / 16u;
    var rows = p.m - row0;
    if (rows > 32u) { rows = 32u; }
    let tid = id.y * 16u + id.x;
    let cq = id.x;
    let rbase = id.y * 4u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        // One aligned vec4 quad per thread covers 32 rows x 4 quad vectors.
        let lrow = tid >> 2u;
        let jq = tid & 3u;
        var av = vec4<u32>(0u);
        if (lrow < rows) { av = aq[((row0 + lrow) * ng + g) * 4u + jq]; }
        block_a[tid] = av;
        if (tid < 32u) {
            var s = 0.0;
            if (tid < rows) { s = asc[(row0 + tid) * ng + g]; }
            block_as[tid] = s;
        }
        // 256 weight quads: two per thread, 64 consecutive threads read one
        // tile's 64 quads (1 KiB contiguous) before moving to the next tile.
        for (var p2 = 0u; p2 < 2u; p2++) {
            let idx = tid + p2 * 128u;
            let tl = idx >> 6u;
            let rem = idx & 63u;
            let j = rem >> 2u;
            let wtx = tl * 4u + (rem & 3u);
            let tile = tile0 + tl;
            var v = vec4<u32>(0u);
            if (tile < n_tiles) { v = w4[(tile * ng + g) * 64u + rem]; }
            block_w[j * 17u + wtx] = v;
        }
        if (id.y == 0u) {
            let tile = tile0 + (id.x >> 2u);
            var v = vec4<f32>(1.0);
            if (tile < n_tiles) { v = sw4[(tile * ng + g) * 4u + (id.x & 3u)]; }
            block_s[id.x] = v;
        }
        workgroupBarrier();
        var d0 = vec4<i32>(0);
        var d1 = vec4<i32>(0);
        var d2 = vec4<i32>(0);
        var d3 = vec4<i32>(0);
        for (var q = 0u; q < 4u; q++) {
            let j0 = q * 4u;
            let wv0 = block_w[(j0 + 0u) * 17u + cq];
            let wv1 = block_w[(j0 + 1u) * 17u + cq];
            let wv2 = block_w[(j0 + 2u) * 17u + cq];
            let wv3 = block_w[(j0 + 3u) * 17u + cq];
            let a0 = block_a[(rbase + 0u) * 4u + q];
            let a1 = block_a[(rbase + 1u) * 4u + q];
            let a2 = block_a[(rbase + 2u) * 4u + q];
            let a3 = block_a[(rbase + 3u) * 4u + q];
            d0 = dpa(a0.x, wv0, d0);
            d1 = dpa(a1.x, wv0, d1);
            d2 = dpa(a2.x, wv0, d2);
            d3 = dpa(a3.x, wv0, d3);
            d0 = dpa(a0.y, wv1, d0);
            d1 = dpa(a1.y, wv1, d1);
            d2 = dpa(a2.y, wv1, d2);
            d3 = dpa(a3.y, wv1, d3);
            d0 = dpa(a0.z, wv2, d0);
            d1 = dpa(a1.z, wv2, d1);
            d2 = dpa(a2.z, wv2, d2);
            d3 = dpa(a3.z, wv2, d3);
            d0 = dpa(a0.w, wv3, d0);
            d1 = dpa(a1.w, wv3, d1);
            d2 = dpa(a2.w, wv3, d2);
            d3 = dpa(a3.w, wv3, d3);
        }
        let sv = block_s[cq];
        acc0 = fma(vec4<f32>(d0), block_as[rbase + 0u] * sv, acc0);
        acc1 = fma(vec4<f32>(d1), block_as[rbase + 1u] * sv, acc1);
        acc2 = fma(vec4<f32>(d2), block_as[rbase + 2u] * sv, acc2);
        acc3 = fma(vec4<f32>(d3), block_as[rbase + 3u] * sv, acc3);
        workgroupBarrier();
    }
    let ccol = col0 + cq * 4u;
    write4(row0 + rbase, ccol, acc0);
    write4(row0 + rbase + 1u, ccol, acc1);
    write4(row0 + rbase + 2u, ccol, acc2);
    write4(row0 + rbase + 3u, ccol, acc3);
}
