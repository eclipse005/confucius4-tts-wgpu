// W8A8 grouped-int8 GEMM, 64 rows x 64 columns per workgroup.
// 128 threads, 8 rows x 4 columns each (same tile shape as the FP32
// tiled_gemm). Halves weight-tile reads relative to the 32-row kernel for
// large M; used when the row count exceeds one 32-row tile.
// Per K64 group it stages 64 activation rows as 4 vec4<u32> quad vectors plus
// their scales, the 64-column weight tile (16 quads x 16 column-quads viewed
// as vec4<u32>) and the column scales, keeps dot4I8Packed sums per output, and
// applies the ordered FP32 group epilogue with the bias added last.
override add_residual: bool = false;
struct GemmParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> aq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> asc: array<f32>;
@group(0) @binding(3) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sw4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
var<workgroup> block_a: array<vec4<u32>, 256>;
var<workgroup> block_w: array<vec4<u32>, 256>;
var<workgroup> block_s: array<vec4<f32>, 16>;
var<workgroup> block_as: array<f32, 64>;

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

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let tile0 = wg.x * 4u;
    let ng = (p.k + 63u) / 64u;
    let n_tiles = (p.n + 15u) / 16u;
    var rows = p.m - row0;
    if (rows > 64u) { rows = 64u; }
    let tx = li % 16u;
    let rlane = li / 16u;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);
    for (var g = 0u; g < ng; g++) {
        // 256 activation quads (64 rows x 4): two aligned vec4 loads per thread.
        for (var half = 0u; half < 2u; half++) {
            let idx = li + half * 128u;
            let r = idx >> 2u;
            let jq = idx & 3u;
            var av = vec4<u32>(0u);
            if (r < rows) { av = aq[((row0 + r) * ng + g) * 4u + jq]; }
            block_a[idx] = av;
        }
        if (li < 64u) {
            var s = 0.0;
            if (li < rows) { s = asc[(row0 + li) * ng + g]; }
            block_as[li] = s;
        }
        // 256 weight quads: two per thread.
        for (var half = 0u; half < 2u; half++) {
            let idx = li + half * 128u;
            let j = idx >> 4u;
            let cqi = idx & 15u;
            let tile = tile0 + (cqi >> 2u);
            var v = vec4<u32>(0u);
            if (tile < n_tiles) { v = w4[(tile * ng + g) * 64u + j * 4u + (cqi & 3u)]; }
            block_w[idx] = v;
        }
        if (li < 16u) {
            let tile = tile0 + (li >> 2u);
            var v = vec4<f32>(1.0);
            if (tile < n_tiles) { v = sw4[(tile * ng + g) * 4u + (li & 3u)]; }
            block_s[li] = v;
        }
        workgroupBarrier();
        var d0 = vec4<i32>(0);
        var d1 = vec4<i32>(0);
        var d2 = vec4<i32>(0);
        var d3 = vec4<i32>(0);
        var d4 = vec4<i32>(0);
        var d5 = vec4<i32>(0);
        var d6 = vec4<i32>(0);
        var d7 = vec4<i32>(0);
        for (var q = 0u; q < 4u; q++) {
            let j0 = q * 4u;
            let w0 = block_w[(j0 + 0u) * 16u + tx];
            let w1 = block_w[(j0 + 1u) * 16u + tx];
            let w2 = block_w[(j0 + 2u) * 16u + tx];
            let w3 = block_w[(j0 + 3u) * 16u + tx];
            let a0 = block_a[(rlane + 0u) * 4u + q];
            let a1 = block_a[(rlane + 8u) * 4u + q];
            let a2 = block_a[(rlane + 16u) * 4u + q];
            let a3 = block_a[(rlane + 24u) * 4u + q];
            let a4 = block_a[(rlane + 32u) * 4u + q];
            let a5 = block_a[(rlane + 40u) * 4u + q];
            let a6 = block_a[(rlane + 48u) * 4u + q];
            let a7 = block_a[(rlane + 56u) * 4u + q];
            d0 += vec4<i32>(dot4I8Packed(a0.x, w0.x), dot4I8Packed(a0.x, w0.y), dot4I8Packed(a0.x, w0.z), dot4I8Packed(a0.x, w0.w));
            d1 += vec4<i32>(dot4I8Packed(a1.x, w0.x), dot4I8Packed(a1.x, w0.y), dot4I8Packed(a1.x, w0.z), dot4I8Packed(a1.x, w0.w));
            d2 += vec4<i32>(dot4I8Packed(a2.x, w0.x), dot4I8Packed(a2.x, w0.y), dot4I8Packed(a2.x, w0.z), dot4I8Packed(a2.x, w0.w));
            d3 += vec4<i32>(dot4I8Packed(a3.x, w0.x), dot4I8Packed(a3.x, w0.y), dot4I8Packed(a3.x, w0.z), dot4I8Packed(a3.x, w0.w));
            d4 += vec4<i32>(dot4I8Packed(a4.x, w0.x), dot4I8Packed(a4.x, w0.y), dot4I8Packed(a4.x, w0.z), dot4I8Packed(a4.x, w0.w));
            d5 += vec4<i32>(dot4I8Packed(a5.x, w0.x), dot4I8Packed(a5.x, w0.y), dot4I8Packed(a5.x, w0.z), dot4I8Packed(a5.x, w0.w));
            d6 += vec4<i32>(dot4I8Packed(a6.x, w0.x), dot4I8Packed(a6.x, w0.y), dot4I8Packed(a6.x, w0.z), dot4I8Packed(a6.x, w0.w));
            d7 += vec4<i32>(dot4I8Packed(a7.x, w0.x), dot4I8Packed(a7.x, w0.y), dot4I8Packed(a7.x, w0.z), dot4I8Packed(a7.x, w0.w));
            d0 += vec4<i32>(dot4I8Packed(a0.y, w1.x), dot4I8Packed(a0.y, w1.y), dot4I8Packed(a0.y, w1.z), dot4I8Packed(a0.y, w1.w));
            d1 += vec4<i32>(dot4I8Packed(a1.y, w1.x), dot4I8Packed(a1.y, w1.y), dot4I8Packed(a1.y, w1.z), dot4I8Packed(a1.y, w1.w));
            d2 += vec4<i32>(dot4I8Packed(a2.y, w1.x), dot4I8Packed(a2.y, w1.y), dot4I8Packed(a2.y, w1.z), dot4I8Packed(a2.y, w1.w));
            d3 += vec4<i32>(dot4I8Packed(a3.y, w1.x), dot4I8Packed(a3.y, w1.y), dot4I8Packed(a3.y, w1.z), dot4I8Packed(a3.y, w1.w));
            d4 += vec4<i32>(dot4I8Packed(a4.y, w1.x), dot4I8Packed(a4.y, w1.y), dot4I8Packed(a4.y, w1.z), dot4I8Packed(a4.y, w1.w));
            d5 += vec4<i32>(dot4I8Packed(a5.y, w1.x), dot4I8Packed(a5.y, w1.y), dot4I8Packed(a5.y, w1.z), dot4I8Packed(a5.y, w1.w));
            d6 += vec4<i32>(dot4I8Packed(a6.y, w1.x), dot4I8Packed(a6.y, w1.y), dot4I8Packed(a6.y, w1.z), dot4I8Packed(a6.y, w1.w));
            d7 += vec4<i32>(dot4I8Packed(a7.y, w1.x), dot4I8Packed(a7.y, w1.y), dot4I8Packed(a7.y, w1.z), dot4I8Packed(a7.y, w1.w));
            d0 += vec4<i32>(dot4I8Packed(a0.z, w2.x), dot4I8Packed(a0.z, w2.y), dot4I8Packed(a0.z, w2.z), dot4I8Packed(a0.z, w2.w));
            d1 += vec4<i32>(dot4I8Packed(a1.z, w2.x), dot4I8Packed(a1.z, w2.y), dot4I8Packed(a1.z, w2.z), dot4I8Packed(a1.z, w2.w));
            d2 += vec4<i32>(dot4I8Packed(a2.z, w2.x), dot4I8Packed(a2.z, w2.y), dot4I8Packed(a2.z, w2.z), dot4I8Packed(a2.z, w2.w));
            d3 += vec4<i32>(dot4I8Packed(a3.z, w2.x), dot4I8Packed(a3.z, w2.y), dot4I8Packed(a3.z, w2.z), dot4I8Packed(a3.z, w2.w));
            d4 += vec4<i32>(dot4I8Packed(a4.z, w2.x), dot4I8Packed(a4.z, w2.y), dot4I8Packed(a4.z, w2.z), dot4I8Packed(a4.z, w2.w));
            d5 += vec4<i32>(dot4I8Packed(a5.z, w2.x), dot4I8Packed(a5.z, w2.y), dot4I8Packed(a5.z, w2.z), dot4I8Packed(a5.z, w2.w));
            d6 += vec4<i32>(dot4I8Packed(a6.z, w2.x), dot4I8Packed(a6.z, w2.y), dot4I8Packed(a6.z, w2.z), dot4I8Packed(a6.z, w2.w));
            d7 += vec4<i32>(dot4I8Packed(a7.z, w2.x), dot4I8Packed(a7.z, w2.y), dot4I8Packed(a7.z, w2.z), dot4I8Packed(a7.z, w2.w));
            d0 += vec4<i32>(dot4I8Packed(a0.w, w3.x), dot4I8Packed(a0.w, w3.y), dot4I8Packed(a0.w, w3.z), dot4I8Packed(a0.w, w3.w));
            d1 += vec4<i32>(dot4I8Packed(a1.w, w3.x), dot4I8Packed(a1.w, w3.y), dot4I8Packed(a1.w, w3.z), dot4I8Packed(a1.w, w3.w));
            d2 += vec4<i32>(dot4I8Packed(a2.w, w3.x), dot4I8Packed(a2.w, w3.y), dot4I8Packed(a2.w, w3.z), dot4I8Packed(a2.w, w3.w));
            d3 += vec4<i32>(dot4I8Packed(a3.w, w3.x), dot4I8Packed(a3.w, w3.y), dot4I8Packed(a3.w, w3.z), dot4I8Packed(a3.w, w3.w));
            d4 += vec4<i32>(dot4I8Packed(a4.w, w3.x), dot4I8Packed(a4.w, w3.y), dot4I8Packed(a4.w, w3.z), dot4I8Packed(a4.w, w3.w));
            d5 += vec4<i32>(dot4I8Packed(a5.w, w3.x), dot4I8Packed(a5.w, w3.y), dot4I8Packed(a5.w, w3.z), dot4I8Packed(a5.w, w3.w));
            d6 += vec4<i32>(dot4I8Packed(a6.w, w3.x), dot4I8Packed(a6.w, w3.y), dot4I8Packed(a6.w, w3.z), dot4I8Packed(a6.w, w3.w));
            d7 += vec4<i32>(dot4I8Packed(a7.w, w3.x), dot4I8Packed(a7.w, w3.y), dot4I8Packed(a7.w, w3.z), dot4I8Packed(a7.w, w3.w));
        }
        let sv = block_s[tx];
        acc0 = fma(vec4<f32>(d0), block_as[rlane + 0u] * sv, acc0);
        acc1 = fma(vec4<f32>(d1), block_as[rlane + 8u] * sv, acc1);
        acc2 = fma(vec4<f32>(d2), block_as[rlane + 16u] * sv, acc2);
        acc3 = fma(vec4<f32>(d3), block_as[rlane + 24u] * sv, acc3);
        acc4 = fma(vec4<f32>(d4), block_as[rlane + 32u] * sv, acc4);
        acc5 = fma(vec4<f32>(d5), block_as[rlane + 40u] * sv, acc5);
        acc6 = fma(vec4<f32>(d6), block_as[rlane + 48u] * sv, acc6);
        acc7 = fma(vec4<f32>(d7), block_as[rlane + 56u] * sv, acc7);
        workgroupBarrier();
    }
    let ccol = col0 + tx * 4u;
    write4(row0 + rlane + 0u, ccol, acc0);
    write4(row0 + rlane + 8u, ccol, acc1);
    write4(row0 + rlane + 16u, ccol, acc2);
    write4(row0 + rlane + 24u, ccol, acc3);
    write4(row0 + rlane + 32u, ccol, acc4);
    write4(row0 + rlane + 40u, ccol, acc5);
    write4(row0 + rlane + 48u, ccol, acc6);
    write4(row0 + rlane + 56u, ccol, acc7);
}
