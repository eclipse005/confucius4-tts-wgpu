// W8A8 grouped-int8 time-major convolution (bias added last, bias-free is a
// zero-bias buffer). 64 output rows x 64 output columns per workgroup, 128
// threads (8 rows x 4 columns each), matching the dense 64-row GEMM tile.
// Activations are quantized per (row, 64-channel group) by the shared prepare
// kernel into split scale/quad buffers; per K64 group the kernel stages the
// activation window covering [row0 - pad, row0 + 64 + ks - 1 - pad) rows and
// then walks the taps, staging each tap's 64-column weight tile (16 quads x 16
// column-quads viewed as vec4<u32>) and column scales. Each tap accumulates
// dot4I8Packed sums that are scaled by act_scale * weight_scale in ascending
// (group, tap) order; bias is added last. Grid z selects the batch slice of
// `m` rows, mirroring tiled_gemm's convolution path.
struct ConvParams {
    m: u32, // rows per batch
    n: u32, // output channels
    k: u32, // input channels
    ks: u32, // kernel taps
    dilation: u32,
    pad: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<uniform> p: ConvParams;
@group(0) @binding(1) var<storage, read> aq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> asc: array<f32>;
@group(0) @binding(3) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sw4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
// 72 rows x 4 quad-vectors covers 64 output rows plus pad on both sides (pad <= 4).
var<workgroup> block_a: array<vec4<u32>, 288>;
var<workgroup> block_as: array<f32, 72>;
var<workgroup> block_w: array<vec4<u32>, 256>;
var<workgroup> block_s: array<vec4<f32>, 16>;

// `local` bounds-checks against the per-batch row count; `flat` is the global
// row index in the flattened [batch][rows][n] output.
fn write4(local: u32, flat: u32, col: u32, v: vec4<f32>) {
    if (local >= p.m) { return; }
    if (col < p.n) { out[flat * p.n + col] = v.x + bias[col]; }
    if (col + 1u < p.n) { out[flat * p.n + col + 1u] = v.y + bias[col + 1u]; }
    if (col + 2u < p.n) { out[flat * p.n + col + 2u] = v.z + bias[col + 2u]; }
    if (col + 3u < p.n) { out[flat * p.n + col + 3u] = v.w + bias[col + 3u]; }
}

fn stage_w(t: u32, g: u32, li: u32, tile0: u32, ng: u32, n_tiles: u32) {
    for (var half = 0u; half < 2u; half++) {
        let wi = li + half * 128u;
        let j = wi >> 4u;
        let cqi = wi & 15u;
        let tile = tile0 + (cqi >> 2u);
        var v = vec4<u32>(0u);
        if (tile < n_tiles) {
            v = w4[((t * n_tiles + tile) * ng + g) * 64u + j * 4u + (cqi & 3u)];
        }
        block_w[wi] = v;
    }
    if (li < 16u) {
        let tile = tile0 + (li >> 2u);
        var v = vec4<f32>(1.0);
        if (tile < n_tiles) {
            v = sw4[((t * n_tiles + tile) * ng + g) * 4u + (li & 3u)];
        }
        block_s[li] = v;
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let tile0 = wg.x * 4u;
    let base_row = wg.z * p.m;
    let ng = (p.k + 63u) / 64u;
    let n_tiles = (p.n + 15u) / 16u;
    let taps = p.ks;
    let pad = p.pad;
    let span = 64u + 2u * pad;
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
        // Stage the activation window for this group: span rows x 4 quads.
        var idx = li;
        loop {
            if (idx >= span * 4u) { break; }
            let r = idx >> 2u;
            let jq = idx & 3u;
            let local = i32(row0) + i32(r) - i32(pad);
            var av = vec4<u32>(0u);
            if (local >= 0 && local < i32(p.m)) {
                av = aq[((base_row + u32(local)) * ng + g) * 4u + jq];
            }
            block_a[idx] = av;
            if (jq == 0u) {
                var s = 0.0;
                if (local >= 0 && local < i32(p.m)) {
                    s = asc[(base_row + u32(local)) * ng + g];
                }
                block_as[r] = s;
            }
            idx = idx + 128u;
        }
        // Stage tap 0 together with the activation window so both share one
        // barrier instead of two.
        stage_w(0u, g, li, tile0, ng, n_tiles);
        workgroupBarrier();
        for (var t = 0u; t < taps; t++) {
            let off = t * p.dilation;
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
                let a0 = block_a[(rlane + 0u + off) * 4u + q];
                let a1 = block_a[(rlane + 8u + off) * 4u + q];
                let a2 = block_a[(rlane + 16u + off) * 4u + q];
                let a3 = block_a[(rlane + 24u + off) * 4u + q];
                let a4 = block_a[(rlane + 32u + off) * 4u + q];
                let a5 = block_a[(rlane + 40u + off) * 4u + q];
                let a6 = block_a[(rlane + 48u + off) * 4u + q];
                let a7 = block_a[(rlane + 56u + off) * 4u + q];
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
            let o0 = rlane + off;
            acc0 = fma(vec4<f32>(d0), block_as[o0 + 0u] * sv, acc0);
            acc1 = fma(vec4<f32>(d1), block_as[o0 + 8u] * sv, acc1);
            acc2 = fma(vec4<f32>(d2), block_as[o0 + 16u] * sv, acc2);
            acc3 = fma(vec4<f32>(d3), block_as[o0 + 24u] * sv, acc3);
            acc4 = fma(vec4<f32>(d4), block_as[o0 + 32u] * sv, acc4);
            acc5 = fma(vec4<f32>(d5), block_as[o0 + 40u] * sv, acc5);
            acc6 = fma(vec4<f32>(d6), block_as[o0 + 48u] * sv, acc6);
            acc7 = fma(vec4<f32>(d7), block_as[o0 + 56u] * sv, acc7);
            workgroupBarrier();
            if (t + 1u < taps) {
                stage_w(t + 1u, g, li, tile0, ng, n_tiles);
                workgroupBarrier();
            }
        }
    }
    let ccol = col0 + tx * 4u;
    let lrow = row0 + rlane;
    write4(lrow + 0u, base_row + lrow + 0u, ccol, acc0);
    write4(lrow + 8u, base_row + lrow + 8u, ccol, acc1);
    write4(lrow + 16u, base_row + lrow + 16u, ccol, acc2);
    write4(lrow + 24u, base_row + lrow + 24u, ccol, acc3);
    write4(lrow + 32u, base_row + lrow + 32u, ccol, acc4);
    write4(lrow + 40u, base_row + lrow + 40u, ccol, acc5);
    write4(lrow + 48u, base_row + lrow + 48u, ccol, acc6);
    write4(lrow + 56u, base_row + lrow + 56u, ccol, acc7);
}
