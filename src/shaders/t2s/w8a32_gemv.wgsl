// W8A32 grouped-int8 beam GEMV (rows 1..=4): weights stay packed as int8
// codes + per-(tile, group, column) scales, activations stay FP32. Each
// weight is dequantized in-register (`f32(q) * scale`) and multiplied with the
// FP32 activation, so there is no activation quantization error.
//
// Weight layout from the packer: [tile(n/16)][group(k/64)][quad(j)][col(c)][4 bytes]
// viewed as vec4<u32> words (4 adjacent columns per 16-byte load; byte t of a
// word is k = group*64 + j*4 + t). Two x-lanes split the 16 quads of a group
// (jj = 0/1, interleaved even/odd) and each y-lane owns one k-group; the
// 20-group block is reduced in ascending group order (4 groups unrolled per
// epilogue step), bias is added last.
// out_mode=1 applies the same fused GELU and interleaved [column, beam] output
// as gemv_beam4 / w8a8_gemv.
//
// Input layout:
//   x_interleaved = 0: row-major [row][k], read as vec4<f32> quads.
//   x_interleaved = 1: interleaved [k][4] (one vec4 of beams per k).
override beam_rows: u32 = 1u;
override out_mode: u32 = 0u;
override x_interleaved: u32 = 0u;
const C: f32 = 0.7978845608028654;
struct LinParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> sw: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<vec4<f32>, 640>;

// Sign-extended int8 bytes 0..3 of a packed quad word as f32.
fn unpack_q(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(word << 24u) >> 24),
        f32(i32(word << 16u) >> 24),
        f32(i32(word << 8u) >> 24),
        f32(i32(word) >> 24));
}

@compute @workgroup_size(8, 20)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tile = wg.x;
    let cq = lid.x & 3u;
    let jj = lid.x >> 2u;
    let split = lid.y;
    let ng = (p.k + 63u) / 64u;
    let k4 = p.k / 4u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    var base = 0u;
    loop {
        if (base >= ng) { break; }
        let count = min(20u, ng - base);
        if (split < count) {
            let gg = base + split;
            let wbase = (tile * ng + gg) * 64u;
            var a0 = vec4<f32>(0.0);
            var a1 = vec4<f32>(0.0);
            var a2 = vec4<f32>(0.0);
            var a3 = vec4<f32>(0.0);
            for (var q = 0u; q < 8u; q++) {
                let j = q * 2u + jj;
                let wv = w4[wbase + j * 4u + cq];
                let q0 = unpack_q(wv.x);
                let q1 = unpack_q(wv.y);
                let q2 = unpack_q(wv.z);
                let q3 = unpack_q(wv.w);
                let kk = gg * 16u + j;
                if (x_interleaved == 0u) {
                    let xv0 = x[kk];
                    a0 += vec4<f32>(dot(q0, xv0), dot(q1, xv0), dot(q2, xv0), dot(q3, xv0));
                    if (beam_rows > 1u) {
                        let xv1 = x[k4 + kk];
                        a1 += vec4<f32>(dot(q0, xv1), dot(q1, xv1), dot(q2, xv1), dot(q3, xv1));
                    }
                    if (beam_rows > 2u) {
                        let xv2 = x[2u * k4 + kk];
                        a2 += vec4<f32>(dot(q0, xv2), dot(q1, xv2), dot(q2, xv2), dot(q3, xv2));
                    }
                    if (beam_rows > 3u) {
                        let xv3 = x[3u * k4 + kk];
                        a3 += vec4<f32>(dot(q0, xv3), dot(q1, xv3), dot(q2, xv3), dot(q3, xv3));
                    }
                } else {
                    let v0 = x[kk * 4u];
                    let v1 = x[kk * 4u + 1u];
                    let v2 = x[kk * 4u + 2u];
                    let v3 = x[kk * 4u + 3u];
                    let xv0 = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
                    a0 += vec4<f32>(dot(q0, xv0), dot(q1, xv0), dot(q2, xv0), dot(q3, xv0));
                    if (beam_rows > 1u) {
                        let xv1 = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
                        a1 += vec4<f32>(dot(q0, xv1), dot(q1, xv1), dot(q2, xv1), dot(q3, xv1));
                    }
                    if (beam_rows > 2u) {
                        let xv2 = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
                        a2 += vec4<f32>(dot(q0, xv2), dot(q1, xv2), dot(q2, xv2), dot(q3, xv2));
                    }
                    if (beam_rows > 3u) {
                        let xv3 = vec4<f32>(v0.w, v1.w, v2.w, v3.w);
                        a3 += vec4<f32>(dot(q0, xv3), dot(q1, xv3), dot(q2, xv3), dot(q3, xv3));
                    }
                }
            }
            let pbase = split * 32u + jj * 16u + cq * 4u;
            part[pbase + 0u] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
            part[pbase + 1u] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
            part[pbase + 2u] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
            part[pbase + 3u] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);
        }
        workgroupBarrier();
        if (lid.y < 2u) {
            let ecol = lid.y * 8u + lid.x;
            var t = 0u;
            loop {
                if (t + 4u > count) { break; }
                let gg = base + t;
                let sc0 = sw[(tile * ng + gg + 0u) * 16u + ecol];
                let sc1 = sw[(tile * ng + gg + 1u) * 16u + ecol];
                let sc2 = sw[(tile * ng + gg + 2u) * 16u + ecol];
                let sc3 = sw[(tile * ng + gg + 3u) * 16u + ecol];
                let dv0 = part[(t + 0u) * 32u + ecol] + part[(t + 0u) * 32u + 16u + ecol];
                let dv1 = part[(t + 1u) * 32u + ecol] + part[(t + 1u) * 32u + 16u + ecol];
                let dv2 = part[(t + 2u) * 32u + ecol] + part[(t + 2u) * 32u + 16u + ecol];
                let dv3 = part[(t + 3u) * 32u + ecol] + part[(t + 3u) * 32u + 16u + ecol];
                acc0 = acc0 + dv0.x * sc0;
                acc0 = acc0 + dv1.x * sc1;
                acc0 = acc0 + dv2.x * sc2;
                acc0 = acc0 + dv3.x * sc3;
                if (beam_rows > 1u) {
                    acc1 = acc1 + dv0.y * sc0;
                    acc1 = acc1 + dv1.y * sc1;
                    acc1 = acc1 + dv2.y * sc2;
                    acc1 = acc1 + dv3.y * sc3;
                }
                if (beam_rows > 2u) {
                    acc2 = acc2 + dv0.z * sc0;
                    acc2 = acc2 + dv1.z * sc1;
                    acc2 = acc2 + dv2.z * sc2;
                    acc2 = acc2 + dv3.z * sc3;
                }
                if (beam_rows > 3u) {
                    acc3 = acc3 + dv0.w * sc0;
                    acc3 = acc3 + dv1.w * sc1;
                    acc3 = acc3 + dv2.w * sc2;
                    acc3 = acc3 + dv3.w * sc3;
                }
                t = t + 4u;
            }
            loop {
                if (t >= count) { break; }
                let gg = base + t;
                let sc = sw[(tile * ng + gg) * 16u + ecol];
                let dv = part[t * 32u + ecol] + part[t * 32u + 16u + ecol];
                acc0 = acc0 + dv.x * sc;
                if (beam_rows > 1u) { acc1 = acc1 + dv.y * sc; }
                if (beam_rows > 2u) { acc2 = acc2 + dv.z * sc; }
                if (beam_rows > 3u) { acc3 = acc3 + dv.w * sc; }
                t = t + 1u;
            }
        }
        base = base + 20u;
        if (base < ng) { workgroupBarrier(); }
    }
    if (lid.y < 2u) {
        let ecol = lid.y * 8u + lid.x;
        let col = tile * 16u + ecol;
        if (col < p.n) {
            let bv = b[col];
            if (out_mode == 0u) {
                y[col] = acc0 + bv;
                if (beam_rows > 1u) { y[p.n + col] = acc1 + bv; }
                if (beam_rows > 2u) { y[2u * p.n + col] = acc2 + bv; }
                if (beam_rows > 3u) { y[3u * p.n + col] = acc3 + bv; }
            } else {
                let v0 = acc0 + bv;
                let g0 = 0.5 * v0 * (1.0 + tanh(C * (v0 + 0.044715 * v0 * v0 * v0)));
                var g1 = 0.0;
                if (beam_rows > 1u) {
                    let v1 = acc1 + bv;
                    g1 = 0.5 * v1 * (1.0 + tanh(C * (v1 + 0.044715 * v1 * v1 * v1)));
                }
                var g2 = 0.0;
                if (beam_rows > 2u) {
                    let v2 = acc2 + bv;
                    g2 = 0.5 * v2 * (1.0 + tanh(C * (v2 + 0.044715 * v2 * v2 * v2)));
                }
                var g3 = 0.0;
                if (beam_rows > 3u) {
                    let v3 = acc3 + bv;
                    g3 = 0.5 * v3 * (1.0 + tanh(C * (v3 + 0.044715 * v3 * v3 * v3)));
                }
                y[col * 4u] = g0;
                y[col * 4u + 1u] = g1;
                y[col * 4u + 2u] = g2;
                y[col * 4u + 3u] = g3;
            }
        }
    }
}
