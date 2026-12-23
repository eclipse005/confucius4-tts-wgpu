// W8A8 grouped-int8 beam GEMV (rows 1..=4).
// Weight layout from the packer: [tile(n/16)][group(k/64)][quad(j)][col(c)][4 bytes]
// viewed as vec4<u32> words (4 adjacent columns per word). Activations come
// from w8a8_prepare as split scale/quad buffers: asc[row * ng + g] f32 and
// aq[(row * ng + g) * 4 + jq] vec4<u32>. Integer sums use dot4I8Packed per
// 64-k group; the FP32 epilogue applies fma(sum, act_scale * weight_scale, acc)
// in ascending group order and adds the bias last, matching gemv_beam /
// gemv_beam4 semantics.
override beam_rows: u32 = 3u;
override out_mode: u32 = 0u;
const C: f32 = 0.7978845608028654;
struct LinParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> aq: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> asc: array<f32>;
@group(0) @binding(3) var<storage, read> w4: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sw: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> part: array<vec4<i32>, 640>;

fn d4(a: u32, w: vec4<u32>) -> vec4<i32> {
    return vec4<i32>(
        dot4I8Packed(a, w.x),
        dot4I8Packed(a, w.y),
        dot4I8Packed(a, w.z),
        dot4I8Packed(a, w.w));
}

@compute @workgroup_size(8, 20)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tile = wg.x;
    let cq = lid.x & 3u;
    let jj = lid.x >> 2u;
    let split = lid.y;
    let ng = (p.k + 63u) / 64u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    var base = 0u;
    loop {
        if (base >= ng) { break; }
        let count = min(20u, ng - base);
        var d0 = vec4<i32>(0);
        var d1 = vec4<i32>(0);
        var d2 = vec4<i32>(0);
        var d3 = vec4<i32>(0);
        if (split < count) {
            let gg = base + split;
            let wbase = (tile * ng + gg) * 64u;
            let wl0 = w4[wbase + (0u + jj) * 4u + cq];
            let wh0 = w4[wbase + (2u + jj) * 4u + cq];
            let wl1 = w4[wbase + (4u + jj) * 4u + cq];
            let wh1 = w4[wbase + (6u + jj) * 4u + cq];
            let wl2 = w4[wbase + (8u + jj) * 4u + cq];
            let wh2 = w4[wbase + (10u + jj) * 4u + cq];
            let wl3 = w4[wbase + (12u + jj) * 4u + cq];
            let wh3 = w4[wbase + (14u + jj) * 4u + cq];
            {
                let a0 = aq[(0u * ng + gg) * 4u + 0u];
                var a1 = vec4<u32>(0u);
                var a2 = vec4<u32>(0u);
                var a3 = vec4<u32>(0u);
                if (beam_rows > 1u) { a1 = aq[(1u * ng + gg) * 4u + 0u]; }
                if (beam_rows > 2u) { a2 = aq[(2u * ng + gg) * 4u + 0u]; }
                if (beam_rows > 3u) { a3 = aq[(3u * ng + gg) * 4u + 0u]; }

                let al0 = select(a0.x, a0.y, jj != 0u);
                let ah0 = select(a0.z, a0.w, jj != 0u);
                d0 = d0 + d4(al0, wl0) + d4(ah0, wh0);
                if (beam_rows > 1u) {
                    let al1 = select(a1.x, a1.y, jj != 0u);
                    let ah1 = select(a1.z, a1.w, jj != 0u);
                    d1 = d1 + d4(al1, wl0) + d4(ah1, wh0);
                }
                if (beam_rows > 2u) {
                    let al2 = select(a2.x, a2.y, jj != 0u);
                    let ah2 = select(a2.z, a2.w, jj != 0u);
                    d2 = d2 + d4(al2, wl0) + d4(ah2, wh0);
                }
                if (beam_rows > 3u) {
                    let al3 = select(a3.x, a3.y, jj != 0u);
                    let ah3 = select(a3.z, a3.w, jj != 0u);
                    d3 = d3 + d4(al3, wl0) + d4(ah3, wh0);
                }
            }
            {
                let a0 = aq[(0u * ng + gg) * 4u + 1u];
                var a1 = vec4<u32>(0u);
                var a2 = vec4<u32>(0u);
                var a3 = vec4<u32>(0u);
                if (beam_rows > 1u) { a1 = aq[(1u * ng + gg) * 4u + 1u]; }
                if (beam_rows > 2u) { a2 = aq[(2u * ng + gg) * 4u + 1u]; }
                if (beam_rows > 3u) { a3 = aq[(3u * ng + gg) * 4u + 1u]; }

                let al0 = select(a0.x, a0.y, jj != 0u);
                let ah0 = select(a0.z, a0.w, jj != 0u);
                d0 = d0 + d4(al0, wl1) + d4(ah0, wh1);
                if (beam_rows > 1u) {
                    let al1 = select(a1.x, a1.y, jj != 0u);
                    let ah1 = select(a1.z, a1.w, jj != 0u);
                    d1 = d1 + d4(al1, wl1) + d4(ah1, wh1);
                }
                if (beam_rows > 2u) {
                    let al2 = select(a2.x, a2.y, jj != 0u);
                    let ah2 = select(a2.z, a2.w, jj != 0u);
                    d2 = d2 + d4(al2, wl1) + d4(ah2, wh1);
                }
                if (beam_rows > 3u) {
                    let al3 = select(a3.x, a3.y, jj != 0u);
                    let ah3 = select(a3.z, a3.w, jj != 0u);
                    d3 = d3 + d4(al3, wl1) + d4(ah3, wh1);
                }
            }
            {
                let a0 = aq[(0u * ng + gg) * 4u + 2u];
                var a1 = vec4<u32>(0u);
                var a2 = vec4<u32>(0u);
                var a3 = vec4<u32>(0u);
                if (beam_rows > 1u) { a1 = aq[(1u * ng + gg) * 4u + 2u]; }
                if (beam_rows > 2u) { a2 = aq[(2u * ng + gg) * 4u + 2u]; }
                if (beam_rows > 3u) { a3 = aq[(3u * ng + gg) * 4u + 2u]; }

                let al0 = select(a0.x, a0.y, jj != 0u);
                let ah0 = select(a0.z, a0.w, jj != 0u);
                d0 = d0 + d4(al0, wl2) + d4(ah0, wh2);
                if (beam_rows > 1u) {
                    let al1 = select(a1.x, a1.y, jj != 0u);
                    let ah1 = select(a1.z, a1.w, jj != 0u);
                    d1 = d1 + d4(al1, wl2) + d4(ah1, wh2);
                }
                if (beam_rows > 2u) {
                    let al2 = select(a2.x, a2.y, jj != 0u);
                    let ah2 = select(a2.z, a2.w, jj != 0u);
                    d2 = d2 + d4(al2, wl2) + d4(ah2, wh2);
                }
                if (beam_rows > 3u) {
                    let al3 = select(a3.x, a3.y, jj != 0u);
                    let ah3 = select(a3.z, a3.w, jj != 0u);
                    d3 = d3 + d4(al3, wl2) + d4(ah3, wh2);
                }
            }
            {
                let a0 = aq[(0u * ng + gg) * 4u + 3u];
                var a1 = vec4<u32>(0u);
                var a2 = vec4<u32>(0u);
                var a3 = vec4<u32>(0u);
                if (beam_rows > 1u) { a1 = aq[(1u * ng + gg) * 4u + 3u]; }
                if (beam_rows > 2u) { a2 = aq[(2u * ng + gg) * 4u + 3u]; }
                if (beam_rows > 3u) { a3 = aq[(3u * ng + gg) * 4u + 3u]; }

                let al0 = select(a0.x, a0.y, jj != 0u);
                let ah0 = select(a0.z, a0.w, jj != 0u);
                d0 = d0 + d4(al0, wl3) + d4(ah0, wh3);
                if (beam_rows > 1u) {
                    let al1 = select(a1.x, a1.y, jj != 0u);
                    let ah1 = select(a1.z, a1.w, jj != 0u);
                    d1 = d1 + d4(al1, wl3) + d4(ah1, wh3);
                }
                if (beam_rows > 2u) {
                    let al2 = select(a2.x, a2.y, jj != 0u);
                    let ah2 = select(a2.z, a2.w, jj != 0u);
                    d2 = d2 + d4(al2, wl3) + d4(ah2, wh3);
                }
                if (beam_rows > 3u) {
                    let al3 = select(a3.x, a3.y, jj != 0u);
                    let ah3 = select(a3.z, a3.w, jj != 0u);
                    d3 = d3 + d4(al3, wl3) + d4(ah3, wh3);
                }
            }
            let pbase = split * 32u + jj * 16u + cq * 4u;
            part[pbase + 0u] = vec4<i32>(d0.x, d1.x, d2.x, d3.x);
            part[pbase + 1u] = vec4<i32>(d0.y, d1.y, d2.y, d3.y);
            part[pbase + 2u] = vec4<i32>(d0.z, d1.z, d2.z, d3.z);
            part[pbase + 3u] = vec4<i32>(d0.w, d1.w, d2.w, d3.w);
        }
        workgroupBarrier();
        if (lid.y < 2u) {
            let ecol = lid.y * 8u + lid.x;
            var t = 0u;
            loop {
                if (t + 4u > count) { break; }
                let gg0 = base + t;
                let sc0 = sw[(tile * ng + gg0 + 0u) * 16u + ecol];
                let sc1 = sw[(tile * ng + gg0 + 1u) * 16u + ecol];
                let sc2 = sw[(tile * ng + gg0 + 2u) * 16u + ecol];
                let sc3 = sw[(tile * ng + gg0 + 3u) * 16u + ecol];
                let dv0 = part[(t + 0u) * 32u + ecol] + part[(t + 0u) * 32u + 16u + ecol];
                let dv1 = part[(t + 1u) * 32u + ecol] + part[(t + 1u) * 32u + 16u + ecol];
                let dv2 = part[(t + 2u) * 32u + ecol] + part[(t + 2u) * 32u + 16u + ecol];
                let dv3 = part[(t + 3u) * 32u + ecol] + part[(t + 3u) * 32u + 16u + ecol];
                let as00 = asc[0u * ng + gg0 + 0u];
                let as01 = asc[0u * ng + gg0 + 1u];
                let as02 = asc[0u * ng + gg0 + 2u];
                let as03 = asc[0u * ng + gg0 + 3u];
                acc0 = fma(f32(dv0.x), as00 * sc0, acc0);
                acc0 = fma(f32(dv1.x), as01 * sc1, acc0);
                acc0 = fma(f32(dv2.x), as02 * sc2, acc0);
                acc0 = fma(f32(dv3.x), as03 * sc3, acc0);
                if (beam_rows > 1u) {
                    let as10 = asc[1u * ng + gg0 + 0u];
                    let as11 = asc[1u * ng + gg0 + 1u];
                    let as12 = asc[1u * ng + gg0 + 2u];
                    let as13 = asc[1u * ng + gg0 + 3u];
                    acc1 = fma(f32(dv0.y), as10 * sc0, acc1);
                    acc1 = fma(f32(dv1.y), as11 * sc1, acc1);
                    acc1 = fma(f32(dv2.y), as12 * sc2, acc1);
                    acc1 = fma(f32(dv3.y), as13 * sc3, acc1);
                }
                if (beam_rows > 2u) {
                    let as20 = asc[2u * ng + gg0 + 0u];
                    let as21 = asc[2u * ng + gg0 + 1u];
                    let as22 = asc[2u * ng + gg0 + 2u];
                    let as23 = asc[2u * ng + gg0 + 3u];
                    acc2 = fma(f32(dv0.z), as20 * sc0, acc2);
                    acc2 = fma(f32(dv1.z), as21 * sc1, acc2);
                    acc2 = fma(f32(dv2.z), as22 * sc2, acc2);
                    acc2 = fma(f32(dv3.z), as23 * sc3, acc2);
                }
                if (beam_rows > 3u) {
                    let as30 = asc[3u * ng + gg0 + 0u];
                    let as31 = asc[3u * ng + gg0 + 1u];
                    let as32 = asc[3u * ng + gg0 + 2u];
                    let as33 = asc[3u * ng + gg0 + 3u];
                    acc3 = fma(f32(dv0.w), as30 * sc0, acc3);
                    acc3 = fma(f32(dv1.w), as31 * sc1, acc3);
                    acc3 = fma(f32(dv2.w), as32 * sc2, acc3);
                    acc3 = fma(f32(dv3.w), as33 * sc3, acc3);
                }
                t = t + 4u;
            }
            loop {
                if (t >= count) { break; }
                let gg = base + t;
                let sc = sw[(tile * ng + gg) * 16u + ecol];
                let dv = part[t * 32u + ecol] + part[t * 32u + 16u + ecol];
                acc0 = fma(f32(dv.x), asc[0u * ng + gg] * sc, acc0);
                if (beam_rows > 1u) { acc1 = fma(f32(dv.y), asc[1u * ng + gg] * sc, acc1); }
                if (beam_rows > 2u) { acc2 = fma(f32(dv.z), asc[2u * ng + gg] * sc, acc2); }
                if (beam_rows > 3u) { acc3 = fma(f32(dv.w), asc[3u * ng + gg] * sc, acc3); }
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
