// Four adjacent output columns per thread with vectorised weight loads. Same
// 32-column tile, four K splits and K accumulation order as gemv_beam; each
// column's partial sums reduce in the same order before adding bias.
override beam_rows: u32 = 3u;
// 0 = row-major output, 1 = fused GELU + interleaved [column, beam] output.
override out_mode: u32 = 0u;
const C: f32 = 0.7978845608028654;
struct LinParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 512>;

fn inputs(k: u32) -> vec4<f32> {
    var v = vec4<f32>(x[k], x[p.k + k], 0.0, 0.0);
    if (beam_rows > 2u) { v.z = x[2u * p.k + k]; }
    if (beam_rows > 3u) { v.w = x[3u * p.k + k]; }
    return v;
}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let cg = tid % 8u;
    let kl = tid / 8u;
    let col4 = wg.x * 8u + cg;
    let n4 = p.n / 4u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    if (col4 < n4) {
        for (var k = kl; k < p.k; k += 32u) {
            let w0 = w[k * n4 + col4];
            let w1 = w[(k + 4u) * n4 + col4];
            let w2 = w[(k + 8u) * n4 + col4];
            let w3 = w[(k + 12u) * n4 + col4];
            let w4 = w[(k + 16u) * n4 + col4];
            let w5 = w[(k + 20u) * n4 + col4];
            let w6 = w[(k + 24u) * n4 + col4];
            let w7 = w[(k + 28u) * n4 + col4];
            let x0 = inputs(k);
            a0 += x0 * w0.x;
            a1 += x0 * w0.y;
            a2 += x0 * w0.z;
            a3 += x0 * w0.w;
            let x1 = inputs(k + 4u);
            a0 += x1 * w1.x;
            a1 += x1 * w1.y;
            a2 += x1 * w1.z;
            a3 += x1 * w1.w;
            let x2 = inputs(k + 8u);
            a0 += x2 * w2.x;
            a1 += x2 * w2.y;
            a2 += x2 * w2.z;
            a3 += x2 * w2.w;
            let x3 = inputs(k + 12u);
            a0 += x3 * w3.x;
            a1 += x3 * w3.y;
            a2 += x3 * w3.z;
            a3 += x3 * w3.w;
            let x4 = inputs(k + 16u);
            a0 += x4 * w4.x;
            a1 += x4 * w4.y;
            a2 += x4 * w4.z;
            a3 += x4 * w4.w;
            let x5 = inputs(k + 20u);
            a0 += x5 * w5.x;
            a1 += x5 * w5.y;
            a2 += x5 * w5.z;
            a3 += x5 * w5.w;
            let x6 = inputs(k + 24u);
            a0 += x6 * w6.x;
            a1 += x6 * w6.y;
            a2 += x6 * w6.z;
            a3 += x6 * w6.w;
            let x7 = inputs(k + 28u);
            a0 += x7 * w7.x;
            a1 += x7 * w7.y;
            a2 += x7 * w7.z;
            a3 += x7 * w7.w;
        }
    }
    red[tid] = a0.x;
    red[32u + tid] = a1.x;
    red[64u + tid] = a2.x;
    red[96u + tid] = a3.x;
    red[128u + tid] = a0.y;
    red[160u + tid] = a1.y;
    red[192u + tid] = a2.y;
    red[224u + tid] = a3.y;
    red[256u + tid] = a0.z;
    red[288u + tid] = a1.z;
    red[320u + tid] = a2.z;
    red[352u + tid] = a3.z;
    red[384u + tid] = a0.w;
    red[416u + tid] = a1.w;
    red[448u + tid] = a2.w;
    red[480u + tid] = a3.w;
    workgroupBarrier();
    if (kl == 0u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = col4 * 4u + j;
            if (c < p.n) {
                let bv = b[c];
                let base = j * 32u + cg;
                var v0 = red[base] + red[base + 8u] + red[base + 16u] + red[base + 24u] + bv;
                var v1 = 0.0;
                var v2 = 0.0;
                var v3 = 0.0;
                if (beam_rows > 1u) {
                    v1 = red[128u + base] + red[128u + base + 8u]
                        + red[128u + base + 16u] + red[128u + base + 24u] + bv;
                }
                if (beam_rows > 2u) {
                    v2 = red[256u + base] + red[256u + base + 8u]
                        + red[256u + base + 16u] + red[256u + base + 24u] + bv;
                }
                if (beam_rows > 3u) {
                    v3 = red[384u + base] + red[384u + base + 8u]
                        + red[384u + base + 16u] + red[384u + base + 24u] + bv;
                }
                if (out_mode == 0u) {
                    y[c] = v0;
                    if (beam_rows > 1u) { y[p.n + c] = v1; }
                    if (beam_rows > 2u) { y[2u * p.n + c] = v2; }
                    if (beam_rows > 3u) { y[3u * p.n + c] = v3; }
                } else {
                    let g0 = 0.5 * v0 * (1.0 + tanh(C * (v0 + 0.044715 * v0 * v0 * v0)));
                    let g1 = 0.5 * v1 * (1.0 + tanh(C * (v1 + 0.044715 * v1 * v1 * v1)));
                    let g2 = 0.5 * v2 * (1.0 + tanh(C * (v2 + 0.044715 * v2 * v2 * v2)));
                    var g3 = 0.0;
                    if (beam_rows > 3u) {
                        g3 = 0.5 * v3 * (1.0 + tanh(C * (v3 + 0.044715 * v3 * v3 * v3)));
                    }
                    y[c * 4u] = g0;
                    y[c * 4u + 1u] = g1;
                    y[c * 4u + 2u] = g2;
                    y[c * 4u + 3u] = g3;
                }
            }
        }
    }
}
