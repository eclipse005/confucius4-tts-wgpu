// Each 32-column tile shares weights across 2..=4 beams. Keep the
// four independent K sums and their reduction order identical to GEMV.
override beam_rows: u32 = 3u;
struct LinParams { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: LinParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 512>;

// The pipeline specializes beam_rows so unused input loads disappear.
fn inputs(k: u32) -> vec4<f32> {
    var v = vec4<f32>(x[k], x[p.k + k], 0.0, 0.0);
    if (beam_rows > 2u) { v.z = x[2u * p.k + k]; }
    if (beam_rows > 3u) { v.w = x[3u * p.k + k]; }
    return v;
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let col_loc = tid % 32u;
    let kl = tid / 32u;
    let col = wg.x * 32u + col_loc;
    var acc = vec4<f32>(0.0);
    if (col < p.n) {
        // Issue independent weight loads before consuming them in K order.
        for (var k = kl; k < p.k; k += 32u) {
            let w0 = w[k * p.n + col];
            let w1 = w[(k + 4u) * p.n + col];
            let w2 = w[(k + 8u) * p.n + col];
            let w3 = w[(k + 12u) * p.n + col];
            let w4 = w[(k + 16u) * p.n + col];
            let w5 = w[(k + 20u) * p.n + col];
            let w6 = w[(k + 24u) * p.n + col];
            let w7 = w[(k + 28u) * p.n + col];
            acc += inputs(k) * w0;
            acc += inputs(k + 4u) * w1;
            acc += inputs(k + 8u) * w2;
            acc += inputs(k + 12u) * w3;
            acc += inputs(k + 16u) * w4;
            acc += inputs(k + 20u) * w5;
            acc += inputs(k + 24u) * w6;
            acc += inputs(k + 28u) * w7;
        }
    }
    red[tid] = acc.x;
    red[128u + tid] = acc.y;
    red[256u + tid] = acc.z;
    red[384u + tid] = acc.w;
    workgroupBarrier();
    if (kl == 0u && col < p.n) {
        let bv = b[col];
        let s0 = red[col_loc] + red[32u + col_loc]
            + red[64u + col_loc] + red[96u + col_loc];
        y[col] = s0 + bv;
        if (beam_rows > 1u) {
            let s1 = red[128u + col_loc] + red[128u + 32u + col_loc]
                + red[128u + 64u + col_loc] + red[128u + 96u + col_loc];
            y[p.n + col] = s1 + bv;
        }
        if (beam_rows > 2u) {
            let s2 = red[256u + col_loc] + red[256u + 32u + col_loc]
                + red[256u + 64u + col_loc] + red[256u + 96u + col_loc];
            y[2u * p.n + col] = s2 + bv;
        }
        if (beam_rows > 3u) {
            let s3 = red[384u + col_loc] + red[384u + 32u + col_loc]
                + red[384u + 64u + col_loc] + red[384u + 96u + col_loc];
            y[3u * p.n + col] = s3 + bv;
        }
    }
}
