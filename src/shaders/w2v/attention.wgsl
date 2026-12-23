struct AttnParams { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> dist: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> mask: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

const HEADS: u32 = 16u;
const HD: u32 = 64u;
const HD4: u32 = 16u;
const H: u32 = 1024u;
const H4: u32 = 256u;
const SCALE: f32 = 0.125;
const NEG_FLT_MAX: f32 = -3.4028234663852886e38;
var<workgroup> q_sh: array<vec4<f32>, 16>;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let row = wg.y;
    let d = lid.x;
    let q4_base = row * H4 + head * HD4;
    if (d < 16u) {
        q_sh[d] = q[q4_base + d];
    }
    workgroupBarrier();

    var j = d;
    loop {
        if (j >= p.rows) { break; }
        let k4_base = j * H4 + head * HD4;
        var dot = 0.0;
        for (var c = 0u; c < HD4; c = c + 2u) {
            let k0 = k[k4_base + c];
            let k1 = k[k4_base + c + 1u];
            let q0 = q_sh[c];
            let q1 = q_sh[c + 1u];
            dot = dot + q0.x * k0.x;
            dot = dot + q0.y * k0.y;
            dot = dot + q0.z * k0.z;
            dot = dot + q0.w * k0.w;
            dot = dot + q1.x * k1.x;
            dot = dot + q1.y * k1.y;
            dot = dot + q1.z * k1.z;
            dot = dot + q1.w * k1.w;
        }
        var diff = i32(j) - i32(row);
        if (diff < -64) { diff = -64; }
        if (diff > 8) { diff = 8; }
        let bucket = u32(diff + 64);
        let db = bucket * HD4;
        var rel = 0.0;
        for (var c = 0u; c < HD4; c = c + 2u) {
            let d0 = dist[db + c];
            let d1 = dist[db + c + 1u];
            let q0 = q_sh[c];
            let q1 = q_sh[c + 1u];
            rel = rel + q0.x * d0.x;
            rel = rel + q0.y * d0.y;
            rel = rel + q0.z * d0.z;
            rel = rel + q0.w * d0.w;
            rel = rel + q1.x * d1.x;
            rel = rel + q1.y * d1.y;
            rel = rel + q1.z * d1.z;
            rel = rel + q1.w * d1.w;
        }
        var score = (dot + rel) * SCALE;
        if (mask[j] == 0u) {
            // Wav2Vec2BertEncoder adds finfo(f32).min to masked keys.
            score = score + NEG_FLT_MAX;
        }
        scores[j] = score;
        j = j + 64u;
    }
    workgroupBarrier();

    var local_max = NEG_FLT_MAX;
    j = d;
    loop {
        if (j >= p.rows) { break; }
        local_max = max(local_max, scores[j]);
        j = j + 64u;
    }
    red[d] = local_max;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (d < stride) { red[d] = max(red[d], red[d + stride]); }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let m = red[0];
    // All lanes must read the maximum before lane 0 reuses red[0] for the sum.
    workgroupBarrier();

    var local_sum = 0.0;
    j = d;
    loop {
        if (j >= p.rows) { break; }
        let e = exp(scores[j] - m);
        scores[j] = e;
        local_sum = local_sum + e;
        j = j + 64u;
    }
    red[d] = local_sum;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (d < stride) { red[d] = red[d] + red[d + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv_sum = 1.0 / red[0];

    var acc = 0.0;
    var jj = 0u;
    loop {
        if (jj >= p.rows) { break; }
        let w = scores[jj] * inv_sum;
        acc = acc + w * v[jj * H + head * HD + d];
        jj = jj + 1u;
    }
    y[row * H + head * HD + d] = acc;
}
