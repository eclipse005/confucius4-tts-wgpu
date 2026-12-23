struct WnGateParams { rows: u32, batch: u32, layer: u32, mod_row: u32 }
@group(0) @binding(0) var<uniform> p: WnGateParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> cond: array<f32>;
@group(0) @binding(3) var<storage, read_write> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> quads: array<u32>;
var<workgroup> red: array<f32, 128>;

fn qbyte(v: f32, scale: f32) -> u32 {
    let y = v / scale;
    let q = sign(y) * min(floor(abs(y) + 0.5), 127.0);
    return bitcast<u32>(i32(q)) & 255u;
}

fn pack4(a: f32, b: f32, c: f32, d: f32, scale: f32) -> u32 {
    return qbyte(a, scale) | (qbyte(b, scale) << 8u)
        | (qbyte(c, scale) << 16u) | (qbyte(d, scale) << 24u);
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q = wg.x;
    let t = lid.x;
    if (q >= p.batch * p.rows) { return; }
    let c0 = t * 4u;
    let off = p.mod_row * 8192u + p.layer * 1024u;
    let base = q * 1024u;
    var v = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let c = c0 + i;
        let t_in = x_in[base + c] + cond[off + c];
        let s_in = x_in[base + 512u + c] + cond[off + 512u + c];
        let tg = tanh(t_in);
        let sg = 1.0 / (1.0 + exp(-s_in));
        v[i] = tg * sg;
    }
    red[t] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    workgroupBarrier();
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if ((t & 15u) < stride) { red[t] = max(red[t], red[t + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let gmax = red[(t >> 4u) * 16u];
    let g = t >> 4u;
    let scale = select(max(gmax / 127.0, 1.17549435e-38), 1.0, gmax == 0.0);
    if ((t & 15u) == 0u) {
        scales[q * 8u + g] = scale;
    }
    quads[(q * 8u + g) * 16u + (t & 15u)] = pack4(v.x, v.y, v.z, v.w, scale);
}
