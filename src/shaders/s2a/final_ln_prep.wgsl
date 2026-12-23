struct FinalLnParams { rows: u32, mod_row: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: FinalLnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ada: array<f32>;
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
    let row = wg.x;
    let t = lid.x;
    if (row >= p.rows) { return; }
    let c0 = t * 4u;
    let base = row * 512u + c0;
    let xv = vec4<f32>(x[base], x[base + 1u], x[base + 2u], x[base + 3u]);
    red[t] = xv.x + xv.y + xv.z + xv.w;
    workgroupBarrier();
    var stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { red[t] = red[t] + red[t + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let mean = red[0] / 512.0;
    workgroupBarrier();
    let diff = xv - vec4<f32>(mean);
    red[t] = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z + diff.w * diff.w;
    workgroupBarrier();
    stride = 64u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { red[t] = red[t] + red[t + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(red[0] / 512.0 + 1e-6);
    workgroupBarrier();
    let ada_base = p.mod_row * 1024u;
    let yv = vec4<f32>(
        (xv.x - mean) * inv * (1.0 + ada[ada_base + 512u + c0]) + ada[ada_base + c0],
        (xv.y - mean) * inv * (1.0 + ada[ada_base + 513u + c0]) + ada[ada_base + c0 + 1u],
        (xv.z - mean) * inv * (1.0 + ada[ada_base + 514u + c0]) + ada[ada_base + c0 + 2u],
        (xv.w - mean) * inv * (1.0 + ada[ada_base + 515u + c0]) + ada[ada_base + c0 + 3u],
    );
    red[t] = max(max(abs(yv.x), abs(yv.y)), max(abs(yv.z), abs(yv.w)));
    workgroupBarrier();
    stride = 8u;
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
        scales[row * 8u + g] = scale;
    }
    quads[(row * 8u + g) * 16u + (t & 15u)] = pack4(yv.x, yv.y, yv.z, yv.w, scale);
}
