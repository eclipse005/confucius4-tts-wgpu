
struct FinalLnParams { rows: u32, mod_row: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: FinalLnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ada: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }
    let base = row * 512u;
    var sum = 0.0;
    var d = tid;
    loop {
        if (d >= 512u) { break; }
        sum = sum + x[base + d];
        d = d + 256u;
    }
    red[tid] = sum;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let mean = red[0] / 512.0;
    workgroupBarrier();
    var var_sum = 0.0;
    d = tid;
    loop {
        if (d >= 512u) { break; }
        let diff = x[base + d] - mean;
        var_sum = var_sum + diff * diff;
        d = d + 256u;
    }
    red[tid] = var_sum;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(red[0] / 512.0 + 1e-6);
    let ada_base = p.mod_row * 1024u;
    d = tid;
    loop {
        if (d >= 512u) { break; }
        let norm = (x[base + d] - mean) * inv;
        y[base + d] = norm * (1.0 + ada[ada_base + 512u + d]) + ada[ada_base + d];
        d = d + 256u;
    }
}
