
// GroupNorm with one group: mean/variance over every element of the sample.
struct GnParams { len: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: GnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= p.len) { break; }
        sum = sum + x[i];
        i = i + 256u;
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
    let mean = red[0] / f32(p.len);
    workgroupBarrier();

    var var_sum = 0.0;
    i = tid;
    loop {
        if (i >= p.len) { break; }
        let d = x[i] - mean;
        var_sum = var_sum + d * d;
        i = i + 256u;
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
    let inv = inverseSqrt(red[0] / f32(p.len) + 1e-5);
    if (tid == 0u) {
        stats[0] = mean;
        stats[1] = inv;
    }
}
