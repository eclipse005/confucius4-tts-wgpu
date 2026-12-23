
struct LnParams { rows: u32, dim: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: LnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let tid = lid.x;
    let dim = p.dim;
    let base = row * dim;
    var sum = 0.0;
    for (var d = tid; d < dim; d = d + 256u) {
        sum = sum + x[base + d];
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
    let mean = red[0] / f32(dim);
    // All lanes must read the mean before lane 0 reuses red[0] for variance.
    workgroupBarrier();
    var vsum = 0.0;
    for (var d = tid; d < dim; d = d + 256u) {
        let diff = x[base + d] - mean;
        vsum = vsum + diff * diff;
    }
    red[tid] = vsum;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(red[0] / f32(dim) + 1e-5);
    for (var d = tid; d < dim; d = d + 256u) {
        y[base + d] = (x[base + d] - mean) * inv * w[d] + b[d];
    }
}
