// Residual add fused into LayerNorm: x_new = x + res is written back to x,
// then normalized into y. Sums and outputs use the same order as the separate
// add and ln kernels.
struct LnParams { rows: u32, row_offset: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: LnParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> res: array<f32>;

const DIM: u32 = 1280u;
const EPS: f32 = 1e-5;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    let tid = lid.x;
    let in_base = (row + p.row_offset) * DIM;
    let out_base = row * DIM;

    var sum = 0.0;
    for (var d = tid; d < DIM; d = d + 256u) {
        let v = x[in_base + d] + res[in_base + d];
        x[in_base + d] = v;
        sum = sum + v;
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
    let mean = red[0] / 1280.0;
    // All threads must read red[0] before any thread overwrites red[0] with
    // its variance partial sum.
    workgroupBarrier();

    var var_sum = 0.0;
    for (var d = tid; d < DIM; d = d + 256u) {
        let diff = x[in_base + d] - mean;
        var_sum = var_sum + diff * diff;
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
    let inv = inverseSqrt(red[0] / 1280.0 + EPS);

    for (var d = tid; d < DIM; d = d + 256u) {
        let v = (x[in_base + d] - mean) * inv;
        y[out_base + d] = v * w[d] + b[d];
    }
}
