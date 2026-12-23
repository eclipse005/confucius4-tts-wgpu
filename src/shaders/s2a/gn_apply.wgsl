
struct GnParams { len: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: GnParams;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> stats: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) { return; }
    let c = i % 512u;
    let mean = stats[0];
    let inv = stats[1];
    let v = (y[i] - mean) * inv * w[c] + b[c];
    let sp = max(v, 0.0) + log(1.0 + exp(-abs(v)));
    y[i] = v * tanh(sp);
}
