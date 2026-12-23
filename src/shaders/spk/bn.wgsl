
struct BnParams { channels: u32, spatial: u32, relu: u32, pad0: u32 }
@group(0) @binding(0) var<uniform> p: BnParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> mean: array<f32>;
@group(0) @binding(3) var<storage, read> inv_std: array<f32>;
@group(0) @binding(4) var<storage, read> gamma: array<f32>;
@group(0) @binding(5) var<storage, read> beta: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.channels * p.spatial;
    if (idx >= total) { return; }
    let c = idx / p.spatial;
    var v = (x[idx] - mean[c]) * inv_std[c] * gamma[c] + beta[c];
    if (p.relu != 0u && v < 0.0) { v = 0.0; }
    y[idx] = v;
}
