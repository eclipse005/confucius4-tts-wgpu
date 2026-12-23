
struct MaskParams { rows: u32, dim: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: MaskParams;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.rows * p.dim) { return; }
    let row = i / p.dim;
    if (mask[row] == 0u) { x[i] = 0.0; }
}
