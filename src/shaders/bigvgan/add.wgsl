
struct AddParams { len: u32, grid_x: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.x + wg.y * p.grid_x) * 256u + lid.x;
    if (i >= p.len) { return; }
    a[i] = a[i] + b[i];
}
