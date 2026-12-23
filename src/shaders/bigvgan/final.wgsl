
struct FinalParams {
    len: u32,
    grid_x: u32,
    mode: u32,
    pad0: u32,
    lo: f32,
    hi: f32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<uniform> p: FinalParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = (wg.x + wg.y * p.grid_x) * 256u + lid.x;
    if (i >= p.len) { return; }
    if (p.mode == 1u) {
        x[i] = tanh(x[i]);
    } else {
        x[i] = clamp(x[i], p.lo, p.hi);
    }
}
