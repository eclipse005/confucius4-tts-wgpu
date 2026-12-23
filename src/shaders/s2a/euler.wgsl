
// x = x + dt * ((1 + cfg) * a - cfg * b), then zero the prompt region.
struct EulerParams {
    dt: f32,
    cfg: f32,
    total: u32,
    b_offset: u32,
    prompt_len: u32,
    rows: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<uniform> p: EulerParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> dphi: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.total) { return; }
    let t = i % p.rows;
    if (t < p.prompt_len) {
        x[i] = 0.0;
    } else {
        let a = dphi[i];
        let b = dphi[p.b_offset + i];
        let d = (1.0 + p.cfg) * a - p.cfg * b;
        x[i] = x[i] + p.dt * d;
    }
}
