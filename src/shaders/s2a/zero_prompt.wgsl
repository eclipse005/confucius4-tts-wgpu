
struct ZeroPromptParams { rows: u32, prompt_frames: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: ZeroPromptParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 80u * p.rows) { return; }
    let t = idx % p.rows;
    if (t < p.prompt_frames) { x[idx] = 0.0; }
}
