
struct PromptXParams { prompt_frames: u32, rows: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: PromptXParams;
@group(0) @binding(1) var<storage, read> prompt_mel: array<f32>;
@group(0) @binding(2) var<storage, read_write> prompt_x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 80u * p.rows) { return; }
    let c = idx / p.rows;
    let t = idx % p.rows;
    if (t < p.prompt_frames) {
        prompt_x[idx] = prompt_mel[c * p.prompt_frames + t];
    } else {
        prompt_x[idx] = 0.0;
    }
}
