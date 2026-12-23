
struct DropPromptParams { rows: u32, prompt_frames: u32, target_len: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: DropPromptParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> mel: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 80u * p.target_len) { return; }
    let c = idx / p.target_len;
    let t = idx % p.target_len;
    mel[idx] = x[c * p.rows + p.prompt_frames + t];
}
