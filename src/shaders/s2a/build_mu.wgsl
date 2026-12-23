
struct MuParams { prompt_frames: u32, target_len: u32, batch: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: MuParams;
@group(0) @binding(1) var<storage, read> prompt_cond: array<f32>;
@group(0) @binding(2) var<storage, read> cond_target: array<f32>;
@group(0) @binding(3) var<storage, read_write> mu: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let rows = p.prompt_frames + p.target_len;
    if (idx >= p.batch * rows * 512u) { return; }
    let b = idx / (rows * 512u);
    let rem = idx % (rows * 512u);
    let r = rem / 512u;
    let c = rem % 512u;
    var v = 0.0;
    if (b == 0u) {
        if (r < p.prompt_frames) {
            v = prompt_cond[c];
        } else {
            v = cond_target[(r - p.prompt_frames) * 512u + c];
        }
    }
    mu[idx] = v;
}
