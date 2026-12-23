
struct ConcatCondParams { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: ConcatCondParams;
@group(0) @binding(1) var<storage, read> latent: array<f32>;
@group(0) @binding(2) var<storage, read> sem: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.rows * 2304u) { return; }
    let row = idx / 2304u;
    let col = idx % 2304u;
    if (col < 1280u) {
        out[idx] = latent[row * 1280u + col];
    } else {
        out[idx] = sem[row * 1024u + (col - 1280u)];
    }
}
