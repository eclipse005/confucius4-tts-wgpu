
struct Concat2Params { total: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: Concat2Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.total) { return; }
    let q = idx / 1024u;
    let col = idx % 1024u;
    if (col < 512u) {
        out[idx] = a[q * 512u + col];
    } else {
        out[idx] = b[q * 512u + (col - 512u)];
    }
}
