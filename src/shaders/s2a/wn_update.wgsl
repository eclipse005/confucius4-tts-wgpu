
struct WnUpdateParams { total: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: WnUpdateParams;
@group(0) @binding(1) var<storage, read_write> cur: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> rs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.total) { return; }
    let c = idx % 512u;
    let q = idx / 512u;
    let base = q * 1024u;
    cur[idx] = cur[idx] + rs[base + c];
    out[idx] = out[idx] + rs[base + 512u + c];
}
