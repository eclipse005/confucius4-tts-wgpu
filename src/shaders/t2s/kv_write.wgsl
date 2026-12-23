
struct KvParams { rows: u32, base: u32, row_offset: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: KvParams;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.rows * 1280u;
    if (idx >= total) { return; }
    let r = idx / 1280u;
    let col = idx % 1280u;
    let src = (r + p.row_offset) * 3840u + col;
    let dst = (p.base + r) * 1280u + col;
    k_cache[dst] = qkv[src + 1280u];
    v_cache[dst] = qkv[src + 2560u];
}
