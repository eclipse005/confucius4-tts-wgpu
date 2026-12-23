struct WnPackParams { rows: u32, start: u32, suffix: u32, batch: u32 }
@group(0) @binding(0) var<uniform> p: WnPackParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.batch * p.suffix * 512u) { return; }
    let c = idx % 512u;
    let q = idx / 512u;
    let b = q / p.suffix;
    let r = q % p.suffix;
    let src_row = b * p.rows + p.start + r;
    dst[idx] = src[src_row * 512u + c];
}
