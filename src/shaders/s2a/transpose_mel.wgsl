
struct TransposeParams { rows: u32, batch: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: TransposeParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.batch * p.rows * 80u) { return; }
    let per_batch = p.rows * 80u;
    let b = idx / per_batch;
    let rem = idx % per_batch;
    let c = rem / p.rows;
    let r = rem % p.rows;
    dst[idx] = src[(b * p.rows + r) * 80u + c];
}
