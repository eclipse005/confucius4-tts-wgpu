
struct ConcatLongParams { rows: u32, batch: u32, total: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: ConcatLongParams;
@group(0) @binding(1) var<storage, read> x_res: array<f32>;
@group(0) @binding(2) var<storage, read> x_mel: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.total) { return; }
    let q = idx / 592u;
    let col = idx % 592u;
    let r = q % p.rows;
    if (col < 512u) {
        out[idx] = x_res[q * 512u + col];
    } else {
        out[idx] = x_mel[(col - 512u) * p.rows + r];
    }
}
