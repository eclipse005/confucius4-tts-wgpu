
struct InputEmbedParams { rows: u32, batch: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: InputEmbedParams;
@group(0) @binding(1) var<storage, read> x_mel: array<f32>;
@group(0) @binding(2) var<storage, read> cond_mel: array<f32>;
@group(0) @binding(3) var<storage, read> mu_proj: array<f32>;
@group(0) @binding(4) var<storage, read> spk: array<f32>;
@group(0) @binding(5) var<storage, read_write> joined: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.batch * p.rows * 864u) { return; }
    let q = idx / 864u;
    let col = idx % 864u;
    let b = q / p.rows;
    let r = q % p.rows;
    var v = 0.0;
    if (col < 80u) {
        v = x_mel[col * p.rows + r];
    } else if (col < 160u) {
        if (b == 0u) { v = cond_mel[(col - 80u) * p.rows + r]; }
    } else if (col < 672u) {
        v = mu_proj[q * 512u + (col - 160u)];
    } else {
        if (b == 0u) { v = spk[col - 672u]; }
    }
    joined[idx] = v;
}
