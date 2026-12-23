
struct WnGateParams { rows: u32, batch: u32, layer: u32, mod_row: u32 }
@group(0) @binding(0) var<uniform> p: WnGateParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> cond: array<f32>;
@group(0) @binding(3) var<storage, read_write> acts: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.batch * p.rows * 512u) { return; }
    let c = idx % 512u;
    let q = idx / 512u;
    let off = p.mod_row * 8192u + p.layer * 1024u;
    let base = q * 1024u;
    let t_in = x_in[base + c] + cond[off + c];
    let s_in = x_in[base + 512u + c] + cond[off + 512u + c];
    let tg = tanh(t_in);
    let sg = 1.0 / (1.0 + exp(-s_in));
    acts[idx] = tg * sg;
}
