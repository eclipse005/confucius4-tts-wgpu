
struct RopeParams { rows: u32, batch: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: RopeParams;
@group(0) @binding(1) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.batch * p.rows * 256u) { return; }
    let seq_row = idx / 256u;
    let rem = idx % 256u;
    let row = seq_row % p.rows;
    let head = rem / 32u;
    let pair = rem % 32u;
    let cs = freqs[row * 64u + pair * 2u];
    let sn = freqs[row * 64u + pair * 2u + 1u];
    let qb = seq_row * 1536u + head * 64u + pair * 2u;
    let kb = qb + 512u;
    let q0 = qkv[qb];
    let q1 = qkv[qb + 1u];
    qkv[qb] = q0 * cs - q1 * sn;
    qkv[qb + 1u] = q1 * cs + q0 * sn;
    let k0 = qkv[kb];
    let k1 = qkv[kb + 1u];
    qkv[kb] = k0 * cs - k1 * sn;
    qkv[kb + 1u] = k1 * cs + k0 * sn;
}
