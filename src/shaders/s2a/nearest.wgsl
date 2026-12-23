
struct NearestParams { in_rows: u32, out_rows: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: NearestParams;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.out_rows * 512u) { return; }
    let t = idx / 512u;
    let c = idx % 512u;
    let src = (t * p.in_rows) / p.out_rows;
    out[idx] = inp[src * 512u + c];
}
