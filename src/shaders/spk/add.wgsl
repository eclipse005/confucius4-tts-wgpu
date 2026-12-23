
struct AddParams { len: u32, relu: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) { return; }
    var v = a[i] + b[i];
    if (p.relu != 0u && v < 0.0) { v = 0.0; }
    a[i] = v;
}
