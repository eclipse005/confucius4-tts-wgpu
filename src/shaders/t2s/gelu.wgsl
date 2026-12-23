
struct ElemParams { len: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: ElemParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
const C: f32 = 0.7978845608028654;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) { return; }
    let t = x[i];
    let inner = C * (t + 0.044715 * t * t * t);
    x[i] = 0.5 * t * (1.0 + tanh(inner));
}
