
struct ElemParams { len: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: ElemParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) { return; }
    let row = i / 1024u;
    let c = i % 1024u;
    let base = row * 2048u + c;
    let a = gate[base];
    let b = gate[base + 1024u];
    y[i] = a / (1.0 + exp(-b));
}
