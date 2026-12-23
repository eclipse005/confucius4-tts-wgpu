
struct DwParams { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: DwParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.rows * 1024u;
    if (idx >= total) { return; }
    let t = idx / 1024u;
    let c = idx % 1024u;
    var acc = 0.0;
    for (var k = 0u; k < 31u; k = k + 1u) {
        let pos = i32(t) + i32(k) - 30;
        if (pos >= 0 && pos < i32(p.rows)) {
            acc = acc + w[c * 31u + k] * x[u32(pos) * 1024u + c];
        }
    }
    y[idx] = acc;
}
