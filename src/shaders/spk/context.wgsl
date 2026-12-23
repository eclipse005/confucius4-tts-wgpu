
struct ContextParams { channels: u32, t: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: ContextParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.channels) { return; }
    let base = c * p.t;
    var mean = 0.0;
    for (var ti = 0u; ti < p.t; ti = ti + 1u) {
        mean = mean + x[base + ti];
    }
    mean = mean / f32(p.t);
    let segments = (p.t + 99u) / 100u;
    for (var s = 0u; s < segments; s = s + 1u) {
        let start = s * 100u;
        let end = min(start + 100u, p.t);
        var sum = 0.0;
        for (var i = start; i < end; i = i + 1u) {
            sum = sum + x[base + i];
        }
        let seg_mean = sum / f32(end - start);
        for (var i = start; i < end; i = i + 1u) {
            y[base + i] = mean + seg_mean;
        }
    }
}
