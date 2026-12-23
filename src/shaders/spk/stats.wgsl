
struct StatsParams { channels: u32, t: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: StatsParams;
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
    var variance = 0.0;
    for (var ti = 0u; ti < p.t; ti = ti + 1u) {
        let d = x[base + ti] - mean;
        variance = variance + d * d;
    }
    var std_dev = 0.0;
    if (p.t > 1u) {
        std_dev = sqrt(variance / f32(p.t - 1u));
    }
    y[c] = mean;
    y[p.channels + c] = std_dev;
}
