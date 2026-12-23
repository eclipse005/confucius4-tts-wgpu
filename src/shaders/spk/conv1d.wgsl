struct Conv1dParams {
    cin: u32, cout: u32, t_in: u32, t_out: u32,
    ks: u32, stride: u32, pad: u32, dilation: u32,
    relu: u32, pad0: u32, pad1: u32, pad2: u32,
}
@group(0) @binding(0) var<uniform> p: Conv1dParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.cout * p.t_out;
    if (idx >= total) { return; }
    let t = idx % p.t_out;
    let co = idx / p.t_out;
    var acc = b[co];
    if (p.ks == 1u && p.stride == 1u && p.pad == 0u) {
        // 1x1 pointwise: offsets do not depend on ci.
        let w_base = co * p.cin;
        for (var ci = 0u; ci < p.cin; ci = ci + 1u) {
            acc = acc + x[ci * p.t_in + t] * w[w_base + ci];
        }
    } else if (p.ks == 3u && p.stride == 1u) {
        let ti0 = i32(t) - i32(p.pad);
        let ti1 = ti0 + i32(p.dilation);
        let ti2 = ti1 + i32(p.dilation);
        let ok0 = ti0 >= 0 && ti0 < i32(p.t_in);
        let ok1 = ti1 >= 0 && ti1 < i32(p.t_in);
        let ok2 = ti2 >= 0 && ti2 < i32(p.t_in);
        let u0 = u32(max(ti0, 0));
        let u1 = u32(max(ti1, 0));
        let u2 = u32(max(ti2, 0));
        let w_base = co * p.cin * 3u;
        for (var ci = 0u; ci < p.cin; ci = ci + 1u) {
            let x_base = ci * p.t_in;
            let wb = w_base + ci * 3u;
            if (ok0) { acc = acc + x[x_base + u0] * w[wb]; }
            if (ok1) { acc = acc + x[x_base + u1] * w[wb + 1u]; }
            if (ok2) { acc = acc + x[x_base + u2] * w[wb + 2u]; }
        }
    } else {
        for (var ci = 0u; ci < p.cin; ci = ci + 1u) {
            for (var k = 0u; k < p.ks; k = k + 1u) {
                let ti = i32(t) * i32(p.stride) - i32(p.pad) + i32(k) * i32(p.dilation);
                if (ti >= 0 && ti < i32(p.t_in)) {
                    let x_idx = ci * p.t_in + u32(ti);
                    let w_idx = (co * p.cin + ci) * p.ks + k;
                    acc = acc + x[x_idx] * w[w_idx];
                }
            }
        }
    }
    if (p.relu != 0u && acc < 0.0) { acc = 0.0; }
    y[idx] = acc;
}
