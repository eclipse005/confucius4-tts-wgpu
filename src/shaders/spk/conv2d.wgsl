struct Conv2dParams {
    cin: u32, cout: u32, h_in: u32, w_in: u32,
    h_out: u32, w_out: u32, kh: u32, kw: u32,
    pad: u32, stride_h: u32, relu: u32, pad1: u32,
}
@group(0) @binding(0) var<uniform> p: Conv2dParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Four output channels per thread share each input load; consecutive
    // threads walk consecutive output columns (coalesced input). Each output
    // element keeps the original (ci, kh, kw) accumulation order.
    let idx = gid.x;
    let plane = p.h_out * p.w_out;
    let total = ((p.cout + 3u) / 4u) * plane;
    if (idx >= total) { return; }
    let pos = idx % plane;
    let cg = idx / plane;
    let ow = pos % p.w_out;
    let oh = pos / p.w_out;
    let co0 = cg * 4u;
    var a0 = b[co0];
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (co0 + 1u < p.cout) { a1 = b[co0 + 1u]; }
    if (co0 + 2u < p.cout) { a2 = b[co0 + 2u]; }
    if (co0 + 3u < p.cout) { a3 = b[co0 + 3u]; }
    let w_step = p.cin * p.kh * p.kw;
    for (var ci = 0u; ci < p.cin; ci = ci + 1u) {
        for (var kh = 0u; kh < p.kh; kh = kh + 1u) {
            let ih = i32(oh) * i32(p.stride_h) - i32(p.pad) + i32(kh);
            if (ih >= 0 && ih < i32(p.h_in)) {
                let x_row = (ci * p.h_in + u32(ih)) * p.w_in;
                for (var kw = 0u; kw < p.kw; kw = kw + 1u) {
                    let iw = i32(ow) - i32(p.pad) + i32(kw);
                    if (iw >= 0 && iw < i32(p.w_in)) {
                        let xv = x[x_row + u32(iw)];
                        let wb = ((co0 * p.cin + ci) * p.kh + kh) * p.kw + kw;
                        a0 = a0 + xv * w[wb];
                        if (co0 + 1u < p.cout) {
                            a1 = a1 + xv * w[wb + w_step];
                        }
                        if (co0 + 2u < p.cout) {
                            a2 = a2 + xv * w[wb + 2u * w_step];
                        }
                        if (co0 + 3u < p.cout) {
                            a3 = a3 + xv * w[wb + 3u * w_step];
                        }
                    }
                }
            }
        }
    }
    if (p.relu != 0u) {
        if (a0 < 0.0) { a0 = 0.0; }
        if (a1 < 0.0) { a1 = 0.0; }
        if (a2 < 0.0) { a2 = 0.0; }
        if (a3 < 0.0) { a3 = 0.0; }
    }
    let out_base = co0 * plane + pos;
    y[out_base] = a0;
    if (co0 + 1u < p.cout) { y[out_base + plane] = a1; }
    if (co0 + 2u < p.cout) { y[out_base + 2u * plane] = a2; }
    if (co0 + 3u < p.cout) { y[out_base + 3u * plane] = a3; }
}
