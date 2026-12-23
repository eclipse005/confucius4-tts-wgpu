// Dynamic A8 activation quantization for W8 packed checkpoints.
// One workgroup (128 threads) per (512-k block of 8 groups, row): each thread
// loads one k-quad (4 consecutive k values), computes its max-abs, reduces
// per 16-lane group segment, then quantizes the quad with its group scale
// (max_abs / 127, scale 1 when all zero). Output per (row, group):
//   scales[row * ng + g]              f32
//   quads[(row * ng + g) * 16 + j]    u32   (j-th k-quad, 4 int8 little-endian)
// The quads buffer is bound as vec4<u32> by the GEMV/GEMM/conv kernels.
// With `interleaved` the source is the [k, 4] vec4-per-dimension layout written
// by the fused fc/attention kernels.
override interleaved: u32 = 0u;
struct PrepParams { k: u32, ng: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> quads: array<u32>;
var<workgroup> red: array<f32, 128>;

fn qbyte(v: f32, scale: f32) -> u32 {
    let y = v / scale;
    let q = sign(y) * min(floor(abs(y) + 0.5), 127.0);
    return bitcast<u32>(i32(q)) & 255u;
}

fn pack4(a: f32, b: f32, c: f32, d: f32, scale: f32) -> u32 {
    return qbyte(a, scale) | (qbyte(b, scale) << 8u)
        | (qbyte(c, scale) << 16u) | (qbyte(d, scale) << 24u);
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let blk = wg.x;
    let row = wg.y;
    let q = blk * 128u + t;
    let kk = q * 4u;
    var v = vec4<f32>(0.0);
    if (kk < p.k) {
        if (interleaved == 0u) {
            let b = row * p.k + kk;
            if (kk + 0u < p.k) { v.x = x[b]; }
            if (kk + 1u < p.k) { v.y = x[b + 1u]; }
            if (kk + 2u < p.k) { v.z = x[b + 2u]; }
            if (kk + 3u < p.k) { v.w = x[b + 3u]; }
        } else {
            let b = kk * 4u + row;
            if (kk + 0u < p.k) { v.x = x[b]; }
            if (kk + 1u < p.k) { v.y = x[b + 4u]; }
            if (kk + 2u < p.k) { v.z = x[b + 8u]; }
            if (kk + 3u < p.k) { v.w = x[b + 12u]; }
        }
    }
    quantize(t, blk, row, v);
}

// Only this entry point binds the second projection. Other callers keep
// the four-binding layout, including interleaved T2S activation preparation.
@group(0) @binding(4) var<storage, read> gate: array<f32>;

@compute @workgroup_size(128)
fn silu_mul(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let kk = (wg.x * 128u + t) * 4u;
    var v = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        if (kk + i < p.k) {
            let idx = wg.y * p.k + kk + i;
            let g = gate[idx];
            v[i] = (g / (1.0 + exp(-g))) * x[idx];
        }
    }
    quantize(t, wg.x, wg.y, v);
}

fn quantize(t: u32, blk: u32, row: u32, v: vec4<f32>) {
    red[t] = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    workgroupBarrier();
    // Reduce within each 16-lane segment (one 64-k group), all segments in parallel.
    var stride = 8u;
    loop {
        if (stride == 0u) { break; }
        if ((t & 15u) < stride) { red[t] = max(red[t], red[t + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let gmax = red[(t >> 4u) * 16u];
    let g = blk * 8u + (t >> 4u);
    let scale = select(max(gmax / 127.0, 1.17549435e-38), 1.0, gmax == 0.0);
    if ((t & 15u) == 0u && g < p.ng) {
        scales[row * p.ng + g] = scale;
    }
    if (g < p.ng) {
        quads[(row * p.ng + g) * 16u + (t & 15u)] = pack4(v.x, v.y, v.z, v.w, scale);
    }
}
