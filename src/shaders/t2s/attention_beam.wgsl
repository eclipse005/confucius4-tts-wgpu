enable wgpu_binding_array;
// Batched beam attention: one dispatch covers every head and logical beam
// row, selects each beam's physical KV cache from the packed slot map, writes
// the current token's K/V row into that slot, then attends over rows
// 0..base. Same per-key dot, softmax reduction and V accumulation order as
// attention.
struct AttnParams { rows: u32, base: u32, slot_pack: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> p: AttnParams;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
struct F32Buf { data: array<f32> };
struct F32Vec4Buf { data: array<vec4<f32>> };
@group(0) @binding(2) var<storage, read_write> k_caches: binding_array<F32Vec4Buf, 4>;
@group(0) @binding(3) var<storage, read_write> v_caches: binding_array<F32Buf, 4>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const HEADS: u32 = 20u;
const HEAD_DIM: u32 = 64u;
const DIM: u32 = 1280u;
const DIM4: u32 = 320u;
const QKV4: u32 = 960u;
const SCALE: f32 = 0.125;
var<workgroup> q_sh: array<vec4<f32>, 16>;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> red: array<f32, 64>;
var<workgroup> part_buf: array<f32, 576>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let row = wg.y;
    let d = lid.x;
    let slot = (p.slot_pack >> (row * 8u)) & 255u;
    let q4_base = row * QKV4 + head * 16u;
    let k_base = head * HEAD_DIM;
    let k4_base = head * 16u;
    if (d < 16u) {
        q_sh[d] = qkv[q4_base + d];
        k_caches[slot].data[p.base * DIM4 + k4_base + d] =
            qkv[row * QKV4 + DIM4 + k4_base + d];
    }
    let v4 = qkv[row * QKV4 + 2u * DIM4 + head * 16u + (d >> 2u)];
    let lane = d & 3u;
    var vv = 0.0;
    if (lane == 0u) { vv = v4.x; } else if (lane == 1u) { vv = v4.y; }
    else if (lane == 2u) { vv = v4.z; } else { vv = v4.w; }
    v_caches[slot].data[p.base * DIM + k_base + d] = vv;
    storageBarrier();
    workgroupBarrier();

    let count = p.base + 1u;

    // Cooperative coalesced K read: 4 lanes cover one key's 16 vec4 in 4
    // loads (64 floats = 256 B contiguous per key), 16 keys per sub-batch,
    // 4 sub-batches (64 keys) per barrier. The padded stride (72 floats)
    // avoids shared-memory bank conflicts; ping-pong halves remove the need
    // for a barrier between reading a batch and overwriting it.
    var j = d;
    let lk = d & 3u;
    let ks = d >> 2u;
    let q0 = q_sh[lk];
    let q1 = q_sh[lk + 4u];
    let q2 = q_sh[lk + 8u];
    let q3 = q_sh[lk + 12u];
    var j0 = 0u;
    var flip = 0u;
    loop {
        if (j0 >= count) { break; }
        let pb = flip * 288u;
        let jc0 = j0 + ks;
        var p0 = 0.0;
        if (jc0 < count) {
            let k00 = k_caches[slot].data[jc0 * DIM4 + k4_base + lk];
            let k01 = k_caches[slot].data[jc0 * DIM4 + k4_base + lk + 4u];
            let k02 = k_caches[slot].data[jc0 * DIM4 + k4_base + lk + 8u];
            let k03 = k_caches[slot].data[jc0 * DIM4 + k4_base + lk + 12u];
            var a0 = q0.x * k00.x + q0.y * k00.y + q0.z * k00.z + q0.w * k00.w;
            a0 = a0 + q1.x * k01.x + q1.y * k01.y + q1.z * k01.z + q1.w * k01.w;
            a0 = a0 + q2.x * k02.x + q2.y * k02.y + q2.z * k02.z + q2.w * k02.w;
            a0 = a0 + q3.x * k03.x + q3.y * k03.y + q3.z * k03.z + q3.w * k03.w;
            p0 = a0;
        }
        part_buf[pb + lk * 72u + ks] = p0;
        let jc1 = j0 + 16u + ks;
        var p1 = 0.0;
        if (jc1 < count) {
            let k10 = k_caches[slot].data[jc1 * DIM4 + k4_base + lk];
            let k11 = k_caches[slot].data[jc1 * DIM4 + k4_base + lk + 4u];
            let k12 = k_caches[slot].data[jc1 * DIM4 + k4_base + lk + 8u];
            let k13 = k_caches[slot].data[jc1 * DIM4 + k4_base + lk + 12u];
            var a1 = q0.x * k10.x + q0.y * k10.y + q0.z * k10.z + q0.w * k10.w;
            a1 = a1 + q1.x * k11.x + q1.y * k11.y + q1.z * k11.z + q1.w * k11.w;
            a1 = a1 + q2.x * k12.x + q2.y * k12.y + q2.z * k12.z + q2.w * k12.w;
            a1 = a1 + q3.x * k13.x + q3.y * k13.y + q3.z * k13.z + q3.w * k13.w;
            p1 = a1;
        }
        part_buf[pb + lk * 72u + 16u + ks] = p1;
        let jc2 = j0 + 32u + ks;
        var p2 = 0.0;
        if (jc2 < count) {
            let k20 = k_caches[slot].data[jc2 * DIM4 + k4_base + lk];
            let k21 = k_caches[slot].data[jc2 * DIM4 + k4_base + lk + 4u];
            let k22 = k_caches[slot].data[jc2 * DIM4 + k4_base + lk + 8u];
            let k23 = k_caches[slot].data[jc2 * DIM4 + k4_base + lk + 12u];
            var a2 = q0.x * k20.x + q0.y * k20.y + q0.z * k20.z + q0.w * k20.w;
            a2 = a2 + q1.x * k21.x + q1.y * k21.y + q1.z * k21.z + q1.w * k21.w;
            a2 = a2 + q2.x * k22.x + q2.y * k22.y + q2.z * k22.z + q2.w * k22.w;
            a2 = a2 + q3.x * k23.x + q3.y * k23.y + q3.z * k23.z + q3.w * k23.w;
            p2 = a2;
        }
        part_buf[pb + lk * 72u + 32u + ks] = p2;
        let jc3 = j0 + 48u + ks;
        var p3 = 0.0;
        if (jc3 < count) {
            let k30 = k_caches[slot].data[jc3 * DIM4 + k4_base + lk];
            let k31 = k_caches[slot].data[jc3 * DIM4 + k4_base + lk + 4u];
            let k32 = k_caches[slot].data[jc3 * DIM4 + k4_base + lk + 8u];
            let k33 = k_caches[slot].data[jc3 * DIM4 + k4_base + lk + 12u];
            var a3 = q0.x * k30.x + q0.y * k30.y + q0.z * k30.z + q0.w * k30.w;
            a3 = a3 + q1.x * k31.x + q1.y * k31.y + q1.z * k31.z + q1.w * k31.w;
            a3 = a3 + q2.x * k32.x + q2.y * k32.y + q2.z * k32.z + q2.w * k32.w;
            a3 = a3 + q3.x * k33.x + q3.y * k33.y + q3.z * k33.z + q3.w * k33.w;
            p3 = a3;
        }
        part_buf[pb + lk * 72u + 48u + ks] = p3;
        workgroupBarrier();
        let jc = j0 + d;
        if (jc < count) {
            let sum = part_buf[pb + d] + part_buf[pb + 72u + d] + part_buf[pb + 144u + d] + part_buf[pb + 216u + d];
            scores[jc] = sum * SCALE;
        }
        flip = 1u - flip;
        j0 = j0 + 64u;
    }
    workgroupBarrier();

    var local_max = -1.0e38;
    j = d;
    loop {
        if (j >= count) { break; }
        local_max = max(local_max, scores[j]);
        j = j + 64u;
    }
    red[d] = local_max;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (d < stride) { red[d] = max(red[d], red[d + stride]); }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let m = red[0];
    // All threads must read red[0] before any thread overwrites red[0] with
    // its softmax partial sum.
    workgroupBarrier();

    var local_sum = 0.0;
    j = d;
    loop {
        if (j >= count) { break; }
        let e = exp(scores[j] - m);
        scores[j] = e;
        local_sum = local_sum + e;
        j = j + 64u;
    }
    red[d] = local_sum;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (d < stride) { red[d] = red[d] + red[d + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv_sum = 1.0 / red[0];

    var acc = 0.0;
    var jj = 0u;
    loop {
        if (jj + 4u <= count) {
            let v0 = v_caches[slot].data[jj * DIM + k_base + d];
            let v1 = v_caches[slot].data[(jj + 1u) * DIM + k_base + d];
            let v2 = v_caches[slot].data[(jj + 2u) * DIM + k_base + d];
            let v3 = v_caches[slot].data[(jj + 3u) * DIM + k_base + d];
            let w0 = scores[jj] * inv_sum;
            let w1 = scores[jj + 1u] * inv_sum;
            let w2 = scores[jj + 2u] * inv_sum;
            let w3 = scores[jj + 3u] * inv_sum;
            acc = acc + w0 * v0;
            acc = acc + w1 * v1;
            acc = acc + w2 * v2;
            acc = acc + w3 * v3;
            jj = jj + 4u;
        } else {
            if (jj >= count) { break; }
            let wv = scores[jj] * inv_sum;
            acc = acc + wv * v_caches[slot].data[jj * DIM + k_base + d];
            jj = jj + 1u;
        }
    }
    // Interleaved [column, beam] layout consumed by the batched proj GEMV.
    y[(k_base + d) * 4u + row] = acc;
}
