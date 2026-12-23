// Tiled online-softmax attention over already RoPE'd q/k in `qkv`.
// One workgroup computes 8 queries per head in two independent vec4 groups.
// Each vector lane keeps the scalar reduction order while sharing key and value loads.
// `qkv` is bound as vec4 so each lane reads its key row with contiguous
// 128-bit loads; scalar q/v components are extracted from those vectors.
// The tile scores/weights live in shared `weights_lo/hi` only: the max and sum
// reductions run in place over that buffer in two 8-way steps (9 barriers per
// 64-key tile instead of 17), keeping workgroup storage at 4096 B.
struct AttnParams { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

const QUERY_TILE: u32 = 8u;
const HEAD_DIM: u32 = 64u;
const HEAD_VEC: u32 = HEAD_DIM / 4u;
const DIM: u32 = 512u;
const DIM_VEC: u32 = DIM / 4u;
const QKV_DIM: u32 = 1536u;
const QKV_VEC: u32 = QKV_DIM / 4u;
const SCALE: f32 = 0.125;
var<workgroup> q_sh_lo: array<vec4<f32>, 64>;
var<workgroup> q_sh_hi: array<vec4<f32>, 64>;
var<workgroup> weights_lo: array<vec4<f32>, 64>;
var<workgroup> weights_hi: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // x is the query tile and y the head so neighboring workgroups share the
    // same head's keys and values in cache.
    let q_row = wg.x * QUERY_TILE;
    let head = wg.y;
    let batch = wg.z;
    let d = lid.x;
    let rows = p.rows;
    let row_base = batch * rows;
    let q_base = (row_base + q_row) * QKV_VEC + head * HEAD_VEC;
    let d_vec = d >> 2u;
    let d_lane = d & 3u;
    // Duplicate the last valid query in unused lanes so all threads reach
    // the barriers. Only valid lanes write to the output.
    var queries_lo: vec4<f32>;
    var queries_hi: vec4<f32>;
    for (var i = 0u; i < 4u; i++) {
        let offset = min(i, rows - 1u - q_row);
        let offset2 = min(i + 4u, rows - 1u - q_row);
        queries_lo[i] = qkv[q_base + offset * QKV_VEC + d_vec][d_lane];
        queries_hi[i] = qkv[q_base + offset2 * QKV_VEC + d_vec][d_lane];
    }
    q_sh_lo[d] = queries_lo;
    q_sh_hi[d] = queries_hi;
    workgroupBarrier();

    var m_lo = vec4<f32>(-1.0e30);
    var m_hi = vec4<f32>(-1.0e30);
    var l_lo = vec4<f32>(0.0);
    var l_hi = vec4<f32>(0.0);
    var acc_lo = vec4<f32>(0.0);
    var acc_hi = vec4<f32>(0.0);
    var tile_start = 0u;
    loop {
        if (tile_start >= rows) { break; }
        let j = tile_start + d;
        var score_lo = vec4<f32>(-1.0e30);
        var score_hi = vec4<f32>(-1.0e30);
        if (j < rows) {
            var dot_lo = vec4<f32>(0.0);
            var dot_hi = vec4<f32>(0.0);
            let k_base = (row_base + j) * QKV_VEC + DIM_VEC + head * HEAD_VEC;
            for (var c = 0u; c < HEAD_VEC; c = c + 4u) {
                let kv0 = qkv[k_base + c];
                let kv1 = qkv[k_base + c + 1u];
                let kv2 = qkv[k_base + c + 2u];
                let kv3 = qkv[k_base + c + 3u];
                let d0 = c * 4u;
                dot_lo = dot_lo + q_sh_lo[d0] * kv0.x;
                dot_hi = dot_hi + q_sh_hi[d0] * kv0.x;
                dot_lo = dot_lo + q_sh_lo[d0 + 1u] * kv0.y;
                dot_hi = dot_hi + q_sh_hi[d0 + 1u] * kv0.y;
                dot_lo = dot_lo + q_sh_lo[d0 + 2u] * kv0.z;
                dot_hi = dot_hi + q_sh_hi[d0 + 2u] * kv0.z;
                dot_lo = dot_lo + q_sh_lo[d0 + 3u] * kv0.w;
                dot_hi = dot_hi + q_sh_hi[d0 + 3u] * kv0.w;
                let d1 = d0 + 4u;
                dot_lo = dot_lo + q_sh_lo[d1] * kv1.x;
                dot_hi = dot_hi + q_sh_hi[d1] * kv1.x;
                dot_lo = dot_lo + q_sh_lo[d1 + 1u] * kv1.y;
                dot_hi = dot_hi + q_sh_hi[d1 + 1u] * kv1.y;
                dot_lo = dot_lo + q_sh_lo[d1 + 2u] * kv1.z;
                dot_hi = dot_hi + q_sh_hi[d1 + 2u] * kv1.z;
                dot_lo = dot_lo + q_sh_lo[d1 + 3u] * kv1.w;
                dot_hi = dot_hi + q_sh_hi[d1 + 3u] * kv1.w;
                let d2 = d0 + 8u;
                dot_lo = dot_lo + q_sh_lo[d2] * kv2.x;
                dot_hi = dot_hi + q_sh_hi[d2] * kv2.x;
                dot_lo = dot_lo + q_sh_lo[d2 + 1u] * kv2.y;
                dot_hi = dot_hi + q_sh_hi[d2 + 1u] * kv2.y;
                dot_lo = dot_lo + q_sh_lo[d2 + 2u] * kv2.z;
                dot_hi = dot_hi + q_sh_hi[d2 + 2u] * kv2.z;
                dot_lo = dot_lo + q_sh_lo[d2 + 3u] * kv2.w;
                dot_hi = dot_hi + q_sh_hi[d2 + 3u] * kv2.w;
                let d3 = d0 + 12u;
                dot_lo = dot_lo + q_sh_lo[d3] * kv3.x;
                dot_hi = dot_hi + q_sh_hi[d3] * kv3.x;
                dot_lo = dot_lo + q_sh_lo[d3 + 1u] * kv3.y;
                dot_hi = dot_hi + q_sh_hi[d3 + 1u] * kv3.y;
                dot_lo = dot_lo + q_sh_lo[d3 + 2u] * kv3.z;
                dot_hi = dot_hi + q_sh_hi[d3 + 2u] * kv3.z;
                dot_lo = dot_lo + q_sh_lo[d3 + 3u] * kv3.w;
                dot_hi = dot_hi + q_sh_hi[d3 + 3u] * kv3.w;
            }
            score_lo = dot_lo * SCALE;
            score_hi = dot_hi * SCALE;
        }
        weights_lo[d] = score_lo;
        weights_hi[d] = score_hi;
        workgroupBarrier();
        // Tile max: 8 lanes fold 8 keys each, then lane 0 folds the 8
        // partials. The scores stay in registers, so the reduction may
        // overwrite `weights_*` in place.
        if (d < 8u) {
            let a0 = weights_lo[d];
            let a1 = weights_lo[d + 8u];
            let a2 = weights_lo[d + 16u];
            let a3 = weights_lo[d + 24u];
            let a4 = weights_lo[d + 32u];
            let a5 = weights_lo[d + 40u];
            let a6 = weights_lo[d + 48u];
            let a7 = weights_lo[d + 56u];
            let b0 = weights_hi[d];
            let b1 = weights_hi[d + 8u];
            let b2 = weights_hi[d + 16u];
            let b3 = weights_hi[d + 24u];
            let b4 = weights_hi[d + 32u];
            let b5 = weights_hi[d + 40u];
            let b6 = weights_hi[d + 48u];
            let b7 = weights_hi[d + 56u];
            weights_lo[d] = max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)));
            weights_hi[d] = max(max(max(b0, b1), max(b2, b3)), max(max(b4, b5), max(b6, b7)));
        }
        workgroupBarrier();
        if (d == 0u) {
            let a0 = weights_lo[0];
            let a1 = weights_lo[1];
            let a2 = weights_lo[2];
            let a3 = weights_lo[3];
            let a4 = weights_lo[4];
            let a5 = weights_lo[5];
            let a6 = weights_lo[6];
            let a7 = weights_lo[7];
            let b0 = weights_hi[0];
            let b1 = weights_hi[1];
            let b2 = weights_hi[2];
            let b3 = weights_hi[3];
            let b4 = weights_hi[4];
            let b5 = weights_hi[5];
            let b6 = weights_hi[6];
            let b7 = weights_hi[7];
            weights_lo[0] = max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)));
            weights_hi[0] = max(max(max(b0, b1), max(b2, b3)), max(max(b4, b5), max(b6, b7)));
        }
        workgroupBarrier();
        let tile_max_lo = weights_lo[0];
        let tile_max_hi = weights_hi[0];
        let m_new_lo = max(m_lo, tile_max_lo);
        let m_new_hi = max(m_hi, tile_max_hi);
        let scale_old_lo = exp(m_lo - m_new_lo);
        let scale_old_hi = exp(m_hi - m_new_hi);
        var e_lo = vec4<f32>(0.0);
        var e_hi = vec4<f32>(0.0);
        if (j < rows) {
            e_lo = exp(score_lo - m_new_lo);
            e_hi = exp(score_hi - m_new_hi);
        }
        // All threads must finish reading `weights_*[0]` before lane 0
        // overwrites it with its weight.
        workgroupBarrier();
        weights_lo[d] = e_lo;
        weights_hi[d] = e_hi;
        workgroupBarrier();
        acc_lo = acc_lo * scale_old_lo;
        acc_hi = acc_hi * scale_old_hi;
        let count = min(64u, rows - tile_start);
        let v_base = (row_base + tile_start) * QKV_VEC + 2u * DIM_VEC + head * HEAD_VEC;
        var jj = 0u;
        loop {
            if (jj + 8u > count) { break; }
            let v0 = qkv[v_base + (jj + 0u) * QKV_VEC + d_vec][d_lane];
            let v1 = qkv[v_base + (jj + 1u) * QKV_VEC + d_vec][d_lane];
            let v2 = qkv[v_base + (jj + 2u) * QKV_VEC + d_vec][d_lane];
            let v3 = qkv[v_base + (jj + 3u) * QKV_VEC + d_vec][d_lane];
            let v4 = qkv[v_base + (jj + 4u) * QKV_VEC + d_vec][d_lane];
            let v5 = qkv[v_base + (jj + 5u) * QKV_VEC + d_vec][d_lane];
            let v6 = qkv[v_base + (jj + 6u) * QKV_VEC + d_vec][d_lane];
            let v7 = qkv[v_base + (jj + 7u) * QKV_VEC + d_vec][d_lane];
            acc_lo += weights_lo[jj + 0u] * v0;
            acc_hi += weights_hi[jj + 0u] * v0;
            acc_lo += weights_lo[jj + 1u] * v1;
            acc_hi += weights_hi[jj + 1u] * v1;
            acc_lo += weights_lo[jj + 2u] * v2;
            acc_hi += weights_hi[jj + 2u] * v2;
            acc_lo += weights_lo[jj + 3u] * v3;
            acc_hi += weights_hi[jj + 3u] * v3;
            acc_lo += weights_lo[jj + 4u] * v4;
            acc_hi += weights_hi[jj + 4u] * v4;
            acc_lo += weights_lo[jj + 5u] * v5;
            acc_hi += weights_hi[jj + 5u] * v5;
            acc_lo += weights_lo[jj + 6u] * v6;
            acc_hi += weights_hi[jj + 6u] * v6;
            acc_lo += weights_lo[jj + 7u] * v7;
            acc_hi += weights_hi[jj + 7u] * v7;
            jj = jj + 8u;
        }
        loop {
            if (jj >= count) { break; }
            let value = qkv[v_base + jj * QKV_VEC + d_vec][d_lane];
            acc_lo += weights_lo[jj] * value;
            acc_hi += weights_hi[jj] * value;
            jj = jj + 1u;
        }
        // Tile sum: same in-place 8-way fold after the weights are consumed.
        // The combine order matches the original stride-32..1 pairwise tree
        // bit-for-bit, so results are identical to that reduction.
        workgroupBarrier();
        if (d < 8u) {
            let a0 = weights_lo[d];
            let a1 = weights_lo[d + 8u];
            let a2 = weights_lo[d + 16u];
            let a3 = weights_lo[d + 24u];
            let a4 = weights_lo[d + 32u];
            let a5 = weights_lo[d + 40u];
            let a6 = weights_lo[d + 48u];
            let a7 = weights_lo[d + 56u];
            let b0 = weights_hi[d];
            let b1 = weights_hi[d + 8u];
            let b2 = weights_hi[d + 16u];
            let b3 = weights_hi[d + 24u];
            let b4 = weights_hi[d + 32u];
            let b5 = weights_hi[d + 40u];
            let b6 = weights_hi[d + 48u];
            let b7 = weights_hi[d + 56u];
            weights_lo[d] = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7));
            weights_hi[d] = ((b0 + b4) + (b2 + b6)) + ((b1 + b5) + (b3 + b7));
        }
        workgroupBarrier();
        if (d == 0u) {
            let a0 = weights_lo[0];
            let a1 = weights_lo[1];
            let a2 = weights_lo[2];
            let a3 = weights_lo[3];
            let a4 = weights_lo[4];
            let a5 = weights_lo[5];
            let a6 = weights_lo[6];
            let a7 = weights_lo[7];
            let b0 = weights_hi[0];
            let b1 = weights_hi[1];
            let b2 = weights_hi[2];
            let b3 = weights_hi[3];
            let b4 = weights_hi[4];
            let b5 = weights_hi[5];
            let b6 = weights_hi[6];
            let b7 = weights_hi[7];
            weights_lo[0] = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7));
            weights_hi[0] = ((b0 + b4) + (b2 + b6)) + ((b1 + b5) + (b3 + b7));
        }
        workgroupBarrier();
        let l_tile_lo = weights_lo[0];
        let l_tile_hi = weights_hi[0];
        l_lo = l_lo * scale_old_lo + l_tile_lo;
        l_hi = l_hi * scale_old_hi + l_tile_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;
        workgroupBarrier();
        tile_start = tile_start + 64u;
    }
    let result_lo = acc_lo / l_lo;
    let result_hi = acc_hi / l_hi;
    let out_base = (row_base + q_row) * DIM + head * HEAD_DIM + d;
    for (var i = 0u; i < 4u; i++) {
        if (q_row + i < rows) {
            y[out_base + i * DIM] = result_lo[i];
        }
        if (q_row + i + 4u < rows) {
            y[out_base + (i + 4u) * DIM] = result_hi[i];
        }
    }
}
