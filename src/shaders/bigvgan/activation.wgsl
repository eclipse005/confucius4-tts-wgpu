// Fused alias-free activation: UpSample1d (12-tap kaiser filter, ratio 2,
// replicate pad 5, crop 15) -> Snake / SnakeBeta -> LowPassFilter1d (12 taps,
// stride 2, replicate pad 5 left / 6 right) on time-major [time, channels].
//
// Each workgroup owns a TILE_W x TILE_C tile of output frames/channels. It
// first computes the 2*TILE_W + 10 upsampled+activated positions needed by the
// tile's lowpass taps into shared memory, then filters them to [TILE_W,
// TILE_C] outputs. Both filters keep the standalone kernels' accumulation
// order; exp()/reciprocal are precomputed per channel by upload_activation.
struct ActParams {
    t_in: u32,
    channels: u32,
    grid_x: u32,
    ntiles_c: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}
const TILE_W: u32 = 16u;
const TILE_C: u32 = 16u;
const WIN: u32 = 2u * TILE_W + 10u;

@group(0) @binding(0) var<uniform> p: ActParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> up_filter: array<f32>;
@group(0) @binding(3) var<storage, read> down_filter: array<f32>;
@group(0) @binding(4) var<storage, read> snake_a: array<f32>;
@group(0) @binding(5) var<storage, read> snake_inv_b: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

var<workgroup> tile: array<f32, WIN * TILE_C>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let linear = wg.x + wg.y * p.grid_x;
    let t_tiles = (p.t_in + TILE_W - 1u) / TILE_W;
    let t_tile = linear / p.ntiles_c;
    if (t_tile >= t_tiles) { return; }
    let c_tile = linear % p.ntiles_c;
    let t0 = t_tile * TILE_W;
    let c0 = c_tile * TILE_C;
    let up_t = p.t_in * 2u;

    // Phase 1: fill the window of 2*TILE_W + 10 upsampled positions.
    let win_elems = WIN * TILE_C;
    for (var idx = li; idx < win_elems; idx = idx + 256u) {
        let q = idx / TILE_C;
        let c_loc = idx % TILE_C;
        let c = c0 + c_loc;
        var v = 0.0;
        if (c < p.channels) {
            let pidx = t0 * 2u + q;
            var st = 0u;
            if (pidx < 5u) {
                st = 0u;
            } else if (pidx < 5u + up_t) {
                st = pidx - 5u;
            } else {
                st = up_t - 1u;
            }
            let tgt = st + 15u;
            let parity = tgt & 1u;
            var acc = 0.0;
            for (var j = 0u; j < 6u; j = j + 1u) {
                let kk = parity + 2u * j;
                if (tgt >= kk) {
                    let num = tgt - kk;
                    let ti = num >> 1u;
                    if (ti < p.t_in + 10u) {
                        var sx = 0u;
                        if (ti < 5u) {
                            sx = 0u;
                        } else if (ti >= 5u + p.t_in) {
                            sx = p.t_in - 1u;
                        } else {
                            sx = ti - 5u;
                        }
                        acc = acc + x[sx * p.channels + c] * up_filter[kk] * 2.0;
                    }
                }
            }
            let a = snake_a[c];
            let s = sin(acc * a);
            v = acc + s * s * snake_inv_b[c];
        }
        tile[idx] = v;
    }
    workgroupBarrier();

    // Phase 2: 12-tap lowpass per output element (TILE_W * TILE_C == 256).
    let t_loc = li / TILE_C;
    let c_loc = li % TILE_C;
    let t_out = t0 + t_loc;
    let c = c0 + c_loc;
    if (t_out < p.t_in && c < p.channels) {
        var acc = 0.0;
        for (var kk = 0u; kk < 12u; kk = kk + 1u) {
            let q = t_loc * 2u + kk;
            acc = acc + tile[q * TILE_C + c_loc] * down_filter[kk];
        }
        y[t_out * p.channels + c] = acc;
    }
}
