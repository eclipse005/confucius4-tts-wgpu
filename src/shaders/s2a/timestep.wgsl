struct TimestepParams { rows: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: TimestepParams;
@group(0) @binding(1) var<storage, read> t_batch: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= p.rows) { return; }
    let i = lid.x;
    let log_step = log(10000.0) / 128.0;
    let freq = exp(-f32(i) * log_step);
    let angle = 1000.0 * t_batch[row] * freq;
    let base = row * 256u;
    out[base + i] = cos(angle);
    out[base + i + 128u] = sin(angle);
}
