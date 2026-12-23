//! Lossless CPU-side weight layout conversions used at GPU load time.
//!
//! Both helpers copy `f32` values verbatim (no arithmetic), so bit patterns
//! including NaN payloads and signed zero are preserved exactly.

use rayon::prelude::*;

/// Destination rows processed per cache tile / Rayon task.
const BLOCK_ROWS: usize = 32;

/// Below this element count the conversion stays serial; large checkpoint
/// matrices are split across Rayon workers by destination row chunks.
const PARALLEL_THRESHOLD: usize = 64 * 1024;

/// Transpose a row-major `[rows, cols]` matrix to `[cols, rows]`.
pub(crate) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    convert(src, rows, cols, |offset, out| {
        transpose_2d_block(src, rows, cols, offset, out)
    })
}

// Give each worker exclusive ownership of a group of adjacent output rows.
fn convert(
    src: &[f32],
    width: usize,
    height: usize,
    fill: impl Fn(usize, &mut [f32]) + Sync,
) -> Vec<f32> {
    assert_eq!(src.len(), width * height, "weight layout size mismatch");
    let mut dst = vec![0.0; src.len()];
    if dst.is_empty() {
        return dst;
    }
    let chunk = BLOCK_ROWS * width;
    if src.len() >= PARALLEL_THRESHOLD && height > BLOCK_ROWS {
        dst.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(block, out)| fill(block * BLOCK_ROWS, out));
    } else {
        for (block, out) in dst.chunks_mut(chunk).enumerate() {
            fill(block * BLOCK_ROWS, out);
        }
    }
    dst
}

fn transpose_2d_block(src: &[f32], rows: usize, cols: usize, d0: usize, out: &mut [f32]) {
    let dc = out.len() / rows;
    for r in 0..rows {
        let src_row = &src[r * cols + d0..r * cols + d0 + dc];
        for (d_local, &v) in src_row.iter().enumerate() {
            out[d_local * rows + r] = v;
        }
    }
}

/// Convert a conventional Conv1d/Linear weight from `[out, in, tap]` to the
/// kernels' `[tap, in, out]` layout.
pub(crate) fn conv_weight_tap_in_out(
    src: &[f32],
    out_ch: usize,
    in_ch: usize,
    taps: usize,
) -> Vec<f32> {
    if taps == 1 {
        return transpose_2d(src, out_ch, in_ch);
    }
    convert(src, out_ch, taps * in_ch, |offset, out| {
        conv_block(src, out_ch, in_ch, taps, offset, out)
    })
}

fn conv_block(src: &[f32], out_ch: usize, in_ch: usize, taps: usize, p0: usize, out: &mut [f32]) {
    let src_cols = in_ch * taps;
    let chunk_rows = out.len() / out_ch;
    let mut cols = [0usize; BLOCK_ROWS];
    debug_assert!(chunk_rows <= BLOCK_ROWS);
    for (p_local, col) in cols.iter_mut().enumerate().take(chunk_rows) {
        let p = p0 + p_local;
        let tap = p / in_ch;
        let i = p - tap * in_ch;
        *col = i * taps + tap;
    }
    for o in 0..out_ch {
        let src_row = &src[o * src_cols..(o + 1) * src_cols];
        for p_local in 0..chunk_rows {
            out[p_local * out_ch + o] = src_row[cols[p_local]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bits(len: usize) -> Vec<f32> {
        let mut state = 0x9e3779b9u32;
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                match i % 11 {
                    0 => f32::from_bits(0x7fc0_0001), // quiet NaN payload
                    1 => f32::from_bits(0x7f80_0001), // signaling NaN payload
                    2 => f32::from_bits(0x8000_0000), // -0.0
                    3 => f32::from_bits(0x0000_0000), // +0.0
                    4 => f32::from_bits(0x7f80_0000), // +inf
                    5 => f32::from_bits(0xff80_0000), // -inf
                    6 => f32::from_bits(0x0000_0001), // subnormal
                    _ => f32::from_bits(state),
                }
            })
            .collect()
    }

    fn assert_bits_eq(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "bit mismatch at {i}: got 0x{:08x}, expected 0x{:08x}",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    fn naive_transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut dst = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                dst[c * rows + r] = src[r * cols + c];
            }
        }
        dst
    }

    fn naive_conv(src: &[f32], out_ch: usize, in_ch: usize, taps: usize) -> Vec<f32> {
        let mut dst = vec![0.0f32; out_ch * in_ch * taps];
        for o in 0..out_ch {
            for i in 0..in_ch {
                let src_base = (o * in_ch + i) * taps;
                for k in 0..taps {
                    dst[(k * in_ch + i) * out_ch + o] = src[src_base + k];
                }
            }
        }
        dst
    }

    #[test]
    fn transpose_2d_matches_naive_serial_edges_and_odd_dims() {
        let cases = [
            (0, 0),
            (0, 5),
            (5, 0),
            (1, 1),
            (1, 17),
            (17, 1),
            (3, 5),
            (5, 3),
            (7, 11),
            (11, 7),
            (31, 33),
            (33, 31),
            (63, 65),
        ];
        for (rows, cols) in cases {
            let src = sample_bits(rows * cols);
            let got = transpose_2d(&src, rows, cols);
            let want = naive_transpose(&src, rows, cols);
            assert_bits_eq(&got, &want);
        }
    }

    #[test]
    fn transpose_2d_matches_naive_parallel() {
        for (rows, cols) in [(257, 513), (513, 257), (129, 1021)] {
            assert!(rows * cols >= PARALLEL_THRESHOLD);
            let src = sample_bits(rows * cols);
            let got = transpose_2d(&src, rows, cols);
            let want = naive_transpose(&src, rows, cols);
            assert_bits_eq(&got, &want);
        }
    }

    #[test]
    fn conv_weight_matches_naive_serial_edges_and_odd_dims() {
        let cases = [
            (0, 0, 0),
            (0, 4, 3),
            (4, 0, 3),
            (4, 3, 0),
            (1, 1, 1),
            (2, 3, 1),
            (3, 2, 5),
            (7, 5, 3),
            (1, 17, 4),
            (17, 1, 3),
            (9, 11, 7),
        ];
        for (out_ch, in_ch, taps) in cases {
            let src = sample_bits(out_ch * in_ch * taps);
            let got = conv_weight_tap_in_out(&src, out_ch, in_ch, taps);
            let want = naive_conv(&src, out_ch, in_ch, taps);
            assert_bits_eq(&got, &want);
        }
    }

    #[test]
    fn conv_weight_matches_naive_parallel() {
        for (out_ch, in_ch, taps) in [(131, 129, 5), (257, 127, 3)] {
            assert!(out_ch * in_ch * taps >= PARALLEL_THRESHOLD);
            let src = sample_bits(out_ch * in_ch * taps);
            let got = conv_weight_tap_in_out(&src, out_ch, in_ch, taps);
            let want = naive_conv(&src, out_ch, in_ch, taps);
            assert_bits_eq(&got, &want);
        }
    }
}
