//! Hand-written CPU kernels (rayon), the reference backend of this port.
//!
//! Every stage is validated against Python on this path first; the wgpu backend
//! is then held to the same results. Layouts follow PyTorch exactly — weights
//! row-major in the checkpoint's own orientation — so a transposed-linear or a
//! `(out, in, k)` convolution weight never needs an extra copy.
//!
//! Summation order is fixed per output element (each element is produced by one
//! worker), so the parallel and serial runs are bit-identical.

use rayon::prelude::*;

/// Geometry of a plain `nn.Conv1d`.
#[derive(Clone, Copy, Debug)]
pub struct Conv1d {
    pub cin: usize,
    pub cout: usize,
    pub ks: usize,
    pub dilation: usize,
    pub stride: usize,
    pub pad: usize,
    pub t_in: usize,
    pub t_out: usize,
}

impl Conv1d {
    /// Output length PyTorch computes for the same parameters.
    pub fn out_len(t_in: usize, ks: usize, dilation: usize, stride: usize, pad: usize) -> usize {
        (t_in + 2 * pad).saturating_sub(dilation * (ks - 1) + 1) / stride + 1
    }

    pub fn new(cin: usize, cout: usize, ks: usize, dilation: usize, stride: usize, pad: usize, t_in: usize) -> Self {
        Self {
            cin,
            cout,
            ks,
            dilation,
            stride,
            pad,
            t_in,
            t_out: Self::out_len(t_in, ks, dilation, stride, pad),
        }
    }
}

/// `y[m,n] = x[m,k] · w[n,k]^T + bias[n]`.
///
/// `transposed_w` selects the GPT2 `Conv1D` layout `(k, n)`, which the
/// text2semantic checkpoint uses for every attention and MLP matrix.
///
/// Both layouts are blocked so a single-token decode step still uses every
/// core (parallel over output columns) and a teacher-forced pass reuses each
/// weight tile across a block of rows. Per-output summation stays in k order,
/// so the blocked and scalar paths are bit-identical.
pub fn linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    transposed_w: bool,
) {
    assert_eq!(x.len(), m * k, "linear: x is {} values for {m}x{k}", x.len());
    assert_eq!(y.len(), m * n, "linear: y is {} values for {m}x{n}", y.len());
    if transposed_w {
        assert_eq!(w.len(), k * n, "linear: transposed w is {} values for {k}x{n}", w.len());
    } else {
        assert_eq!(w.len(), n * k, "linear: w is {} values for {n}x{k}", w.len());
    }
    if m == 0 {
        return;
    }
    let bias_at = |col: usize| bias.map_or(0.0, |b| b[col]);

    if m == 1 {
        const COLS: usize = 64;
        y.par_chunks_mut(COLS).enumerate().for_each(|(ci, out)| {
            let c0 = ci * COLS;
            let len = out.len();
            if transposed_w {
                out.fill(0.0);
                for kk in 0..k {
                    let a = x[kk];
                    let wrow = &w[kk * n + c0..kk * n + c0 + len];
                    for j in 0..len {
                        out[j] += a * wrow[j];
                    }
                }
                for j in 0..len {
                    out[j] += bias_at(c0 + j);
                }
            } else {
                for (j, slot) in out.iter_mut().enumerate() {
                    let col = c0 + j;
                    let weight = &w[col * k..(col + 1) * k];
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += x[kk] * weight[kk];
                    }
                    *slot = acc + bias_at(col);
                }
            }
        });
        return;
    }

    // Small-row non-transposed case: parallelize over column chunks and
    // process 8 rows x 4 columns per inner block so each weight load feeds 8
    // rows while preserving the per-element ascending-k accumulation order.
    if !transposed_w && m <= 32 && n >= 256 {
        const COLS: usize = 64;
        const RB: usize = 8;
        let chunks = n.div_ceil(COLS);
        let mut tmp = vec![0.0f32; chunks * m * COLS];
        tmp.par_chunks_mut(m * COLS).enumerate().for_each(|(ci, out)| {
            let c0 = ci * COLS;
            let len = (n - c0).min(COLS);
            for rg in (0..m).step_by(RB) {
                let rows = (m - rg).min(RB);
                let mut j = 0usize;
                while j + 4 <= len {
                    let col = c0 + j;
                    let w0 = &w[col * k..(col + 1) * k];
                    let w1 = &w[(col + 1) * k..(col + 2) * k];
                    let w2 = &w[(col + 2) * k..(col + 3) * k];
                    let w3 = &w[(col + 3) * k..(col + 4) * k];
                    if rows == RB {
                        let mut a00 = 0.0f32; let mut a01 = 0.0f32; let mut a02 = 0.0f32; let mut a03 = 0.0f32;
                        let mut a10 = 0.0f32; let mut a11 = 0.0f32; let mut a12 = 0.0f32; let mut a13 = 0.0f32;
                        let mut a20 = 0.0f32; let mut a21 = 0.0f32; let mut a22 = 0.0f32; let mut a23 = 0.0f32;
                        let mut a30 = 0.0f32; let mut a31 = 0.0f32; let mut a32 = 0.0f32; let mut a33 = 0.0f32;
                        let mut a40 = 0.0f32; let mut a41 = 0.0f32; let mut a42 = 0.0f32; let mut a43 = 0.0f32;
                        let mut a50 = 0.0f32; let mut a51 = 0.0f32; let mut a52 = 0.0f32; let mut a53 = 0.0f32;
                        let mut a60 = 0.0f32; let mut a61 = 0.0f32; let mut a62 = 0.0f32; let mut a63 = 0.0f32;
                        let mut a70 = 0.0f32; let mut a71 = 0.0f32; let mut a72 = 0.0f32; let mut a73 = 0.0f32;
                        let x0 = &x[rg * k..];
                        let x1 = &x[(rg + 1) * k..];
                        let x2 = &x[(rg + 2) * k..];
                        let x3 = &x[(rg + 3) * k..];
                        let x4 = &x[(rg + 4) * k..];
                        let x5 = &x[(rg + 5) * k..];
                        let x6 = &x[(rg + 6) * k..];
                        let x7 = &x[(rg + 7) * k..];
                        for kk in 0..k {
                            let v0 = w0[kk]; let v1 = w1[kk]; let v2 = w2[kk]; let v3 = w3[kk];
                            let r0 = x0[kk]; let r1 = x1[kk]; let r2 = x2[kk]; let r3 = x3[kk];
                            let r4 = x4[kk]; let r5 = x5[kk]; let r6 = x6[kk]; let r7 = x7[kk];
                            a00 += r0 * v0; a01 += r0 * v1; a02 += r0 * v2; a03 += r0 * v3;
                            a10 += r1 * v0; a11 += r1 * v1; a12 += r1 * v2; a13 += r1 * v3;
                            a20 += r2 * v0; a21 += r2 * v1; a22 += r2 * v2; a23 += r2 * v3;
                            a30 += r3 * v0; a31 += r3 * v1; a32 += r3 * v2; a33 += r3 * v3;
                            a40 += r4 * v0; a41 += r4 * v1; a42 += r4 * v2; a43 += r4 * v3;
                            a50 += r5 * v0; a51 += r5 * v1; a52 += r5 * v2; a53 += r5 * v3;
                            a60 += r6 * v0; a61 += r6 * v1; a62 += r6 * v2; a63 += r6 * v3;
                            a70 += r7 * v0; a71 += r7 * v1; a72 += r7 * v2; a73 += r7 * v3;
                        }
                        let o = &mut out[rg * COLS + j..];
                        o[0] = a00; o[1] = a01; o[2] = a02; o[3] = a03;
                        let o = &mut out[(rg + 1) * COLS + j..];
                        o[0] = a10; o[1] = a11; o[2] = a12; o[3] = a13;
                        let o = &mut out[(rg + 2) * COLS + j..];
                        o[0] = a20; o[1] = a21; o[2] = a22; o[3] = a23;
                        let o = &mut out[(rg + 3) * COLS + j..];
                        o[0] = a30; o[1] = a31; o[2] = a32; o[3] = a33;
                        let o = &mut out[(rg + 4) * COLS + j..];
                        o[0] = a40; o[1] = a41; o[2] = a42; o[3] = a43;
                        let o = &mut out[(rg + 5) * COLS + j..];
                        o[0] = a50; o[1] = a51; o[2] = a52; o[3] = a53;
                        let o = &mut out[(rg + 6) * COLS + j..];
                        o[0] = a60; o[1] = a61; o[2] = a62; o[3] = a63;
                        let o = &mut out[(rg + 7) * COLS + j..];
                        o[0] = a70; o[1] = a71; o[2] = a72; o[3] = a73;
                    } else {
                        for r in 0..rows {
                            let xr = &x[(rg + r) * k..];
                            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                            for kk in 0..k {
                                let xv = xr[kk];
                                a0 += xv * w0[kk];
                                a1 += xv * w1[kk];
                                a2 += xv * w2[kk];
                                a3 += xv * w3[kk];
                            }
                            let o = &mut out[(rg + r) * COLS + j..];
                            o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
                        }
                    }
                    j += 4;
                }
                while j < len {
                    let col = c0 + j;
                    let weight = &w[col * k..(col + 1) * k];
                    for r in 0..rows {
                        let xr = &x[(rg + r) * k..];
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += xr[kk] * weight[kk];
                        }
                        out[(rg + r) * COLS + j] = acc;
                    }
                    j += 1;
                }
            }
        });
        y.par_chunks_mut(n).enumerate().for_each(|(r, dst)| {
            for ci in 0..chunks {
                let c0 = ci * COLS;
                let len = (n - c0).min(COLS);
                let src = &tmp[ci * m * COLS + r * COLS..ci * m * COLS + r * COLS + len];
                for j in 0..len {
                    dst[c0 + j] = src[j] + bias_at(c0 + j);
                }
            }
        });
        return;
    }

    const COLS: usize = 64;
    let row_block = if m <= 32 { 1 } else { 8 };
    y.par_chunks_mut(row_block * n).enumerate().for_each(|(bi, block)| {
        let row_start = bi * row_block;
        let rows = block.len() / n;
        if transposed_w {
            let mut acc = vec![0.0f32; rows * COLS];
            for c0 in (0..n).step_by(COLS) {
                let len = (n - c0).min(COLS);
                acc.fill(0.0);
                for kk in 0..k {
                    let wrow = &w[kk * n + c0..kk * n + c0 + len];
                    for r in 0..rows {
                        let a = x[(row_start + r) * k + kk];
                        let rowacc = &mut acc[r * COLS..r * COLS + len];
                        for j in 0..len {
                            rowacc[j] += a * wrow[j];
                        }
                    }
                }
                for r in 0..rows {
                    let dst = &mut block[r * n + c0..r * n + c0 + len];
                    let src = &acc[r * COLS..r * COLS + len];
                    for j in 0..len {
                        dst[j] = src[j] + bias_at(c0 + j);
                    }
                }
            }
        } else {
            for c0 in (0..n).step_by(COLS) {
                let len = (n - c0).min(COLS);
                for r in 0..rows {
                    let src = &x[(row_start + r) * k..(row_start + r + 1) * k];
                    let dst = &mut block[r * n + c0..r * n + c0 + len];
                    let mut j = 0usize;
                    while j + 4 <= len {
                        let col = c0 + j;
                        let w0 = &w[col * k..(col + 1) * k];
                        let w1 = &w[(col + 1) * k..(col + 2) * k];
                        let w2 = &w[(col + 2) * k..(col + 3) * k];
                        let w3 = &w[(col + 3) * k..(col + 4) * k];
                        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0, 0.0, 0.0);
                        for kk in 0..k {
                            let xv = src[kk];
                            a0 += xv * w0[kk];
                            a1 += xv * w1[kk];
                            a2 += xv * w2[kk];
                            a3 += xv * w3[kk];
                        }
                        dst[j] = a0 + bias_at(col);
                        dst[j + 1] = a1 + bias_at(col + 1);
                        dst[j + 2] = a2 + bias_at(col + 2);
                        dst[j + 3] = a3 + bias_at(col + 3);
                        j += 4;
                    }
                    while j < len {
                        let col = c0 + j;
                        let weight = &w[col * k..(col + 1) * k];
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += src[kk] * weight[kk];
                        }
                        dst[j] = acc + bias_at(col);
                        j += 1;
                    }
                }
            }
        }
    });
}

/// `nn.Conv1d` forward, `[channels, time]` throughout, weights `(cout, cin, ks)`.
pub fn conv1d(x: &[f32], w: &[f32], bias: Option<&[f32]>, y: &mut [f32], p: &Conv1d) {
    assert_eq!(x.len(), p.cin * p.t_in);
    assert_eq!(w.len(), p.cout * p.cin * p.ks);
    assert_eq!(y.len(), p.cout * p.t_out);
    y.par_chunks_mut(p.t_out).enumerate().for_each(|(co, out)| {
        let bias_value = bias.map_or(0.0, |b| b[co]);
        let w_base = co * p.cin * p.ks;
        if p.stride != 1 {
            for slot in out.iter_mut() {
                *slot = bias_value;
            }
            for ci in 0..p.cin {
                let src = &x[ci * p.t_in..(ci + 1) * p.t_in];
                for kk in 0..p.ks {
                    let weight = w[w_base + ci * p.ks + kk];
                    if weight == 0.0 {
                        continue;
                    }
                    // t_out position t reads t*stride + k*dilation - pad.
                    let off = kk as isize * p.dilation as isize - p.pad as isize;
                    let mut t = if off < 0 {
                        ((-off) as usize + p.stride - 1) / p.stride
                    } else {
                        0
                    };
                    let mut s = off + (t * p.stride) as isize;
                    while t < p.t_out && s < p.t_in as isize {
                        out[t] += weight * src[s as usize];
                        t += 1;
                        s += p.stride as isize;
                    }
                }
            }
            return;
        }
        // Block time so each output element keeps the same (ci, kk) addition
        // order while independent scalar lanes hide load/FMA latency.
        const TB: usize = 32;
        let off_min = -(p.pad as isize);
        let off_max = ((p.ks - 1) * p.dilation) as isize - p.pad as isize;
        let mut base_t = 0usize;
        while base_t < p.t_out {
            let len = (p.t_out - base_t).min(TB);
            let interior = len == TB
                && base_t as isize + off_min >= 0
                && base_t as isize + TB as isize - 1 + off_max < p.t_in as isize;
            if interior {
                let mut a = [bias_value; TB];
                for ci in 0..p.cin {
                    let src = &x[ci * p.t_in..(ci + 1) * p.t_in];
                    for kk in 0..p.ks {
                        let weight = w[w_base + ci * p.ks + kk];
                        if weight == 0.0 {
                            continue;
                        }
                        let off = kk as isize * p.dilation as isize - p.pad as isize;
                        let s0 = (base_t as isize + off) as usize;
                        let seg = &src[s0..s0 + TB];
                        for i in 0..TB {
                            a[i] += weight * seg[i];
                        }
                    }
                }
                out[base_t..base_t + TB].copy_from_slice(&a);
            } else {
                for i in 0..len {
                    out[base_t + i] = bias_value;
                }
                for ci in 0..p.cin {
                    let src = &x[ci * p.t_in..(ci + 1) * p.t_in];
                    for kk in 0..p.ks {
                        let weight = w[w_base + ci * p.ks + kk];
                        if weight == 0.0 {
                            continue;
                        }
                        let off = kk as isize * p.dilation as isize - p.pad as isize;
                        for i in 0..len {
                            let s = (base_t + i) as isize + off;
                            if s >= 0 && s < p.t_in as isize {
                                out[base_t + i] += weight * src[s as usize];
                            }
                        }
                    }
                }
            }
            base_t += len;
        }
    });
}

/// `nn.ConvTranspose1d` forward, weights `(cin, cout, ks)`.
pub fn conv_transpose1d(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
) {
    let t_out = (t_in - 1) * stride + ks - 2 * pad;
    assert_eq!(x.len(), cin * t_in);
    assert_eq!(w.len(), cin * cout * ks);
    assert_eq!(y.len(), cout * t_out);
    y.par_chunks_mut(t_out).enumerate().for_each(|(co, out)| {
        let bias_value = bias.map_or(0.0, |b| b[co]);
        for slot in out.iter_mut() {
            *slot = bias_value;
        }
        for ci in 0..cin {
            let src = &x[ci * t_in..(ci + 1) * t_in];
            let base = ci * cout * ks + co * ks;
            for kk in 0..ks {
                let weight = w[base + kk];
                if weight == 0.0 {
                    continue;
                }
                for (ti, &value) in src.iter().enumerate() {
                    // destination index t_in*stride + kk - pad
                    let dst = ti * stride + kk;
                    if dst >= pad {
                        let dst = dst - pad;
                        if dst < t_out {
                            out[dst] += weight * value;
                        }
                    }
                }
            }
        }
    });
}

/// Alias-free `UpSample1d`: replicate pad, depthwise transposed conv, crop.
///
/// The checkpoint's filter is `(1, 1, 12)` expanded over channels by the
/// reference, so one shared 12-tap kernel covers every channel.
pub fn upsample2(x: &[f32], filter: &[f32], y: &mut [f32], channels: usize, t_in: usize) {
    // kaiser kernel size 12, ratio 2: pad 5, pad_left/right 15.
    const KS: usize = 12;
    const STRIDE: usize = 2;
    const PAD: usize = 5;
    const CROP: usize = 15;
    let t_padded = t_in + 2 * PAD;
    let t_raw = (t_padded - 1) * STRIDE + KS;
    assert_eq!(y.len(), channels * 2 * t_in);
    y.par_chunks_mut(2 * t_in).enumerate().for_each(|(c, out)| {
        let src = &x[c * t_in..(c + 1) * t_in];
        let mut padded = vec![0.0f32; t_padded];
        padded[..PAD].fill(src[0]);
        padded[PAD..PAD + t_in].copy_from_slice(src);
        padded[PAD + t_in..].fill(src[t_in - 1]);
        for slot in out.iter_mut() {
            *slot = 0.0;
        }
        for ti in 0..t_padded {
            let value = padded[ti];
            if value == 0.0 {
                continue;
            }
            for kk in 0..KS {
                let dst = ti * STRIDE + kk;
                if dst >= CROP && dst < t_raw - CROP {
                    // The reference scales by the ratio: `ratio * conv_transpose1d`.
                    out[dst - CROP] += value * filter[kk] * STRIDE as f32;
                }
            }
        }
    });
}

/// Alias-free `LowPassFilter1d`: replicate pad (5 left, 6 right), strided conv.
pub fn downsample2(x: &[f32], filter: &[f32], y: &mut [f32], channels: usize, t_in: usize) {
    const KS: usize = 12;
    const STRIDE: usize = 2;
    const PAD_LEFT: usize = 5;
    const PAD_RIGHT: usize = 6;
    let t_padded = t_in + PAD_LEFT + PAD_RIGHT;
    let t_out = (t_padded - KS) / STRIDE + 1;
    assert_eq!(t_out, t_in / 2);
    assert_eq!(y.len(), channels * t_out);
    y.par_chunks_mut(t_out).enumerate().for_each(|(c, out)| {
        let src = &x[c * t_in..(c + 1) * t_in];
        let mut padded = vec![0.0f32; t_padded];
        padded[..PAD_LEFT].fill(src[0]);
        padded[PAD_LEFT..PAD_LEFT + t_in].copy_from_slice(src);
        padded[PAD_LEFT + t_in..].fill(src[t_in - 1]);
        for (t, slot) in out.iter_mut().enumerate() {
            let base = t * STRIDE;
            let mut acc = 0.0f32;
            for kk in 0..KS {
                acc += padded[base + kk] * filter[kk];
            }
            *slot = acc;
        }
    });
}

/// `Snake`/`SnakeBeta` in place: `x + sin(x*alpha)^2 / (beta + 1e-9)`.
///
/// `logscale` takes `exp` of both parameters first, as the checkpoint's
/// `snake_logscale: true` requires.
pub fn snake_beta(x: &mut [f32], alpha: &[f32], beta: Option<&[f32]>, _channels: usize, time: usize, logscale: bool) {
    x.par_chunks_mut(time).enumerate().for_each(|(c, row)| {
        let a = if logscale { alpha[c].exp() } else { alpha[c] };
        let b = match beta {
            Some(beta) => {
                let v = if logscale { beta[c].exp() } else { beta[c] };
                v + 1e-9
            }
            None => a + 1e-9,
        };
        let inv_b = 1.0 / b;
        for value in row.iter_mut() {
            let s = (value.to_owned() * a).sin();
            *value += s * s * inv_b;
        }
    });
}

pub fn clamp(x: &mut [f32], lo: f32, hi: f32) {
    x.par_iter_mut().for_each(|v| {
        if *v < lo {
            *v = lo;
        } else if *v > hi {
            *v = hi;
        }
    });
}

/// `y += x` elementwise.
pub fn add_into(y: &mut [f32], x: &[f32]) {
    y.par_iter_mut().zip(x.par_iter()).for_each(|(a, b)| *a += b);
}

/// `y = a + b`.
pub fn add(a: &[f32], b: &[f32], y: &mut [f32]) {
    y.par_iter_mut()
        .zip(a.par_iter().zip(b.par_iter()))
        .for_each(|(o, (x, z))| *o = x + z);
}

/// `y = x * scale` (per column) for `[rows, cols]` row-major.
pub fn scale_cols(x: &mut [f32], scale: &[f32], cols: usize) {
    x.par_chunks_mut(cols).for_each(|row| {
        for (value, &s) in row.iter_mut().zip(scale) {
            *value *= s;
        }
    });
}

/// LayerNorm over the last axis of a `[rows, cols]` buffer.
pub fn layer_norm(x: &[f32], w: Option<&[f32]>, b: Option<&[f32]>, y: &mut [f32], _rows: usize, cols: usize, eps: f32) {
    y.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, out)| {
            let src = &x[row * cols..(row + 1) * cols];
            let mut mean = 0.0f32;
            for &v in src {
                mean += v;
            }
            mean /= cols as f32;
            let mut var = 0.0f32;
            for &v in src {
                let d = v - mean;
                var += d * d;
            }
            var /= cols as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..cols {
                let norm = (src[i] - mean) * inv;
                let g = w.map_or(1.0, |w| w[i]);
                let s = b.map_or(0.0, |b| b[i]);
                out[i] = norm * g + s;
            }
        });
}

/// RMSNorm over the last axis (`diffusers`/DiT convention, f32 compute).
pub fn rms_norm(x: &[f32], w: &[f32], y: &mut [f32], _rows: usize, cols: usize, eps: f32) {
    y.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, out)| {
            let src = &x[row * cols..(row + 1) * cols];
            let mut sum = 0.0f32;
            for &v in src {
                sum += v * v;
            }
            let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
            for i in 0..cols {
                out[i] = src[i] * inv * w[i];
            }
        });
}

/// GPT2's `gelu_new`: `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715x^3)))`.
pub fn gelu_tanh_inplace(x: &mut [f32]) {
    const C: f32 = 0.7978845608028654; // sqrt(2/pi)
    x.par_iter_mut().for_each(|v| {
        let t = *v;
        let inner = C * (t + 0.044715 * t * t * t);
        *v = 0.5 * t * (1.0 + inner.tanh());
    });
}

/// Exact GELU (`nn.GELU()`), used where the reference does not pick tanh.
pub fn gelu_inplace(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| {
        let t = *v;
        *v = 0.5 * t * (1.0 + erf(t / std::f32::consts::SQRT_2));
    });
}

pub fn silu_inplace(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| {
        *v = *v / (1.0 + (-*v).exp());
    });
}

pub fn mish_inplace(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| {
        let t = *v;
        *v = t * (1.0 + t.exp()).ln().tanh();
    });
}

/// Abramowitz & Stegun 7.1.26, max error 1.5e-7 — below f32 resolution.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

/// `nn.GroupNorm` in eval mode over `[channels, time]`.
pub fn group_norm(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32], channels: usize, time: usize, groups: usize, eps: f32) {
    let per_group = channels / groups;
    let count = (per_group * time) as f32;
    for g in 0..groups {
        let start = g * per_group;
        let mut mean = 0.0f32;
        for c in start..start + per_group {
            for t in 0..time {
                mean += x[c * time + t];
            }
        }
        mean /= count;
        let mut var = 0.0f32;
        for c in start..start + per_group {
            for t in 0..time {
                let d = x[c * time + t] - mean;
                var += d * d;
            }
        }
        var /= count;
        let inv = 1.0 / (var + eps).sqrt();
        for c in start..start + per_group {
            let scale = inv * w[c];
            let shift = b[c] - mean * scale;
            for t in 0..time {
                y[c * time + t] = x[c * time + t] * scale + shift;
            }
        }
    }
}

/// `F.interpolate(x, size=target, mode="nearest")` on `[channels, time]`.
///
/// PyTorch's nearest uses `floor(i * in / out)`, i.e. each output index picks
/// the source frame it falls in — not a rounded ratio.
pub fn nearest_interpolate(x: &[f32], y: &mut [f32], channels: usize, t_in: usize, t_out: usize) {
    let scale = t_in as f64 / t_out as f64;
    for c in 0..channels {
        for t in 0..t_out {
            let src = ((t as f64) * scale).floor() as usize;
            y[c * t_out + t] = x[c * t_in + src.min(t_in - 1)];
        }
    }
}

/// Copy embedding rows `ids` out of a `[vocab, dim]` table.
pub fn gather_rows(table: &[f32], ids: &[u32], y: &mut [f32], dim: usize) {
    for (row, &id) in ids.iter().enumerate() {
        let src = &table[id as usize * dim..(id as usize + 1) * dim];
        y[row * dim..(row + 1) * dim].copy_from_slice(src);
    }
}
