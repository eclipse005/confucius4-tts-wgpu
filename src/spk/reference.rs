//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

use crate::cpu_ops::{self, Conv1d};

use rayon::prelude::*;

impl Bn {
    /// Apply in place to a `[channels, spatial]` buffer.
    fn apply(&self, x: &mut [f32], channels: usize, spatial: usize) {
        debug_assert_eq!(x.len(), channels * spatial);
        x.par_chunks_mut(spatial).enumerate().for_each(|(c, row)| {
            let mean = self.mean[c];
            let inv = self.inv_std[c];
            let gamma = self.gamma[c];
            let beta = self.beta[c];
            for value in row {
                *value = (*value - mean) * inv * gamma + beta;
            }
        });
    }
}

fn relu_inplace(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| {
        if *v < 0.0 {
            *v = 0.0;
        }
    });
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Conv1 {
    fn forward(&self, weights: &Weights, x: &[f32], t_in: usize) -> Result<Vec<f32>> {
        let w = weights.view(&self.w)?;
        let p = Conv1d::new(
            self.cin,
            self.cout,
            self.ks,
            self.dilation,
            self.stride,
            self.pad,
            t_in,
        );
        let mut y = vec![0.0f32; self.cout * p.t_out];
        cpu_ops::conv1d(x, w.data, Some(&self.b), &mut y, &p);
        Ok(y)
    }
}

impl Conv2 {
    fn out_dims(&self, h_in: usize, w_in: usize) -> (usize, usize) {
        let h_out = (h_in + 2 * self.pad - self.kh) / self.stride_h + 1;
        let w_out = w_in + 2 * self.pad - self.kw + 1;
        (h_out, w_out)
    }

    /// `[cin, h, w]` -> `[cout, h_out, w_out]`, stride_w fixed at 1.
    fn forward(&self, weights: &Weights, x: &[f32], h_in: usize, w_in: usize) -> Result<Vec<f32>> {
        let view = weights.view(&self.w)?;
        let (h_out, w_out) = self.out_dims(h_in, w_in);
        let plane_in = h_in * w_in;
        let plane_out = h_out * w_out;
        let mut y = vec![0.0f32; self.cout * plane_out];
        y.par_chunks_mut(plane_out)
            .enumerate()
            .for_each(|(co, out)| {
                out.fill(self.b[co]);
                for ci in 0..self.cin {
                    let src_plane = &x[ci * plane_in..(ci + 1) * plane_in];
                    for kh in 0..self.kh {
                        let hi = kh as isize - self.pad as isize;
                        let oh_start = if hi < 0 {
                            ((-hi) + self.stride_h as isize - 1) / self.stride_h as isize
                        } else {
                            0
                        };
                        let mut oh = oh_start as usize;
                        while oh < h_out {
                            let src_h = oh as isize * self.stride_h as isize + hi;
                            if src_h < 0 || src_h >= h_in as isize {
                                oh += 1;
                                continue;
                            }
                            let dst_row = &mut out[oh * w_out..(oh + 1) * w_out];
                            let src_row =
                                &src_plane[src_h as usize * w_in..(src_h as usize + 1) * w_in];
                            for kw in 0..self.kw {
                                let weight = view.data
                                    [(((co * self.cin + ci) * self.kh + kh) * self.kw) + kw];
                                if weight == 0.0 {
                                    continue;
                                }
                                let off = kw as isize - self.pad as isize;
                                let ow_start = (-off).max(0) as usize;
                                let ow_end =
                                    (w_in as isize - off).min(w_out as isize).max(0) as usize;
                                let len = ow_end - ow_start;
                                let wi_start = (ow_start as isize + off) as usize;
                                for (dst, &src) in dst_row[ow_start..ow_end]
                                    .iter_mut()
                                    .zip(&src_row[wi_start..wi_start + len])
                                {
                                    *dst += weight * src;
                                }
                            }
                            oh += 1;
                        }
                    }
                }
            });
        Ok(y)
    }
}

impl BasicResBlock {
    fn forward(&self, weights: &Weights, x: &[f32], h: usize, t: usize) -> Result<Vec<f32>> {
        let mut out = self.conv1.forward(weights, x, h, t)?;
        let (h1, _) = self.conv1.out_dims(h, t);
        self.bn1.apply(&mut out, self.planes, h1 * t);
        relu_inplace(&mut out);
        let mut out = self.conv2.forward(weights, &out, h1, t)?;
        self.bn2.apply(&mut out, self.planes, h1 * t);
        if let Some((conv, bn)) = &self.shortcut {
            let mut sc = conv.forward(weights, x, h, t)?;
            bn.apply(&mut sc, self.planes, h1 * t);
            cpu_ops::add_into(&mut out, &sc);
        } else {
            debug_assert_eq!(out.len(), x.len());
            cpu_ops::add_into(&mut out, x);
        }
        relu_inplace(&mut out);
        Ok(out)
    }
}

impl Fcm {
    /// `(frames, 80)` -> `[320, frames]`.
    fn forward(&self, weights: &Weights, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        let mut x = vec![0.0f32; SPK_FEAT_DIM * frames];
        for t in 0..frames {
            for f in 0..SPK_FEAT_DIM {
                x[f * frames + t] = fbank[t * SPK_FEAT_DIM + f];
            }
        }
        let mut out = self.conv1.forward(weights, &x, SPK_FEAT_DIM, frames)?;
        self.bn1.apply(&mut out, 32, SPK_FEAT_DIM * frames);
        relu_inplace(&mut out);
        let mut h = SPK_FEAT_DIM;
        for block in &self.layer1 {
            out = block.forward(weights, &out, h, frames)?;
            h /= block.stride;
        }
        for block in &self.layer2 {
            out = block.forward(weights, &out, h, frames)?;
            h /= block.stride;
        }
        let mut out = self.conv2.forward(weights, &out, h, frames)?;
        let (h2, t2) = self.conv2.out_dims(h, frames);
        self.bn2.apply(&mut out, 32, h2 * t2);
        relu_inplace(&mut out);
        // (32, h2, t2) row-major == (32*h2, t2) with the same channel order.
        Ok(out)
    }
}

impl CamDenseLayer {
    fn forward(&self, weights: &Weights, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let mut h = x.to_vec();
        self.bn1.apply(&mut h, self.in_channels, t);
        relu_inplace(&mut h);
        let mut h = self.linear1.forward(weights, &h, t)?;
        self.bn2.apply(&mut h, BN_CHANNELS, t);
        relu_inplace(&mut h);

        let mut y = self.linear_local.forward(weights, &h, t)?;

        // CAMLayer context: channel mean over time + segment pooling (seg_len=100,
        // ceil_mode=True, out-of-range tail excluded from each window's divisor).
        let segments = t.div_ceil(100);
        let mut context = vec![0.0f32; BN_CHANNELS * t];
        for c in 0..BN_CHANNELS {
            let src = &h[c * t..(c + 1) * t];
            let mut mean = 0.0f32;
            for &v in src {
                mean += v;
            }
            mean /= t as f32;
            let mut seg_means = vec![0.0f32; segments];
            for (s, slot) in seg_means.iter_mut().enumerate() {
                let start = s * 100;
                let end = (start + 100).min(t);
                let mut sum = 0.0f32;
                for &v in &src[start..end] {
                    sum += v;
                }
                *slot = sum / (end - start) as f32;
            }
            let dst = &mut context[c * t..(c + 1) * t];
            for (idx, slot) in dst.iter_mut().enumerate() {
                *slot = mean + seg_means[idx / 100];
            }
        }
        let mut cam = self.cam1.forward(weights, &context, t)?;
        relu_inplace(&mut cam);
        let mut mask = self.cam2.forward(weights, &cam, t)?;
        for value in &mut mask {
            *value = sigmoid(*value);
        }
        debug_assert_eq!(y.len(), self.out_channels * t);
        for (value, &m) in y.iter_mut().zip(&mask) {
            *value *= m;
        }
        Ok(y)
    }
}

impl CamDenseBlock {
    fn forward(
        &self,
        weights: &Weights,
        x: &[f32],
        in_channels: usize,
        t: usize,
    ) -> Result<Vec<f32>> {
        let mut out = x.to_vec();
        let mut channels = in_channels;
        for layer in &self.layers {
            let y = layer.forward(weights, &out, t)?;
            let mut next = Vec::with_capacity((channels + GROWTH_RATE) * t);
            next.extend_from_slice(&out);
            next.extend_from_slice(&y);
            out = next;
            channels += GROWTH_RATE;
        }
        Ok(out)
    }
}

impl TransitLayer {
    fn forward(&self, weights: &Weights, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let mut h = x.to_vec();
        self.bn.apply(&mut h, self.in_channels, t);
        relu_inplace(&mut h);
        self.linear.forward(weights, &h, t)
    }
}

impl CAMPPlus {
    /// Mean-centred Kaldi fbank `(frames, 80)` -> raw style vector `[192]`.
    pub fn forward(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames == 0 {
            bail!("spk: empty fbank");
        }
        if fbank.len() != frames * SPK_FEAT_DIM {
            bail!(
                "spk: {} fbank values for {frames} x {SPK_FEAT_DIM}",
                fbank.len()
            );
        }
        let head = self.fcm.forward(&self.weights, fbank, frames)?;
        let t0 = frames;
        let mut x = self.tdnn.forward(&self.weights, &head, t0)?;
        // TDNNLayer: out length is ceil(frames / 2) for k=5, stride=2, pad=2.
        let t = (frames + 2 * 2 - 5) / 2 + 1;
        self.tdnn_bn.apply(&mut x, INIT_CHANNELS, t);
        relu_inplace(&mut x);

        let mut channels = INIT_CHANNELS;
        for (block, transit) in self.blocks.iter().zip(&self.transits) {
            x = block.forward(&self.weights, &x, channels, t)?;
            channels += block.layers.len() * GROWTH_RATE;
            x = transit.forward(&self.weights, &x, t)?;
            channels /= 2;
        }
        self.out_bn.apply(&mut x, channels, t);
        relu_inplace(&mut x);

        // StatsPool over time: concat(mean, std unbiased) per channel.
        let mut stats = vec![0.0f32; channels * 2];
        for c in 0..channels {
            let row = &x[c * t..(c + 1) * t];
            let mut mean = 0.0f32;
            for &v in row {
                mean += v;
            }
            mean /= t as f32;
            let mut var = 0.0f32;
            for &v in row {
                let d = v - mean;
                var += d * d;
            }
            let std = if t > 1 {
                (var / (t - 1) as f32).sqrt()
            } else {
                0.0
            };
            stats[c] = mean;
            stats[channels + c] = std;
        }

        let mut out = self.dense.forward(&self.weights, &stats, 1)?;
        self.dense_bn.apply(&mut out, SPK_EMBED_DIM, 1);
        debug_assert_eq!(out.len(), SPK_EMBED_DIM);
        Ok(out)
    }
}
