//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

use crate::cpu_ops;

impl W2vBert {
    fn linear(&self, l: &Lin, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let w = view_handle(&self.weights, &l.w, "linear weight")?;
        let b = view_handle(&self.weights, &l.b, "linear bias")?;
        let mut y = vec![0.0f32; rows * l.rows];
        cpu_ops::linear(x, w.data, Some(b.data), &mut y, rows, l.rows, l.cols, false);
        Ok(y)
    }

    fn layer_norm(&self, n: &Norm, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let w = view_handle(&self.weights, &n.w, "norm weight")?;
        let b = view_handle(&self.weights, &n.b, "norm bias")?;
        let mut y = vec![0.0f32; x.len()];
        cpu_ops::layer_norm(
            x,
            Some(w.data),
            Some(b.data),
            &mut y,
            rows,
            W2V_HIDDEN,
            LN_EPS,
        );
        Ok(y)
    }

    fn feed_forward(&self, ff: &FeedForward, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let mut h = self.linear(&ff.inter_w, x, rows)?;
        cpu_ops::silu_inplace(&mut h);
        self.linear(&ff.out_w, &h, rows)
    }

    /// One Conformer layer; `x` is `(rows, 1024)` row-major.
    fn conformer(&self, layer: &Layer, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        // 1. FFN1 with the 0.5 residual weight.
        let normed = self.layer_norm(&layer.ffn1_ln, x, rows)?;
        let mut h = self.feed_forward(&layer.ffn1, &normed, rows)?;
        for (value, &res) in h.iter_mut().zip(x) {
            *value = *value * 0.5 + res;
        }

        // 2. Self-attention with relative_key bias.
        let normed = self.layer_norm(&layer.attn_ln, &h, rows)?;
        let attn = self.attention(&layer.attn, &normed, rows)?;
        for (value, &res) in h.iter_mut().zip(&attn) {
            *value += res;
        }

        // 3. Convolution module.
        let conv = self.conv_module(&layer.conv, &h, rows)?;
        for (value, &res) in h.iter_mut().zip(&conv) {
            *value += res;
        }

        // 4. FFN2 with the 0.5 residual weight, then the final LayerNorm.
        let normed = self.layer_norm(&layer.ffn2_ln, &h, rows)?;
        let ff = self.feed_forward(&layer.ffn2, &normed, rows)?;
        for (value, &res) in h.iter_mut().zip(&ff) {
            *value = res * 0.5 + *value;
        }
        self.layer_norm(&layer.final_ln, &h, rows)
    }

    fn attention(&self, attn: &Attention, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let q = self.linear(&attn.q, x, rows)?;
        let k = self.linear(&attn.k, x, rows)?;
        let v = self.linear(&attn.v, x, rows)?;
        let dist = view_handle(&self.weights, &attn.dist, "distance_embedding")?;
        let positions = (W2V_LEFT + W2V_RIGHT + 1) as usize;

        let scale = 1.0 / (W2V_HEAD_DIM as f32).sqrt();
        let mut y = vec![0.0f32; rows * W2V_HIDDEN];
        let mut scores = vec![0.0f32; rows];
        for head in 0..W2V_HEADS {
            let offset = head * W2V_HEAD_DIM;
            for i in 0..rows {
                let q_row = &q[i * W2V_HIDDEN + offset..i * W2V_HIDDEN + offset + W2V_HEAD_DIM];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k_row = &k[j * W2V_HIDDEN + offset..j * W2V_HIDDEN + offset + W2V_HEAD_DIM];
                    let mut acc = 0.0f32;
                    for d in 0..W2V_HEAD_DIM {
                        acc += q_row[d] * k_row[d];
                    }
                    let bucket =
                        (W2V_LEFT + (j as i64 - i as i64).clamp(-W2V_LEFT, W2V_RIGHT)) as usize;
                    if bucket >= positions {
                        bail!("relative position bucket {bucket} out of range");
                    }
                    let e = &dist.data[bucket * W2V_HEAD_DIM..(bucket + 1) * W2V_HEAD_DIM];
                    let mut rel = 0.0f32;
                    for d in 0..W2V_HEAD_DIM {
                        rel += q_row[d] * e[d];
                    }
                    *score = (acc + rel) * scale;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                let inv = 1.0 / sum;
                let dst = &mut y[i * W2V_HIDDEN + offset..i * W2V_HIDDEN + offset + W2V_HEAD_DIM];
                for (j, &weight) in scores.iter().enumerate() {
                    let weight = weight * inv;
                    if weight == 0.0 {
                        continue;
                    }
                    let v_row = &v[j * W2V_HIDDEN + offset..j * W2V_HIDDEN + offset + W2V_HEAD_DIM];
                    for d in 0..W2V_HEAD_DIM {
                        dst[d] += weight * v_row[d];
                    }
                }
            }
        }
        self.linear(&attn.out, &y, rows)
    }

    fn conv_module(&self, conv: &ConvModule, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let normed = self.layer_norm(&conv.ln, x, rows)?;
        // (rows, H) -> (H, rows)
        let mut ct = vec![0.0f32; rows * W2V_HIDDEN];
        for t in 0..rows {
            for c in 0..W2V_HIDDEN {
                ct[c * rows + t] = normed[t * W2V_HIDDEN + c];
            }
        }
        let pw1 = view_handle(&self.weights, &conv.pw1, "pointwise_conv1")?;
        let mut glu = vec![0.0f32; 2 * W2V_HIDDEN * rows];
        // 1x1 conv, weight (2H, H, 1)
        for o in 0..2 * W2V_HIDDEN {
            let w = &pw1.data[o * W2V_HIDDEN..(o + 1) * W2V_HIDDEN];
            let dst = &mut glu[o * rows..(o + 1) * rows];
            for c in 0..W2V_HIDDEN {
                let weight = w[c];
                if weight == 0.0 {
                    continue;
                }
                let src = &ct[c * rows..(c + 1) * rows];
                for t in 0..rows {
                    dst[t] += weight * src[t];
                }
            }
        }
        // GLU(dim=1): a * sigmoid(b)
        let mut gated = vec![0.0f32; W2V_HIDDEN * rows];
        let (a, b) = glu.split_at(W2V_HIDDEN * rows);
        for c in 0..W2V_HIDDEN {
            let a = &a[c * rows..(c + 1) * rows];
            let b = &b[c * rows..(c + 1) * rows];
            let dst = &mut gated[c * rows..(c + 1) * rows];
            for t in 0..rows {
                dst[t] = a[t] * (1.0 / (1.0 + (-b[t]).exp()));
            }
        }
        // depthwise conv, left pad 30, kernel 31, groups H
        let dw = view_handle(&self.weights, &conv.depthwise, "depthwise_conv")?;
        let mut dw_out = vec![0.0f32; W2V_HIDDEN * rows];
        for c in 0..W2V_HIDDEN {
            let kernel = &dw.data[c * W2V_DEPTHWISE_KERNEL..(c + 1) * W2V_DEPTHWISE_KERNEL];
            let src = &gated[c * rows..(c + 1) * rows];
            let dst = &mut dw_out[c * rows..(c + 1) * rows];
            for t in 0..rows {
                let mut acc = 0.0f32;
                for (k, &w) in kernel.iter().enumerate() {
                    let pos = t as isize + k as isize - (W2V_DEPTHWISE_KERNEL as isize - 1);
                    if pos >= 0 && (pos as usize) < rows {
                        acc += w * src[pos as usize];
                    }
                }
                dst[t] = acc;
            }
        }
        // depthwise LayerNorm over the feature axis: transpose, LN, swish
        let mut transposed = vec![0.0f32; rows * W2V_HIDDEN];
        for c in 0..W2V_HIDDEN {
            for t in 0..rows {
                transposed[t * W2V_HIDDEN + c] = dw_out[c * rows + t];
            }
        }
        let mut normed = vec![0.0f32; transposed.len()];
        let w = view_handle(&self.weights, &conv.dw_ln.w, "depthwise_layer_norm")?;
        let b = view_handle(&self.weights, &conv.dw_ln.b, "depthwise_layer_norm")?;
        cpu_ops::layer_norm(
            &transposed,
            Some(w.data),
            Some(b.data),
            &mut normed,
            rows,
            W2V_HIDDEN,
            LN_EPS,
        );
        cpu_ops::silu_inplace(&mut normed);
        // back to (H, rows), then pointwise_conv2
        let mut back = vec![0.0f32; rows * W2V_HIDDEN];
        for c in 0..W2V_HIDDEN {
            for t in 0..rows {
                back[c * rows + t] = normed[t * W2V_HIDDEN + c];
            }
        }
        let pw2 = view_handle(&self.weights, &conv.pw2, "pointwise_conv2")?;
        let mut out = vec![0.0f32; W2V_HIDDEN * rows];
        for o in 0..W2V_HIDDEN {
            let w = &pw2.data[o * W2V_HIDDEN..(o + 1) * W2V_HIDDEN];
            let dst = &mut out[o * rows..(o + 1) * rows];
            for c in 0..W2V_HIDDEN {
                let weight = w[c];
                if weight == 0.0 {
                    continue;
                }
                let src = &back[c * rows..(c + 1) * rows];
                for t in 0..rows {
                    dst[t] += weight * src[t];
                }
            }
        }
        // (H, rows) -> (rows, H)
        let mut out_t = vec![0.0f32; rows * W2V_HIDDEN];
        for c in 0..W2V_HIDDEN {
            for t in 0..rows {
                out_t[t * W2V_HIDDEN + c] = out[c * rows + t];
            }
        }
        Ok(out_t)
    }
}

impl W2vBert {
    /// Feature pairs `(T, 160)` -> normalised semantic features `(T, 1024)`.
    pub fn forward(&self, features: &[f32], rows: usize) -> Result<Vec<f32>> {
        if features.len() != rows * 160 {
            bail!("w2v: {} values for {rows} x 160", features.len());
        }
        let w = view_handle(&self.weights, &self.proj_w, "projection.weight")?;
        let b = view_handle(&self.weights, &self.proj_b, "projection.bias")?;
        let ln_w = view_handle(&self.weights, &self.proj_ln.w, "projection ln")?;
        let ln_b = view_handle(&self.weights, &self.proj_ln.b, "projection ln")?;
        let mut normed = vec![0.0f32; features.len()];
        cpu_ops::layer_norm(
            features,
            Some(ln_w.data),
            Some(ln_b.data),
            &mut normed,
            rows,
            160,
            LN_EPS,
        );
        let mut hidden = vec![0.0f32; rows * W2V_HIDDEN];
        cpu_ops::linear(
            &normed,
            w.data,
            Some(b.data),
            &mut hidden,
            rows,
            W2V_HIDDEN,
            160,
            false,
        );

        for layer in &self.layers {
            hidden = self.conformer(layer, &hidden, rows)?;
        }
        for row in 0..rows {
            for d in 0..W2V_HIDDEN {
                let value = hidden[row * W2V_HIDDEN + d];
                hidden[row * W2V_HIDDEN + d] = (value - self.mean[d]) * self.inv_std[d];
            }
        }
        Ok(hidden)
    }
}
