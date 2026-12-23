//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

use crate::cpu_ops::{self, Conv1d};

impl Conv {
    fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        let p = Conv1d::new(
            self.cin,
            self.cout,
            self.ks,
            self.dilation,
            1,
            (self.ks * self.dilation - self.dilation) / 2,
            t_in,
        );
        assert_eq!(p.t_out, t_in, "BigVGAN conv must preserve the time axis");
        let mut y = vec![0.0f32; self.cout * t_in];
        cpu_ops::conv1d(x, &self.w, Some(&self.b), &mut y, &p);
        y
    }
}

impl TransposedConv {
    fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        let pad = (self.ks - self.stride) / 2;
        let t_out = (t_in - 1) * self.stride + self.ks - 2 * pad;
        let mut y = vec![0.0f32; self.cout * t_out];
        cpu_ops::conv_transpose1d(
            x,
            &self.w,
            Some(&self.b),
            &mut y,
            self.cin,
            self.cout,
            self.ks,
            self.stride,
            pad,
            t_in,
        );
        y
    }
}

impl Activation1d {
    fn forward(&self, x: &[f32], channels: usize, t_in: usize, logscale: bool) -> Vec<f32> {
        let mut up = vec![0.0f32; channels * 2 * t_in];
        cpu_ops::upsample2(x, &self.up_filter, &mut up, channels, t_in);
        cpu_ops::snake_beta(
            &mut up,
            &self.alpha,
            self.beta.as_deref(),
            channels,
            2 * t_in,
            logscale,
        );
        let mut down = vec![0.0f32; channels * t_in];
        cpu_ops::downsample2(&up, &self.down_filter, &mut down, channels, 2 * t_in);
        down
    }
}

impl AmpBlock {
    fn forward(&self, x: &[f32], channels: usize, t: usize, logscale: bool) -> Vec<f32> {
        let mut cur = x.to_vec();
        for (i, (c1, c2)) in self.convs1.iter().zip(&self.convs2).enumerate() {
            let xt = self.acts[2 * i].forward(&cur, channels, t, logscale);
            let xt = c1.forward(&xt, t);
            let xt = self.acts[2 * i + 1].forward(&xt, channels, t, logscale);
            let mut xt = c2.forward(&xt, t);
            cpu_ops::add_into(&mut xt, &cur);
            cur = xt;
        }
        cur
    }
}

impl BigVgan {
    /// `forward`: `(n_mels, frames)` mel -> waveform samples.
    pub fn forward(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        self.forward_traced(mel, frames, |_, _, _, _| {})
    }

    /// Same graph, calling `trace(name, data, channels, frames)` after each
    /// stage so the parity tests can bisect a mismatch.
    pub fn forward_traced<F>(&self, mel: &[f32], frames: usize, mut trace: F) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], usize, usize),
    {
        let bands = self.cfg.num_mels;
        if mel.len() != bands * frames {
            bail!("BigVGAN: {} mel values for {bands} x {frames}", mel.len());
        }
        let logscale = self.logscale();
        let mut x = self.conv_pre.forward(mel, frames);
        trace("bg_conv_pre", &x, self.conv_pre.cout, frames);

        let kernels = self.cfg.resblock_kernel_sizes.len();
        let mut t = frames;
        for i in 0..self.ups.len() {
            x = self.ups[i].forward(&x, t);
            t *= self.ups[i].stride;
            trace(&format!("bg_up{i}"), &x, self.ups[i].cout, t);

            let channels = self.ups[i].cout;
            let mut acc: Option<Vec<f32>> = None;
            for j in 0..kernels {
                let block = &self.resblocks[i * kernels + j];
                let y = block.forward(&x, channels, t, logscale);
                match &mut acc {
                    None => acc = Some(y),
                    Some(sum) => cpu_ops::add_into(sum, &y),
                }
            }
            let mut sum = acc.context("BigVGAN: no resblocks")?;
            let inv = 1.0 / kernels as f32;
            for value in sum.iter_mut() {
                *value *= inv;
            }
            trace(&format!("bg_res{i}"), &sum, channels, t);
            x = sum;
        }

        let channels = self.ups.last().map_or(0, |u| u.cout);
        x = self.activation_post.forward(&x, channels, t, logscale);
        trace("bg_post_act", &x, channels, t);
        x = self.conv_post.forward(&x, t);
        trace("bg_conv_post", &x, 1, t);
        if self.cfg.use_tanh_at_final {
            for value in x.iter_mut() {
                *value = value.tanh();
            }
        } else {
            cpu_ops::clamp(&mut x, -1.0, 1.0);
        }
        trace("bg_wav", &x, 1, t);
        Ok(x)
    }
}
