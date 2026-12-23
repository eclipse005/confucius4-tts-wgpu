//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

use crate::cpu_ops;

impl S2a {
    fn linear(&self, l: &Lin, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let w = view(&self.weights, &l.w, "linear weight")?;
        let b = match &l.b {
            Some(b) => Some(view(&self.weights, &b, "linear bias")?),
            None => None,
        };
        let mut y = vec![0.0f32; rows * l.rows];
        cpu_ops::linear(
            x,
            w.data,
            b.as_ref().map(|b| b.data),
            &mut y,
            rows,
            l.rows,
            l.cols,
            false,
        );
        Ok(y)
    }

    fn conv_forward(&self, c: &Conv1dW, x: &[f32], t_in: usize) -> Result<Vec<f32>> {
        let p = cpu_ops::Conv1d::new(
            c.cin,
            c.cout,
            c.ks,
            c.dilation,
            1,
            (c.ks * c.dilation - c.dilation) / 2,
            t_in,
        );
        let mut y = vec![0.0f32; c.cout * p.t_out];
        cpu_ops::conv1d(x, &c.w, c.b.as_deref(), &mut y, &p);
        Ok(y)
    }

    /// `SemanticTokenEmbedding` + `encoder_proj` + `length_regulator`.
    pub fn condition(&self, codes: &[u32], latent: &[f32]) -> Result<(Vec<f32>, usize)> {
        let rows = codes.len();
        if latent.len() != rows * S2A_LM_LATENT {
            bail!("s2a: latent is {} values for {rows} rows", latent.len());
        }
        let table = view(&self.weights, &self.embed, "semantic embedding")?;
        let mut sem = vec![0.0f32; rows * S2A_CODEBOOK_DIM];
        for (i, &code) in codes.iter().enumerate() {
            if code as usize >= S2A_CODEBOOK {
                bail!("s2a: semantic code {code} outside the {S2A_CODEBOOK}-row table");
            }
            sem[i * S2A_CODEBOOK_DIM..(i + 1) * S2A_CODEBOOK_DIM].copy_from_slice(
                &table.data
                    [code as usize * S2A_CODEBOOK_DIM..(code as usize + 1) * S2A_CODEBOOK_DIM],
            );
        }
        let sem = self.linear(&self.out_project, &sem, rows)?;
        // concat(latent, sem)
        let mut joined = vec![0.0f32; rows * (S2A_LM_LATENT + S2A_SEM_EMBED)];
        for i in 0..rows {
            joined[i * 2304..i * 2304 + S2A_LM_LATENT]
                .copy_from_slice(&latent[i * S2A_LM_LATENT..(i + 1) * S2A_LM_LATENT]);
            joined[i * 2304 + S2A_LM_LATENT..(i + 1) * 2304]
                .copy_from_slice(&sem[i * S2A_SEM_EMBED..(i + 1) * S2A_SEM_EMBED]);
        }
        let text_cond = self.linear(&self.encoder_proj, &joined, rows)?;
        Ok((text_cond, rows))
    }

    /// `InterpolateRegulator`: nearest upsample to `target_len`, then the conv
    /// stack with GroupNorm(1) and Mish.
    pub fn length_regulate(
        &self,
        text_cond: &[f32],
        rows: usize,
        target_len: usize,
    ) -> Result<Vec<f32>> {
        let projected = self.linear(&self.content_in_proj, text_cond, rows)?;
        // (rows, C) -> (C, rows) for interpolation
        let mut x = vec![0.0f32; 512 * target_len];
        let scale = rows as f64 / target_len as f64;
        for c in 0..512 {
            for t in 0..target_len {
                let src = ((t as f64) * scale).floor() as usize;
                x[c * target_len + t] = projected[src.min(rows - 1) * 512 + c];
            }
        }
        let mut t = target_len;
        for (i, conv) in self.lr_convs.iter().enumerate() {
            let y = self.conv_forward(conv, &x, t)?;
            let (w, b) = &self.lr_norms[i];
            let w = view(&self.weights, w, "group norm")?;
            let b = view(&self.weights, b, "group norm")?;
            let mut normed = vec![0.0f32; y.len()];
            cpu_ops::group_norm(&y, w.data, b.data, &mut normed, 512, t, 1, 1e-5);
            cpu_ops::mish_inplace(&mut normed);
            x = normed;
        }
        let y = self.conv_forward(&self.lr_out, &x, t)?;
        t = 0;
        // (C, T) -> (T, C)
        let mut out = vec![0.0f32; y.len()];
        for c in 0..512 {
            for i in 0..target_len {
                out[i * 512 + c] = y[c * target_len + i];
            }
        }
        let _ = t;
        Ok(out)
    }

    /// One `TimestepEmbedding`: sinusoid(256) -> Linear -> SiLU -> Linear.
    fn timestep(&self, first: &Lin, second: &Lin, t: f32) -> Result<Vec<f32>> {
        let half = 128usize;
        let mut emb = vec![0.0f32; 256];
        let log_step = 10000f64.ln() / half as f64;
        for i in 0..half {
            let freq = (-(i as f64) * log_step).exp();
            let angle = 1000.0 * t as f64 * freq;
            emb[i] = angle.cos() as f32;
            emb[i + half] = angle.sin() as f32;
        }
        let mut h = self.linear(first, &emb, 1)?;
        cpu_ops::silu_inplace(&mut h);
        self.linear(second, &h, 1)
    }

    fn adaptive_norm(
        &self,
        norm_w: &Handle,
        modulation: &Lin,
        x: &[f32],
        rows: usize,
        cond: &[f32],
    ) -> Result<Vec<f32>> {
        let w = view(&self.weights, norm_w, "rms weight")?;
        let mut normed = vec![0.0f32; x.len()];
        cpu_ops::rms_norm(x, w.data, &mut normed, rows, 512, RMS_EPS);
        let mod_out = self.linear(modulation, cond, 1)?;
        for row in 0..rows {
            for d in 0..512 {
                normed[row * 512 + d] = normed[row * 512 + d] * mod_out[d] + mod_out[512 + d];
            }
        }
        Ok(normed)
    }

    fn attention_block(&self, block: &DitBlock, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let wqkv = view(&self.weights, &block.wqkv.w, "wqkv")?;
        if wqkv.shape != [3 * 512, 512] {
            bail!("wqkv shape {:?}", wqkv.shape);
        }
        let mut qkv = vec![0.0f32; rows * 3 * 512];
        cpu_ops::linear(x, wqkv.data, None, &mut qkv, rows, 3 * 512, 512, false);
        let wo = view(&self.weights, &block.wo.w, "wo")?;

        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut merged = vec![0.0f32; rows * 512];
        let mut scores = vec![0.0f32; rows];
        for head in 0..S2A_DIT_HEADS {
            // q/k/v for this head, RoPE applied to q and k.
            let mut q = vec![0.0f32; rows * HEAD_DIM];
            let mut k = vec![0.0f32; rows * HEAD_DIM];
            let mut v = vec![0.0f32; rows * HEAD_DIM];
            for row in 0..rows {
                let base = row * 3 * 512 + head * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    q[row * HEAD_DIM + d] = qkv[base + d];
                    k[row * HEAD_DIM + d] = qkv[base + 512 + d];
                    v[row * HEAD_DIM + d] = qkv[base + 1024 + d];
                }
            }
            for row in 0..rows {
                let cos_sin = &self.dit.freqs[row * HEAD_DIM..(row + 1) * HEAD_DIM];
                for i in 0..HEAD_DIM / 2 {
                    let (c, s) = (cos_sin[2 * i], cos_sin[2 * i + 1]);
                    let x0 = q[row * HEAD_DIM + 2 * i];
                    let x1 = q[row * HEAD_DIM + 2 * i + 1];
                    q[row * HEAD_DIM + 2 * i] = x0 * c - x1 * s;
                    q[row * HEAD_DIM + 2 * i + 1] = x1 * c + x0 * s;
                    let x0 = k[row * HEAD_DIM + 2 * i];
                    let x1 = k[row * HEAD_DIM + 2 * i + 1];
                    k[row * HEAD_DIM + 2 * i] = x0 * c - x1 * s;
                    k[row * HEAD_DIM + 2 * i + 1] = x1 * c + x0 * s;
                }
            }
            for i in 0..rows {
                let q_row = &q[i * HEAD_DIM..(i + 1) * HEAD_DIM];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k_row = &k[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    let mut acc = 0.0f32;
                    for d in 0..HEAD_DIM {
                        acc += q_row[d] * k_row[d];
                    }
                    *score = acc * scale;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                let inv = 1.0 / sum;
                let dst = &mut merged[i * 512 + head * HEAD_DIM..i * 512 + (head + 1) * HEAD_DIM];
                for (j, &weight) in scores.iter().enumerate() {
                    let weight = weight * inv;
                    if weight == 0.0 {
                        continue;
                    }
                    let v_row = &v[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        dst[d] += weight * v_row[d];
                    }
                }
            }
        }
        let mut out = vec![0.0f32; rows * 512];
        cpu_ops::linear(&merged, wo.data, None, &mut out, rows, 512, 512, false);
        Ok(out)
    }

    fn feed_forward(&self, block: &DitBlock, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let w1 = view(&self.weights, &block.w1.w, "w1")?;
        let w3 = view(&self.weights, &block.w3.w, "w3")?;
        let w2 = view(&self.weights, &block.w2.w, "w2")?;
        let mut gate = vec![0.0f32; rows * S2A_DIT_FF];
        let mut up = vec![0.0f32; rows * S2A_DIT_FF];
        cpu_ops::linear(x, w1.data, None, &mut gate, rows, S2A_DIT_FF, 512, false);
        cpu_ops::linear(x, w3.data, None, &mut up, rows, S2A_DIT_FF, 512, false);
        cpu_ops::silu_inplace(&mut gate);
        for (g, u) in gate.iter_mut().zip(&up) {
            *g *= u;
        }
        let mut out = vec![0.0f32; rows * 512];
        cpu_ops::linear(&gate, w2.data, None, &mut out, rows, 512, S2A_DIT_FF, false);
        Ok(out)
    }

    /// The WaveNet final head: `x (512, T)`, `mask (T)`, `g = t2 (512)`.
    fn wavenet(&self, x: &[f32], rows: usize, g: &[f32]) -> Result<Vec<f32>> {
        let cond = self.conv_forward(&self.dit.wavenet.cond_layer, g, 1)?;
        // cond is (8192, 1); each layer takes its slice
        let mut cur = x.to_vec();
        let mut output = vec![0.0f32; rows * S2A_WN_HIDDEN];
        for i in 0..S2A_WN_LAYERS {
            let x_in = self.conv_forward(&self.dit.wavenet.in_layers[i], &cur, rows)?;
            let offset = i * 2 * S2A_WN_HIDDEN;
            let mut acts = vec![0.0f32; rows * S2A_WN_HIDDEN];
            for c in 0..S2A_WN_HIDDEN {
                let t_act = &x_in[c * rows..(c + 1) * rows];
                let s_act = &x_in[(S2A_WN_HIDDEN + c) * rows..(S2A_WN_HIDDEN + c + 1) * rows];
                let gate = cond[(offset + S2A_WN_HIDDEN + c)..(offset + S2A_WN_HIDDEN + c + 1)][0];
                let bias = cond[offset + c];
                let dst = &mut acts[c * rows..(c + 1) * rows];
                for t in 0..rows {
                    let tanh = (t_act[t] + bias).tanh();
                    let sig = 1.0 / (1.0 + (-(s_act[t] + gate)).exp());
                    dst[t] = tanh * sig;
                }
            }
            let rs = self.conv_forward(&self.dit.wavenet.res_skip[i], &acts, rows)?;
            if i < S2A_WN_LAYERS - 1 {
                let (res, skip) = rs.split_at(S2A_WN_HIDDEN * rows);
                for (value, &r) in cur.iter_mut().zip(res) {
                    *value += r;
                }
                cpu_ops::add_into(&mut output, skip);
            } else {
                cpu_ops::add_into(&mut output, &rs);
            }
        }
        Ok(output)
    }

    /// One DiT forward: `x (80,T)` mel, `cond (80,T)` prompt, `mu (T,512)`,
    /// `spks (192,1)` broadcast, timestep `t`.
    #[allow(clippy::too_many_arguments)]
    fn dit_forward(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.dit_forward_traced(x, cond, mu, spks, t, rows, &mut |_, _, _| {})
    }

    /// Same graph with a stage callback, for bisecting against the reference.
    #[allow(clippy::too_many_arguments)]
    pub fn dit_forward_traced(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
        trace: &mut dyn FnMut(&str, &[f32], usize),
    ) -> Result<Vec<f32>> {
        let dit = &self.dit;
        if rows > dit.max_len {
            bail!(
                "s2a: {rows} frames exceed the rotary table ({})",
                dit.max_len
            );
        }
        let t1 = self.timestep(&dit.t0, &dit.t_embedder_out, t)?;
        let mu_proj = self.linear(&dit.mu_projection, mu, rows)?;
        // cat[x, cond, mu_proj, spks] -> proj
        let mut joined = vec![0.0f32; rows * 864];
        for row in 0..rows {
            let dst = &mut joined[row * 864..(row + 1) * 864];
            for c in 0..MEL_DIM {
                dst[c] = x[c * rows + row];
                dst[MEL_DIM + c] = cond[c * rows + row];
            }
            dst[2 * MEL_DIM..2 * MEL_DIM + 512]
                .copy_from_slice(&mu_proj[row * 512..(row + 1) * 512]);
            dst[2 * MEL_DIM + 512..].copy_from_slice(spks);
        }
        let mut h = self.linear(&dit.proj, &joined, rows)?;
        trace("t_input_embed", &h, rows);

        let emit: Vec<usize> = (0..S2A_DIT_DEPTH)
            .filter(|i| *i < S2A_DIT_DEPTH / 2)
            .collect();
        let receive: Vec<usize> = (0..S2A_DIT_DEPTH)
            .filter(|i| *i > S2A_DIT_DEPTH / 2)
            .collect();
        let mut skip_stack: Vec<Vec<f32>> = Vec::new();
        for (idx, block) in dit.blocks.iter().enumerate() {
            let skip_in = if receive.contains(&idx) && !skip_stack.is_empty() {
                skip_stack.pop()
            } else {
                None
            };
            if let Some(skip) = skip_in {
                let lin = block
                    .skip_in
                    .as_ref()
                    .context("DiT skip_in_linear missing")?;
                let mut cat = vec![0.0f32; rows * 1024];
                for row in 0..rows {
                    cat[row * 1024..row * 1024 + 512]
                        .copy_from_slice(&h[row * 512..(row + 1) * 512]);
                    cat[row * 1024 + 512..(row + 1) * 1024]
                        .copy_from_slice(&skip[row * 512..(row + 1) * 512]);
                }
                h = self.linear(lin, &cat, rows)?;
            }
            let normed = self.adaptive_norm(
                &block.attention_norm.0,
                &block.attention_norm.1,
                &h,
                rows,
                &t1,
            )?;
            let attn = self.attention_block(block, &normed, rows)?;
            cpu_ops::add_into(&mut h, &attn);
            let normed = self.adaptive_norm(&block.ffn_norm.0, &block.ffn_norm.1, &h, rows, &t1)?;
            let ff = self.feed_forward(block, &normed, rows)?;
            cpu_ops::add_into(&mut h, &ff);
            if emit.contains(&idx) {
                skip_stack.push(h.clone());
            }
            trace(&format!("t_block{idx}"), &h, rows);
        }
        let mut x_res = self.adaptive_norm(
            &dit.transformer_norm.0,
            &dit.transformer_norm.1,
            &h,
            rows,
            &t1,
        )?;
        trace("t_norm", &x_res, rows);
        // long skip: cat[x_res, x] with x in (T, 80)
        let mut cat = vec![0.0f32; rows * 592];
        for row in 0..rows {
            cat[row * 592..row * 592 + 512].copy_from_slice(&x_res[row * 512..(row + 1) * 512]);
            for c in 0..MEL_DIM {
                cat[row * 592 + 512 + c] = x[c * rows + row];
            }
        }
        x_res = self.linear(&dit.skip_linear, &cat, rows)?;
        trace("t_skip", &x_res, rows);

        let conv1 = self.linear(&dit.conv1, &x_res, rows)?;
        trace("t_conv1", &conv1, rows);
        // (T,512) -> (512,T)
        let mut ct = vec![0.0f32; rows * 512];
        for row in 0..rows {
            for c in 0..512 {
                ct[c * rows + row] = conv1[row * 512 + c];
            }
        }
        let t2 = self.timestep(&dit.t2, &dit.t_embedder2_out, t)?;
        let wn = self.wavenet(&ct, rows, &t2)?;
        trace("t_wavenet", &wn, rows);
        // back to (T,512) + res_projection(x_res)
        let res = self.linear(&dit.res_projection, &x_res, rows)?;
        trace("t_res", &res, rows);
        let mut out = vec![0.0f32; rows * 512];
        for row in 0..rows {
            for c in 0..512 {
                out[row * 512 + c] = wn[c * rows + row] + res[row * 512 + c];
            }
        }
        // final layer: LN (no affine, eps 1e-6) * (1+scale) + shift, then linear
        // adaLN_modulation = Sequential(SiLU, Linear)
        let mut t1_act = t1.clone();
        cpu_ops::silu_inplace(&mut t1_act);
        let ada = self.linear(&dit.final_ada, &t1_act, 1)?;
        let mut normed = vec![0.0f32; out.len()];
        cpu_ops::layer_norm(&out, None, None, &mut normed, rows, 512, 1e-6);
        for row in 0..rows {
            for c in 0..512 {
                // FinalLayer: shift, scale = chunk(2), so shift is the first half.
                normed[row * 512 + c] = normed[row * 512 + c] * (1.0 + ada[512 + c]) + ada[c];
            }
        }
        let projected = self.linear(&dit.final_linear, &normed, rows)?;
        trace("t_final", &projected, rows);
        let mut ct = vec![0.0f32; rows * 512];
        for row in 0..rows {
            for c in 0..512 {
                ct[c * rows + row] = projected[row * 512 + c];
            }
        }
        let out = self.conv_forward(&dit.conv2, &ct, rows)?;
        trace("t_conv2", &out, rows);
        Ok(out)
    }

    /// The Euler solve, matching `ConditionalCFM.solve_euler` with CFG.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler(
        &self,
        z: &[f32],
        mu: &[f32],
        prompt: &[f32],
        spks: &[f32],
        prompt_len: usize,
        rows: usize,
        n_timesteps: usize,
        cfg_rate: f32,
    ) -> Result<Vec<f32>> {
        if z.len() != MEL_DIM * rows {
            bail!("s2a: noise is {} values for {MEL_DIM} x {rows}", z.len());
        }
        let mut x = z.to_vec();
        let zero_mu = vec![0.0f32; rows * 512];
        let zero_spk = vec![0.0f32; S2A_SPK_DIM];
        // `prompt` is (mel, prompt_len) but `prompt_x` is (mel, rows), so the
        // prompt frames are copied column by column rather than as one block.
        let mut prompt_x = vec![0.0f32; MEL_DIM * rows];
        for c in 0..MEL_DIM {
            for t in 0..prompt_len {
                prompt_x[c * rows + t] = prompt[c * prompt_len + t];
            }
        }
        // x[..., :prompt_len] = 0
        for c in 0..MEL_DIM {
            for t in 0..prompt_len {
                x[c * rows + t] = 0.0;
            }
        }
        let n = n_timesteps + 1;
        let t_at = |i: usize| i as f32 / (n - 1) as f32;
        let mut t = t_at(0);
        let mut dt = t_at(1) - t_at(0);
        for step in 1..n {
            let a = self.dit_forward(&x, &prompt_x, mu, spks, t, rows)?;
            let dphi = if cfg_rate > 0.0 {
                let b = self.dit_forward(
                    &x,
                    &vec![0.0f32; MEL_DIM * rows],
                    &zero_mu,
                    &zero_spk,
                    t,
                    rows,
                )?;
                let mut d = vec![0.0f32; a.len()];
                for i in 0..a.len() {
                    d[i] = (1.0 + cfg_rate) * a[i] - cfg_rate * b[i];
                }
                d
            } else {
                a
            };
            for (value, &d) in x.iter_mut().zip(&dphi) {
                *value += dt * d;
            }
            t += dt;
            if step < n - 1 {
                dt = t_at(step + 1) - t;
            }
            for c in 0..MEL_DIM {
                for i in 0..prompt_len {
                    x[c * rows + i] = 0.0;
                }
            }
        }
        Ok(x)
    }

    /// The conditioning tensor `mu = [prompt_cond (T_ref) ; length_regulated text]`.
    pub fn build_mu(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_frames: usize,
        target_len: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let (text_cond, rows) = self.condition(codes, latent)?;
        let cond_target = self.length_regulate(&text_cond, rows, target_len)?;
        let rows_total = prompt_frames + target_len;
        let mut mu = vec![0.0f32; rows_total * 512];
        for t in 0..prompt_frames {
            mu[t * 512..(t + 1) * 512].copy_from_slice(&self.prompt_cond);
        }
        mu[prompt_frames * 512..].copy_from_slice(&cond_target);
        Ok((mu, rows_total))
    }

    /// One traced velocity-field evaluation (stage dumps vs the reference).
    #[allow(clippy::too_many_arguments)]
    pub fn velocity_traced(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
        trace: &mut dyn FnMut(&str, &[f32], usize),
    ) -> Result<Vec<f32>> {
        self.dit_forward_traced(x, cond, mu, spks, t, rows, trace)
    }

    /// One velocity-field evaluation, for parity tests that bisect the ODE.
    pub fn velocity(
        &self,
        x: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t: f32,
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.dit_forward(x, cond, mu, spks, t, rows)
    }

    /// Full inference: semantic codes + latents + prompt mel + style -> mel.
    #[allow(clippy::too_many_arguments)]
    pub fn inference(
        &self,
        codes: &[u32],
        latent: &[f32],
        prompt_mel: &[f32],
        prompt_frames: usize,
        spk: &[f32],
        target_len: usize,
        z: &[f32],
        n_timesteps: usize,
        cfg_rate: f32,
    ) -> Result<Vec<f32>> {
        let (mu, rows_total) = self.build_mu(codes, latent, prompt_frames, target_len)?;
        let mel = self.solve_euler(
            z,
            &mu,
            prompt_mel,
            spk,
            prompt_frames,
            rows_total,
            n_timesteps,
            cfg_rate,
        )?;
        // Drop the prompt region: (80, target_len)
        let mut out = vec![0.0f32; MEL_DIM * target_len];
        for c in 0..MEL_DIM {
            out[c * target_len..(c + 1) * target_len]
                .copy_from_slice(&mel[c * rows_total + prompt_frames..c * rows_total + rows_total]);
        }
        Ok(out)
    }

    /// The reference's initial noise draw shape: `(80, prompt + target)`.
    pub fn noise_samples(prompt_frames: usize, target_len: usize) -> usize {
        MEL_DIM * (prompt_frames + target_len)
    }
}
