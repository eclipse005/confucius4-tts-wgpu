//! CPU reference execution for parity checks. Model loading stays in the parent module.
use super::*;

struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

struct KvCache {
    layers: Vec<LayerCache>,
}

impl KvCache {
    fn new(layers: usize) -> Self {
        Self {
            layers: (0..layers)
                .map(|_| LayerCache {
                    k: Vec::new(),
                    v: Vec::new(),
                })
                .collect(),
        }
    }
}

impl T2s {
    fn layer_norm_handle(
        &self,
        w: &Handle,
        b: &Handle,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let w = self.view(w, "layer norm weight")?;
        let b = self.view(b, "layer norm bias")?;
        let mut y = vec![0.0f32; rows * T2S_DIM];
        cpu_ops::layer_norm(
            x,
            Some(w.data),
            Some(b.data),
            &mut y,
            rows,
            T2S_DIM,
            NORM_EPS,
        );
        Ok(y)
    }

    fn linear_transposed(
        &self,
        w: &Handle,
        b: &Handle,
        x: &[f32],
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let w = self.view(w, "linear weight")?;
        let b = self.view(b, "linear bias")?;
        let mut y = vec![0.0f32; rows * n];
        cpu_ops::linear(x, w.data, Some(b.data), &mut y, rows, n, k, true);
        Ok(y)
    }
}

impl T2s {
    fn attention_cached(
        &self,
        qkv: &[f32],
        keys: &[f32],
        values: &[f32],
        rows: usize,
        base: usize,
    ) -> Result<Vec<f32>> {
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let mut out = vec![0.0f32; rows * T2S_DIM];
        let mut scores: Vec<f32> = Vec::new();
        for r in 0..rows {
            let klen = base + r + 1;
            let qrow = &qkv[r * 3 * T2S_DIM..(r + 1) * 3 * T2S_DIM];
            for head in 0..T2S_HEADS {
                let hoff = head * HEAD_DIM;
                let q = &qrow[hoff..hoff + HEAD_DIM];
                scores.clear();
                scores.reserve(klen);
                for j in 0..klen {
                    let krow = &keys[j * T2S_DIM + hoff..j * T2S_DIM + hoff + HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
                        dot += q[d] * krow[d];
                    }
                    scores.push(dot * scale);
                }
                let mut max = scores[0];
                for &v in scores.iter().skip(1) {
                    if v > max {
                        max = v;
                    }
                }
                let mut sum = 0.0f32;
                for v in scores.iter_mut() {
                    let e = (*v - max).exp();
                    *v = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                let outrow = &mut out[r * T2S_DIM + hoff..r * T2S_DIM + hoff + HEAD_DIM];
                outrow.fill(0.0);
                for j in 0..klen {
                    let p = scores[j] * inv;
                    let vrow = &values[j * T2S_DIM + hoff..j * T2S_DIM + hoff + HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        outrow[d] += p * vrow[d];
                    }
                }
            }
        }
        Ok(out)
    }

    fn forward_with_cache(
        &self,
        cache: &mut KvCache,
        embeds: &[f32],
        rows: usize,
        mut capture: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        if rows == 0 {
            bail!("t2s transformer: zero rows");
        }
        if embeds.len() != rows * T2S_DIM {
            bail!(
                "t2s transformer: embeds {} values for {rows}x{T2S_DIM}",
                embeds.len()
            );
        }
        if cache.layers.len() != self.layers.len() {
            bail!("t2s transformer: cache has wrong layer count");
        }
        let base = cache.layers[0].k.len() / T2S_DIM;
        for lc in &cache.layers {
            if lc.k.len() != base * T2S_DIM || lc.v.len() != base * T2S_DIM {
                bail!("t2s transformer: inconsistent KV cache lengths");
            }
        }
        let mut x = embeds.to_vec();
        for (li, layer) in self.layers.iter().enumerate() {
            let n1 = self.layer_norm_handle(&layer.ln1_w, &layer.ln1_b, &x, rows)?;
            let qkv = self.linear_transposed(
                &layer.c_attn_w,
                &layer.c_attn_b,
                &n1,
                rows,
                3 * T2S_DIM,
                T2S_DIM,
            )?;
            {
                let lc = &mut cache.layers[li];
                lc.k.resize((base + rows) * T2S_DIM, 0.0);
                lc.v.resize((base + rows) * T2S_DIM, 0.0);
                for r in 0..rows {
                    let src = &qkv[r * 3 * T2S_DIM..(r + 1) * 3 * T2S_DIM];
                    let dst = (base + r) * T2S_DIM;
                    lc.k[dst..dst + T2S_DIM].copy_from_slice(&src[T2S_DIM..2 * T2S_DIM]);
                    lc.v[dst..dst + T2S_DIM].copy_from_slice(&src[2 * T2S_DIM..3 * T2S_DIM]);
                }
            }
            let attn = {
                let lc = &cache.layers[li];
                self.attention_cached(&qkv, &lc.k, &lc.v, rows, base)?
            };
            let mut proj = self.linear_transposed(
                &layer.c_proj_w,
                &layer.c_proj_b,
                &attn,
                rows,
                T2S_DIM,
                T2S_DIM,
            )?;
            add_into(&mut proj, &x);
            x = proj;

            let n2 = self.layer_norm_handle(&layer.ln2_w, &layer.ln2_b, &x, rows)?;
            let mut fc =
                self.linear_transposed(&layer.c_fc_w, &layer.c_fc_b, &n2, rows, FF_DIM, T2S_DIM)?;
            cpu_ops::gelu_tanh_inplace(&mut fc);
            let mut mlp = self.linear_transposed(
                &layer.mlp_proj_w,
                &layer.mlp_proj_b,
                &fc,
                rows,
                T2S_DIM,
                FF_DIM,
            )?;
            add_into(&mut mlp, &x);
            x = mlp;
            if let Some(caps) = capture.as_deref_mut() {
                caps.push(x.clone());
            }
        }
        self.layer_norm_handle(&self.lnf_w, &self.lnf_b, &x, rows)
    }

    /// Full causal GPT2 pass (with `transformer.ln_f`), no cache.
    pub fn transformer(&self, embeds: &[f32], rows: usize) -> Result<Vec<f32>> {
        let mut cache = KvCache::new(self.layers.len());
        self.forward_with_cache(&mut cache, embeds, rows, None)
    }

    /// Full causal pass plus the output of every GPT2 block (before `ln_f`).
    pub fn transformer_with_layers(
        &self,
        embeds: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut cache = KvCache::new(self.layers.len());
        let mut layers = Vec::with_capacity(self.layers.len());
        let hidden = self.forward_with_cache(&mut cache, embeds, rows, Some(&mut layers))?;
        Ok((hidden, layers))
    }

    /// `semantic_head(final_norm(hidden))`.
    pub fn logits(&self, hidden: &[f32], rows: usize) -> Result<Vec<f32>> {
        if hidden.len() != rows * T2S_DIM {
            bail!(
                "t2s logits: hidden {} values for {rows}x{T2S_DIM}",
                hidden.len()
            );
        }
        let n1 = self.layer_norm_handle(&self.final_norm_w, &self.final_norm_b, hidden, rows)?;
        let w = self.view(&self.head_w, "semantic head weight")?;
        let b = self.view(&self.head_b, "semantic head bias")?;
        let mut out = vec![0.0f32; rows * T2S_SEM_VOCAB];
        cpu_ops::linear(
            &n1,
            w.data,
            Some(b.data),
            &mut out,
            rows,
            T2S_SEM_VOCAB,
            T2S_DIM,
            false,
        );
        Ok(out)
    }

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut best_val = row[0];
        for (i, &v) in row.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best = i;
            }
        }
        best as u32
    }

    /// Cached greedy decode matching the reference's `generate(do_sample=False,
    /// num_beams=1, max_length=...)`. Returns codes without BOS/EOS and,
    /// optionally, the `[BOS, codes[..-1]]` hidden latent for S2A.
    ///
    /// EOS stops decoding and is excluded from `codes`; latent rows equal the
    /// returned code count. If `max_length` is reached without EOS and
    /// `return_latent` is true, this mirrors the reference's
    /// `semantic_codes[:, 1:-1]` and latent `[:, :-2]`: the final generated
    /// token and its corresponding latent row are dropped. With
    /// `return_latent=false`, reaching `max_length` keeps all generated codes.
    pub fn generate_greedy(
        &self,
        ids: &[u32],
        semantic: &[f32],
        frames: usize,
        max_length: usize,
        return_latent: bool,
    ) -> Result<Generated> {
        if ids.is_empty() {
            bail!("t2s generate: empty text ids");
        }
        let start_rows = 1 + ids.len() + 1; // condition + text + semantic BOS
        if max_length <= start_rows {
            bail!("t2s generate: max_length {max_length} must exceed start length {start_rows}");
        }
        let max_new = max_length - start_rows;
        let cond = self.speaker_encoder(semantic, frames)?;
        let text = self.text_embedding(ids)?;
        let bos = self.semantic_embedding(&[T2S_BOS])?;
        let mut embeds = Vec::with_capacity(start_rows * T2S_DIM);
        embeds.extend_from_slice(&cond);
        embeds.extend_from_slice(&text);
        embeds.extend_from_slice(&bos);
        let mut cache = KvCache::new(self.layers.len());
        let prefill = self.forward_with_cache(&mut cache, &embeds, start_rows, None)?;
        let mut hidden = prefill[(start_rows - 1) * T2S_DIM..].to_vec();

        let mut codes: Vec<u32> = Vec::new();
        let mut latent: Option<Vec<f32>> = if return_latent {
            Some(Vec::new())
        } else {
            None
        };
        let mut ended_eos = false;
        for step in 0..max_new {
            let logits = self.logits(&hidden, 1)?;
            let token = Self::argmax(&logits);
            if token == T2S_EOS {
                ended_eos = true;
                break;
            }
            codes.push(token);
            if let Some(lat) = latent.as_mut() {
                lat.extend_from_slice(&hidden);
            }
            if codes.len() == max_new {
                break;
            }
            let position = step + 1;
            let token_emb = self.semantic_token_embedding(token, position)?;
            let next = self.forward_with_cache(&mut cache, &token_emb, 1, None)?;
            hidden.clear();
            hidden.extend_from_slice(&next);
        }
        if return_latent && !ended_eos {
            codes.pop();
            if let Some(lat) = latent.as_mut() {
                let keep = lat.len().saturating_sub(T2S_DIM);
                lat.truncate(keep);
            }
        }
        Ok(Generated { codes, latent })
    }
}
