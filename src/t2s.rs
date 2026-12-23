//! T2S: text + semantic prompt conditioning -> semantic tokens and latent.
//!
//! The graph is the reference's `Text2Semantic`:
//!
//! ```text
//! text ids -> text_projector (embed 4096 -> fc1 -> SiLU -> fc2) + text pos
//! semantic features -> Qwen3TTSSpeakerEncoder (ECAPA-TDNN) -> 1 condition token
//! semantic ids -> embedding 1280 + semantic pos
//! concat [condition, text, semantic] -> GPT2 (24 layers, causal) -> ln_f
//! -> final_norm -> semantic_head (8194) for teacher forcing / decode
//! ```
//!
//! GPT2 stores its Conv1D matrices transposed; [`cpu_ops::linear`] takes that
//! layout directly. Greedy decode uses a per-layer KV cache: the prefix is
//! prefilled once and each following token is one cached transformer step.
//! Hidden states saved during that decode are the S2A latent (`[BOS, codes]`
//! positions 0..N-1), so `return_latent` does not run the model twice.

mod reference;

use anyhow::{bail, Context, Result};
use std::path::Path;

use crate::audio;
use crate::config::{
    T2S_BOS, T2S_DIM, T2S_EOS, T2S_HEADS, T2S_LAYERS, T2S_MAX_SEM, T2S_MAX_TEXT, T2S_SEM_VOCAB,
    T2S_SPK_EMB, T2S_TEXT_EMB, T2S_TEXT_VOCAB,
};
use crate::cpu_ops::{self, Conv1d};
use crate::weights::{self, Handle, View, Weights};

const FF_DIM: usize = 5120;
const HEAD_DIM: usize = T2S_DIM / T2S_HEADS;
const NORM_EPS: f32 = 1e-5;

const SPK_IN: usize = T2S_SPK_EMB; // 1024 semantic feature dims
const SPK_CHANNELS: [usize; 5] = [512, 512, 512, 512, 1536];
const SPK_KERNELS: [usize; 5] = [5, 3, 3, 3, 1];
const SPK_DILATIONS: [usize; 5] = [1, 2, 3, 4, 1];
const SPK_SE: usize = 128;
const SPK_SCALE: usize = 8;
const ASP_EPS: f32 = 1e-12;

fn handle(weights: &Weights, name: &str, shape: &[usize]) -> Result<Handle> {
    let h = weights
        .handle(name)
        .with_context(|| format!("t2s: missing weight {name}"))?;
    if h.shape() != shape {
        bail!("t2s: {name} has shape {:?}, expected {shape:?}", h.shape());
    }
    Ok(h)
}

/// W8A8 T2S checkpoints pack the GPT block matrices into `__c4_w8a8.<name>.codes`
/// (i8) + `.scales` (f32). The CPU handles point at the packed code tensor so
/// `Weights::view` rejects them clearly; the GPU loader reads the raw tensors.
fn gpt_weight_handle(weights: &Weights, name: &str, shape: &[usize], packed: bool) -> Result<Handle> {
    if !packed {
        return handle(weights, name, shape);
    }
    weights
        .handle(&format!("__c4_w8a8.{name}.codes"))
        .with_context(|| format!("t2s: missing packed weight {name}"))
}

struct ConvSpec {
    w: Handle,
    b: Handle,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
}

fn conv_spec(
    weights: &Weights,
    prefix: &str,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
) -> Result<ConvSpec> {
    let w = handle(weights, &format!("{prefix}.weight"), &[cout, cin, ks])?;
    let b = handle(weights, &format!("{prefix}.bias"), &[cout])?;
    Ok(ConvSpec {
        w,
        b,
        cin,
        cout,
        ks,
        dilation,
    })
}

struct SeResBlock {
    tdnn1: ConvSpec,
    res2net: Vec<ConvSpec>,
    tdnn2: ConvSpec,
    se1: ConvSpec,
    se2: ConvSpec,
}

struct SpeakerEncoder {
    tdnn0: ConvSpec,
    blocks: Vec<SeResBlock>,
    mfa: ConvSpec,
    asp_tdnn: ConvSpec,
    asp_conv: ConvSpec,
    fc: ConvSpec,
}

impl SpeakerEncoder {
    fn load(weights: &Weights) -> Result<Self> {
        let tdnn0 = conv_spec(
            weights,
            "speaker_encoder.blocks.0.conv",
            SPK_IN,
            SPK_CHANNELS[0],
            SPK_KERNELS[0],
            SPK_DILATIONS[0],
        )?;
        let mut blocks = Vec::new();
        for i in 1..SPK_CHANNELS.len() - 1 {
            let cin = SPK_CHANNELS[i - 1];
            let cout = SPK_CHANNELS[i];
            let k = SPK_KERNELS[i];
            let d = SPK_DILATIONS[i];
            let tdnn1 = conv_spec(
                weights,
                &format!("speaker_encoder.blocks.{i}.tdnn1.conv"),
                cin,
                cout,
                1,
                1,
            )?;
            let mut res2net = Vec::with_capacity(SPK_SCALE - 1);
            let group = cout / SPK_SCALE;
            for b in 0..SPK_SCALE - 1 {
                res2net.push(conv_spec(
                    weights,
                    &format!("speaker_encoder.blocks.{i}.res2net_block.blocks.{b}.conv"),
                    group,
                    group,
                    k,
                    d,
                )?);
            }
            let tdnn2 = conv_spec(
                weights,
                &format!("speaker_encoder.blocks.{i}.tdnn2.conv"),
                cout,
                cout,
                1,
                1,
            )?;
            let se1 = conv_spec(
                weights,
                &format!("speaker_encoder.blocks.{i}.se_block.conv1"),
                cout,
                SPK_SE,
                1,
                1,
            )?;
            let se2 = conv_spec(
                weights,
                &format!("speaker_encoder.blocks.{i}.se_block.conv2"),
                SPK_SE,
                cout,
                1,
                1,
            )?;
            blocks.push(SeResBlock {
                tdnn1,
                res2net,
                tdnn2,
                se1,
                se2,
            });
        }
        let mfa_in: usize = SPK_CHANNELS[1..SPK_CHANNELS.len() - 1].iter().sum();
        let mfa = conv_spec(
            weights,
            "speaker_encoder.mfa.conv",
            mfa_in,
            SPK_CHANNELS[4],
            SPK_KERNELS[4],
            SPK_DILATIONS[4],
        )?;
        let attn_in = 3 * SPK_CHANNELS[4];
        let asp_tdnn = conv_spec(weights, "speaker_encoder.asp.tdnn.conv", attn_in, 128, 1, 1)?;
        let asp_conv = conv_spec(
            weights,
            "speaker_encoder.asp.conv",
            128,
            SPK_CHANNELS[4],
            1,
            1,
        )?;
        let fc = conv_spec(
            weights,
            "speaker_encoder.fc",
            2 * SPK_CHANNELS[4],
            T2S_DIM,
            1,
            1,
        )?;
        Ok(Self {
            tdnn0,
            blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
        })
    }
}

struct GptLayer {
    ln1_w: Handle,
    ln1_b: Handle,
    c_attn_w: Handle,
    c_attn_b: Handle,
    c_proj_w: Handle,
    c_proj_b: Handle,
    ln2_w: Handle,
    ln2_b: Handle,
    c_fc_w: Handle,
    c_fc_b: Handle,
    mlp_proj_w: Handle,
    mlp_proj_b: Handle,
}

/// Result of greedy decode. `latent` is `(codes.len(), 1280)` when requested.
pub struct Generated {
    pub codes: Vec<u32>,
    pub latent: Option<Vec<f32>>,
}

pub struct T2s {
    weights: Weights,
    text_embed_w: Handle,
    text_fc1_w: Handle,
    text_fc1_b: Handle,
    text_fc2_w: Handle,
    text_fc2_b: Handle,
    text_pos_w: Handle,
    sem_embed_w: Handle,
    sem_pos_w: Handle,
    speaker: SpeakerEncoder,
    layers: Vec<GptLayer>,
    lnf_w: Handle,
    lnf_b: Handle,
    final_norm_w: Handle,
    final_norm_b: Handle,
    head_w: Handle,
    head_b: Handle,
}

fn norm_handles(weights: &Weights, prefix: &str, dim: usize) -> Result<(Handle, Handle)> {
    let w = handle(weights, &format!("{prefix}.weight"), &[dim])?;
    let b = handle(weights, &format!("{prefix}.bias"), &[dim])?;
    Ok((w, b))
}

fn relu_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
}

fn sigmoid_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = 1.0 / (1.0 + (-*x).exp());
    }
}

fn add_into(y: &mut [f32], x: &[f32]) {
    for (a, &b) in y.iter_mut().zip(x) {
        *a += b;
    }
}

impl T2s {
    pub fn load(path: &Path) -> Result<Self> {
        let weights = Weights::open(path)?;
        let text_embed_w = handle(
            &weights,
            "text_projector.embed.weight",
            &[T2S_TEXT_VOCAB, T2S_TEXT_EMB],
        )?;
        let text_fc1_w = handle(
            &weights,
            "text_projector.text_projection_fc1.weight",
            &[T2S_TEXT_EMB, T2S_TEXT_EMB],
        )?;
        let text_fc1_b = handle(
            &weights,
            "text_projector.text_projection_fc1.bias",
            &[T2S_TEXT_EMB],
        )?;
        let text_fc2_w = handle(
            &weights,
            "text_projector.text_projection_fc2.weight",
            &[T2S_DIM, T2S_TEXT_EMB],
        )?;
        let text_fc2_b = handle(
            &weights,
            "text_projector.text_projection_fc2.bias",
            &[T2S_DIM],
        )?;
        let text_pos_w = handle(
            &weights,
            "text_position_embedding.embedding.weight",
            &[T2S_MAX_TEXT, T2S_DIM],
        )?;
        let sem_embed_w = handle(
            &weights,
            "semantic_embedding.weight",
            &[T2S_SEM_VOCAB, T2S_DIM],
        )?;
        let sem_pos_w = handle(
            &weights,
            "semantic_position_embedding.embedding.weight",
            &[T2S_MAX_SEM, T2S_DIM],
        )?;
        let speaker = SpeakerEncoder::load(&weights)?;
        let packed = weights.contains("__c4_w8a8.manifest");

        let mut layers = Vec::with_capacity(T2S_LAYERS);
        for i in 0..T2S_LAYERS {
            let p = format!("transformer.h.{i}");
            let (ln1_w, ln1_b) = norm_handles(&weights, &format!("{p}.ln_1"), T2S_DIM)?;
            let c_attn_w = gpt_weight_handle(
                &weights,
                &format!("{p}.attn.c_attn.weight"),
                &[T2S_DIM, 3 * T2S_DIM],
                packed,
            )?;
            let c_attn_b = handle(&weights, &format!("{p}.attn.c_attn.bias"), &[3 * T2S_DIM])?;
            let c_proj_w = gpt_weight_handle(
                &weights,
                &format!("{p}.attn.c_proj.weight"),
                &[T2S_DIM, T2S_DIM],
                packed,
            )?;
            let c_proj_b = handle(&weights, &format!("{p}.attn.c_proj.bias"), &[T2S_DIM])?;
            let (ln2_w, ln2_b) = norm_handles(&weights, &format!("{p}.ln_2"), T2S_DIM)?;
            let c_fc_w = gpt_weight_handle(
                &weights,
                &format!("{p}.mlp.c_fc.weight"),
                &[T2S_DIM, FF_DIM],
                packed,
            )?;
            let c_fc_b = handle(&weights, &format!("{p}.mlp.c_fc.bias"), &[FF_DIM])?;
            let mlp_proj_w = gpt_weight_handle(
                &weights,
                &format!("{p}.mlp.c_proj.weight"),
                &[FF_DIM, T2S_DIM],
                packed,
            )?;
            let mlp_proj_b = handle(&weights, &format!("{p}.mlp.c_proj.bias"), &[T2S_DIM])?;
            layers.push(GptLayer {
                ln1_w,
                ln1_b,
                c_attn_w,
                c_attn_b,
                c_proj_w,
                c_proj_b,
                ln2_w,
                ln2_b,
                c_fc_w,
                c_fc_b,
                mlp_proj_w,
                mlp_proj_b,
            });
        }
        let (lnf_w, lnf_b) = norm_handles(&weights, "transformer.ln_f", T2S_DIM)?;
        let (final_norm_w, final_norm_b) = norm_handles(&weights, "final_norm", T2S_DIM)?;
        let head_w = handle(&weights, "semantic_head.weight", &[T2S_SEM_VOCAB, T2S_DIM])?;
        let head_b = handle(&weights, "semantic_head.bias", &[T2S_SEM_VOCAB])?;
        Ok(Self {
            weights,
            text_embed_w,
            text_fc1_w,
            text_fc1_b,
            text_fc2_w,
            text_fc2_b,
            text_pos_w,
            sem_embed_w,
            sem_pos_w,
            speaker,
            layers,
            lnf_w,
            lnf_b,
            final_norm_w,
            final_norm_b,
            head_w,
            head_b,
        })
    }

    fn view<'a>(&'a self, h: &Handle, what: &str) -> Result<View<'a>> {
        self.weights.view(h).with_context(|| what.to_string())
    }

    /// The checkpoint handle map, for the GPU backend that reads the same weights.
    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    fn conv_same(&self, spec: &ConvSpec, x: &[f32], t: usize, relu: bool) -> Result<Vec<f32>> {
        if x.len() != spec.cin * t {
            bail!("t2s conv: input is {} values for {}x{t}", x.len(), spec.cin);
        }
        let w = self.view(&spec.w, "speaker conv weight")?;
        let b = self.view(&spec.b, "speaker conv bias")?;
        let total_pad = spec.dilation * (spec.ks - 1);
        let left = total_pad / 2;
        let right = total_pad - left;
        if left != right {
            bail!("t2s conv: asymmetric same padding {left}/{right}");
        }
        let mut y = vec![0.0f32; spec.cout * t];
        if left == 0 {
            let p = Conv1d::new(spec.cin, spec.cout, spec.ks, spec.dilation, 1, 0, t);
            cpu_ops::conv1d(x, w.data, Some(b.data), &mut y, &p);
        } else {
            let tp = t + left + right;
            let mut padded = vec![0.0f32; spec.cin * tp];
            for c in 0..spec.cin {
                let src = &x[c * t..(c + 1) * t];
                let padded_channel = audio::reflect_pad(src, left)?;
                padded[c * tp..(c + 1) * tp].copy_from_slice(&padded_channel);
            }
            let p = Conv1d::new(spec.cin, spec.cout, spec.ks, spec.dilation, 1, 0, tp);
            if p.t_out != t {
                bail!("t2s conv: padded output {} != {t}", p.t_out);
            }
            cpu_ops::conv1d(&padded, w.data, Some(b.data), &mut y, &p);
        }
        if relu {
            relu_inplace(&mut y);
        }
        Ok(y)
    }

    fn res2net(&self, blocks: &[ConvSpec], x: &[f32], frames: usize) -> Result<Vec<f32>> {
        let group = blocks[0].cin;
        let channels = group * SPK_SCALE;
        if x.len() != channels * frames {
            bail!(
                "t2s res2net: input has {} values, expected {channels}x{frames}",
                x.len()
            );
        }
        let mut out = vec![0.0f32; channels * frames];
        let mut prev: Option<Vec<f32>> = None;
        for i in 0..SPK_SCALE {
            let chunk = &x[i * group * frames..(i + 1) * group * frames];
            let part = if i == 0 {
                chunk.to_vec()
            } else if i == 1 {
                self.conv_same(&blocks[0], chunk, frames, true)?
            } else {
                let mut sum = vec![0.0f32; group * frames];
                let Some(previous) = prev.as_deref() else {
                    bail!("t2s res2net: missing previous output");
                };
                for (slot, (&a, &b)) in sum.iter_mut().zip(chunk.iter().zip(previous)) {
                    *slot = a + b;
                }
                self.conv_same(&blocks[i - 1], &sum, frames, true)?
            };
            out[i * group * frames..(i + 1) * group * frames].copy_from_slice(&part);
            prev = Some(part);
        }
        Ok(out)
    }

    fn attentive_stats(&self, x: &[f32], frames: usize) -> Result<Vec<f32>> {
        let channels = SPK_CHANNELS[4];
        if x.len() != channels * frames {
            bail!(
                "t2s asp: input has {} values, expected {channels}x{frames}",
                x.len()
            );
        }
        let inv_t = 1.0 / frames as f32;
        let mut mean = vec![0.0f32; channels];
        let mut std = vec![0.0f32; channels];
        for c in 0..channels {
            let row = &x[c * frames..(c + 1) * frames];
            let mut m = 0.0f32;
            for &v in row {
                m += v;
            }
            m *= inv_t;
            let mut var = 0.0f32;
            for &v in row {
                let d = v - m;
                var += d * d;
            }
            mean[c] = m;
            std[c] = (var * inv_t).max(ASP_EPS).sqrt();
        }
        let total = 3 * channels;
        let mut attn_input = vec![0.0f32; total * frames];
        for c in 0..channels {
            attn_input[c * frames..(c + 1) * frames]
                .copy_from_slice(&x[c * frames..(c + 1) * frames]);
            attn_input[(channels + c) * frames..(channels + c + 1) * frames].fill(mean[c]);
            attn_input[(2 * channels + c) * frames..(2 * channels + c + 1) * frames].fill(std[c]);
        }
        let mut att = self.conv_same(&self.speaker.asp_tdnn, &attn_input, frames, true)?;
        for v in att.iter_mut() {
            *v = v.tanh();
        }
        let mut logits = self.conv_same(&self.speaker.asp_conv, &att, frames, false)?;
        for c in 0..channels {
            let row = &mut logits[c * frames..(c + 1) * frames];
            let mut max = row[0];
            for &v in row.iter().skip(1) {
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                let e = (*v - max).exp();
                *v = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let mut wmean = vec![0.0f32; channels];
        let mut wstd = vec![0.0f32; channels];
        for c in 0..channels {
            let row = &x[c * frames..(c + 1) * frames];
            let w = &logits[c * frames..(c + 1) * frames];
            let mut m = 0.0f32;
            for t in 0..frames {
                m += w[t] * row[t];
            }
            let mut var = 0.0f32;
            for t in 0..frames {
                let d = row[t] - m;
                var += w[t] * d * d;
            }
            wmean[c] = m;
            wstd[c] = var.max(ASP_EPS).sqrt();
        }
        let mut pooled = vec![0.0f32; 2 * channels];
        pooled[..channels].copy_from_slice(&wmean);
        pooled[channels..].copy_from_slice(&wstd);
        Ok(pooled)
    }

    /// `Qwen3TTSSpeakerEncoder(semantic_features)` -> 1280 condition vector.
    pub fn speaker_encoder(&self, semantic: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames == 0 {
            bail!("t2s speaker encoder: zero frames");
        }
        if semantic.len() != frames * SPK_IN {
            bail!(
                "t2s speaker encoder: input {} values for {frames}x{SPK_IN}",
                semantic.len()
            );
        }
        let mut x = vec![0.0f32; SPK_IN * frames];
        for t in 0..frames {
            for c in 0..SPK_IN {
                x[c * frames + t] = semantic[t * SPK_IN + c];
            }
        }
        let mut h = self.conv_same(&self.speaker.tdnn0, &x, frames, true)?;
        let mut outputs: Vec<Vec<f32>> = Vec::with_capacity(self.speaker.blocks.len());
        for block in &self.speaker.blocks {
            let residual = h.clone();
            let mut t = self.conv_same(&block.tdnn1, &h, frames, true)?;
            t = self.res2net(&block.res2net, &t, frames)?;
            t = self.conv_same(&block.tdnn2, &t, frames, true)?;
            let channels = block.se1.cin;
            let mut mean = vec![0.0f32; channels];
            let inv_t = 1.0 / frames as f32;
            for c in 0..channels {
                let mut s = 0.0f32;
                for f in 0..frames {
                    s += t[c * frames + f];
                }
                mean[c] = s * inv_t;
            }
            let se1 = self.conv_same(&block.se1, &mean, 1, true)?;
            let mut se2 = self.conv_same(&block.se2, &se1, 1, false)?;
            sigmoid_inplace(&mut se2);
            for c in 0..channels {
                let g = se2[c];
                for f in 0..frames {
                    t[c * frames + f] *= g;
                }
            }
            add_into(&mut t, &residual);
            h = t;
            outputs.push(h.clone());
        }
        let group = SPK_CHANNELS[1];
        let mut cat = vec![0.0f32; outputs.len() * group * frames];
        for (i, out) in outputs.iter().enumerate() {
            let start = i * group * frames;
            cat[start..start + group * frames].copy_from_slice(out);
        }
        let mfa = self.conv_same(&self.speaker.mfa, &cat, frames, true)?;
        let pooled = self.attentive_stats(&mfa, frames)?;
        let mut cond = self.conv_same(&self.speaker.fc, &pooled, 1, false)?;
        cond.truncate(T2S_DIM);
        Ok(cond)
    }

    fn add_table_rows(
        &self,
        table: &Handle,
        rows: Vec<f32>,
        count: usize,
        what: &str,
    ) -> Result<Vec<f32>> {
        let table = self.view(table, what)?;
        let (table_rows, dim) = table.mat(what)?;
        if dim != T2S_DIM {
            bail!("{what}: row width {dim}, expected {T2S_DIM}");
        }
        if count > table_rows {
            bail!("{what}: {count} positions exceed table rows {table_rows}");
        }
        let mut out = rows;
        for r in 0..count {
            let src = &table.data[r * T2S_DIM..(r + 1) * T2S_DIM];
            add_into(&mut out[r * T2S_DIM..(r + 1) * T2S_DIM], src);
        }
        Ok(out)
    }

    /// `text_position_embedding(text_projector(text_ids))`.
    pub fn text_embedding(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let rows = ids.len();
        if rows == 0 {
            bail!("t2s text embedding: empty text");
        }
        let table = self.view(&self.text_embed_w, "text embedding table")?;
        let mut h = weights::embedding_rows(table, ids, "text embedding")?;
        let fc1_w = self.view(&self.text_fc1_w, "text fc1 weight")?;
        let fc1_b = self.view(&self.text_fc1_b, "text fc1 bias")?;
        let mut mid = vec![0.0f32; rows * T2S_TEXT_EMB];
        cpu_ops::linear(
            &h,
            fc1_w.data,
            Some(fc1_b.data),
            &mut mid,
            rows,
            T2S_TEXT_EMB,
            T2S_TEXT_EMB,
            false,
        );
        cpu_ops::silu_inplace(&mut mid);
        let fc2_w = self.view(&self.text_fc2_w, "text fc2 weight")?;
        let fc2_b = self.view(&self.text_fc2_b, "text fc2 bias")?;
        let mut out = vec![0.0f32; rows * T2S_DIM];
        cpu_ops::linear(
            &mid,
            fc2_w.data,
            Some(fc2_b.data),
            &mut out,
            rows,
            T2S_DIM,
            T2S_TEXT_EMB,
            false,
        );
        h.clear();
        self.add_table_rows(&self.text_pos_w, out, rows, "text position embedding")
    }

    /// Semantic embedding + learned position (positions always start at 0).
    pub fn semantic_embedding(&self, codes: &[u32]) -> Result<Vec<f32>> {
        if codes.is_empty() {
            return Ok(Vec::new());
        }
        let table = self.view(&self.sem_embed_w, "semantic embedding table")?;
        let emb = weights::embedding_rows(table, codes, "semantic embedding")?;
        self.add_table_rows(
            &self.sem_pos_w,
            emb,
            codes.len(),
            "semantic position embedding",
        )
    }

    /// Embedding row + learned position for one semantic token (host lookup).
    pub fn semantic_token_embedding(&self, token: u32, position: usize) -> Result<Vec<f32>> {
        let table = self.view(&self.sem_embed_w, "semantic embedding table")?;
        let mut emb = weights::embedding_rows(table, &[token], "semantic embedding")?;
        let pos = self.view(&self.sem_pos_w, "semantic position embedding")?;
        let (pos_rows, dim) = pos.mat("semantic position embedding")?;
        if dim != T2S_DIM || position >= pos_rows {
            bail!("semantic position {position} outside {pos_rows} rows (dim {dim})");
        }
        let src = &pos.data[position * T2S_DIM..(position + 1) * T2S_DIM];
        for (slot, &v) in emb.iter_mut().zip(src) {
            *slot += v;
        }
        Ok(emb)
    }

    /// `[condition(1), text, semantic]` embeddings (all float rows).
    pub fn prepare_embeds(
        &self,
        ids: &[u32],
        codes: &[u32],
        semantic: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>> {
        let cond = self.speaker_encoder(semantic, frames)?;
        let text = self.text_embedding(ids)?;
        let sem = self.semantic_embedding(codes)?;
        let rows = 1 + ids.len() + codes.len();
        let mut out = Vec::with_capacity(rows * T2S_DIM);
        out.extend_from_slice(&cond);
        out.extend_from_slice(&text);
        out.extend_from_slice(&sem);
        if out.len() != rows * T2S_DIM {
            bail!(
                "t2s prepare_embeds: assembled {} values, expected {rows}x{T2S_DIM}",
                out.len()
            );
        }
        Ok(out)
    }
}
