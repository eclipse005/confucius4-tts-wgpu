//! Wav2Vec2-BERT semantic conditioning: the reference's `_extract_semantic`.
//!
//! `facebook/w2v-bert-2.0` is a 24-layer Conformer, but the reference only reads
//! `hidden_states[17]`, i.e. the output of layer 16 — 17 of the 24 layers are
//! loaded and run. The graph follows `modeling_wav2vec2_bert.py` exactly:
//!
//! ```text
//! LN(160) -> Linear(160,1024) -> 17 x Conformer -> (x - mean) / std
//! ```
//!
//! and each Conformer layer is
//! `FFN1(0.5) -> Attention(relative_key, left 64 / right 8) -> Conv -> FFN2(0.5) -> LN`.
//!
//! `relative_key` attention adds `q_l · E[clamp(r - l, -64, 8) + 64]` to every
//! score, which is what the port computes directly (no shift trick needed).

mod reference;

use anyhow::{bail, Context, Result};

use crate::weights::{Handle, View, Weights};

pub const W2V_HIDDEN: usize = 1024;
pub const W2V_HEADS: usize = 16;
pub const W2V_HEAD_DIM: usize = W2V_HIDDEN / W2V_HEADS;
pub const W2V_FFN: usize = 4096;
pub const W2V_LAYERS_USED: usize = 17;
pub const W2V_DEPTHWISE_KERNEL: usize = 31;
pub const W2V_LEFT: i64 = 64;
pub const W2V_RIGHT: i64 = 8;
const LN_EPS: f32 = 1e-5;

/// One affine layer, resolved from the checkpoint but not copied.
struct Lin {
    w: Handle,
    b: Handle,
    rows: usize,
    cols: usize,
}

struct Norm {
    w: Handle,
    b: Handle,
}

struct FeedForward {
    inter_w: Lin,
    out_w: Lin,
}

struct Attention {
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    dist: Handle,
}

struct ConvModule {
    ln: Norm,
    pw1: Handle, // (2H, H, 1)
    depthwise: Handle, // (H, 1, 31)
    dw_ln: Norm,
    pw2: Handle, // (H, H, 1)
}

struct Layer {
    ffn1_ln: Norm,
    ffn1: FeedForward,
    attn_ln: Norm,
    attn: Attention,
    conv: ConvModule,
    ffn2_ln: Norm,
    ffn2: FeedForward,
    final_ln: Norm,
}

/// The semantic encoder, with the statistical normalisation folded in at the
/// end (`(x - mean) / sqrt(var)` from `wav2vec2bert_stats.pt`).
pub struct W2vBert {
    weights: Weights,
    proj_ln: Norm,
    proj_w: Handle, // (1024, 160)
    proj_b: Handle,
    layers: Vec<Layer>,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
}

fn lin(weights: &Weights, prefix: &str, rows: usize, cols: usize) -> Result<Lin> {
    let w = weights.handle(&format!("{prefix}.weight"))?;
    let shape = w.shape().to_vec();
    if shape != [rows, cols] {
        bail!("{prefix}.weight is {shape:?}, expected [{rows}, {cols}]");
    }
    Ok(Lin {
        w,
        b: weights.handle(&format!("{prefix}.bias"))?,
        rows,
        cols,
    })
}

fn norm(weights: &Weights, prefix: &str, dim: usize) -> Result<Norm> {
    let w = weights.handle(&format!("{prefix}.weight"))?;
    if w.shape() != [dim] {
        bail!("{prefix}.weight is {:?}, expected [{dim}]", w.shape());
    }
    Ok(Norm {
        w,
        b: weights.handle(&format!("{prefix}.bias"))?,
    })
}

fn view_handle<'a>(weights: &'a Weights, handle: &Handle, what: &str) -> Result<View<'a>> {
    weights.view(handle).with_context(|| what.to_string())
}

impl W2vBert {
    pub fn load(path: &std::path::Path, stats_path: &std::path::Path) -> Result<Self> {
        let weights = Weights::open(path)?;
        let proj_ln = norm(&weights, "feature_projection.layer_norm", 160)?;
        let proj_w = weights.handle("feature_projection.projection.weight")?;
        let proj_b = weights.handle("feature_projection.projection.bias")?;
        if proj_w.shape() != [W2V_HIDDEN, 160] {
            bail!("feature_projection.projection.weight is {:?}", proj_w.shape());
        }

        let mut layers = Vec::with_capacity(W2V_LAYERS_USED);
        for i in 0..W2V_LAYERS_USED {
            let p = format!("encoder.layers.{i}");
            let attn = Attention {
                q: lin(&weights, &format!("{p}.self_attn.linear_q"), W2V_HIDDEN, W2V_HIDDEN)?,
                k: lin(&weights, &format!("{p}.self_attn.linear_k"), W2V_HIDDEN, W2V_HIDDEN)?,
                v: lin(&weights, &format!("{p}.self_attn.linear_v"), W2V_HIDDEN, W2V_HIDDEN)?,
                out: lin(&weights, &format!("{p}.self_attn.linear_out"), W2V_HIDDEN, W2V_HIDDEN)?,
                dist: weights.handle(&format!("{p}.self_attn.distance_embedding.weight"))?,
            };
            layers.push(Layer {
                ffn1_ln: norm(&weights, &format!("{p}.ffn1_layer_norm"), W2V_HIDDEN)?,
                ffn1: FeedForward {
                    inter_w: lin(&weights, &format!("{p}.ffn1.intermediate_dense"), W2V_FFN, W2V_HIDDEN)?,
                    out_w: lin(&weights, &format!("{p}.ffn1.output_dense"), W2V_HIDDEN, W2V_FFN)?,
                },
                attn_ln: norm(&weights, &format!("{p}.self_attn_layer_norm"), W2V_HIDDEN)?,
                attn,
                conv: ConvModule {
                    ln: norm(&weights, &format!("{p}.conv_module.layer_norm"), W2V_HIDDEN)?,
                    pw1: weights.handle(&format!("{p}.conv_module.pointwise_conv1.weight"))?,
                    depthwise: weights.handle(&format!("{p}.conv_module.depthwise_conv.weight"))?,
                    dw_ln: norm(&weights, &format!("{p}.conv_module.depthwise_layer_norm"), W2V_HIDDEN)?,
                    pw2: weights.handle(&format!("{p}.conv_module.pointwise_conv2.weight"))?,
                },
                ffn2_ln: norm(&weights, &format!("{p}.ffn2_layer_norm"), W2V_HIDDEN)?,
                ffn2: FeedForward {
                    inter_w: lin(&weights, &format!("{p}.ffn2.intermediate_dense"), W2V_FFN, W2V_HIDDEN)?,
                    out_w: lin(&weights, &format!("{p}.ffn2.output_dense"), W2V_HIDDEN, W2V_FFN)?,
                },
                final_ln: norm(&weights, &format!("{p}.final_layer_norm"), W2V_HIDDEN)?,
            });
        }

        let stats = crate::pt::load_stats(stats_path)?;
        let mean = stats.get("mean").context("w2v stats lack mean")?.clone();
        let var = stats.get("var").context("w2v stats lack var")?;
        if mean.len() != W2V_HIDDEN || var.len() != W2V_HIDDEN {
            bail!("w2v stats are not {W2V_HIDDEN}-dimensional");
        }
        let inv_std = var.iter().map(|v| 1.0 / v.sqrt()).collect();
        Ok(Self {
            weights,
            proj_ln,
            proj_w,
            proj_b,
            layers,
            mean,
            inv_std,
        })
    }

    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    pub(crate) fn normalization(&self) -> (&[f32], &[f32]) {
        (&self.mean, &self.inv_std)
    }
}
