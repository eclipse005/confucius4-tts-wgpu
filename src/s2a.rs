//! S2A: semantic tokens + LLM latents -> 80-band mel, by conditional flow
//! matching (`MaskedDiffWithXvec` + `ConditionalCFM` + `DiT` + WaveNet head).
//!
//! Graph (all tensors are `(time, channels)` unless a conv is involved):
//!
//! ```text
//! codes -> embedding(8) -> out_project -> concat(latent 1280) -> encoder_proj(512)
//!       -> nearest upsample to ceil(1.72 * semantic) -> 4 x (conv3/GN/Mish) -> conv1
//!       -> [prompt_cond (T_ref) ; cond (T_tgt)] = mu
//!       -> 25 Euler steps of DiT(x, cond=prompt_x, mu, t, spks)
//! ```
//!
//! The ODE is deterministic given the initial noise, so the parity test replays
//! the noise the reference captured (`s2a_z.npy`).

mod reference;

use anyhow::{bail, Context, Result};

use crate::weights::{self, Handle, View, Weights};
use crate::{
    config::{S2A_CODEBOOK, S2A_CODEBOOK_DIM, S2A_DIT_DEPTH, S2A_DIT_FF, S2A_DIT_HEADS,
             S2A_DIT_HIDDEN, S2A_LM_LATENT, S2A_SEM_EMBED, S2A_SEM_OUT, S2A_SPK_DIM,
             S2A_WN_HIDDEN, S2A_WN_KERNEL, S2A_WN_LAYERS},
};

const MEL_DIM: usize = 80;
const HEAD_DIM: usize = S2A_DIT_HIDDEN / S2A_DIT_HEADS; // 64
const RMS_EPS: f32 = 1e-5;

pub(crate) struct Lin {
    /// FP32 `[rows, cols]` weight handle, or the packed W8 `codes` handle.
    pub(crate) w: Handle,
    /// Packed W8 per-(tile, group, column) scales (absent on FP32 checkpoints).
    pub(crate) scales: Option<Handle>,
    pub(crate) b: Option<Handle>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

pub(crate) struct Conv1dW {
    /// Owned: the WaveNet convolutions are weight-normed, so their effective
    /// weight is computed once at load time (417 MB of checkpoint, ~100 MB of
    /// folded heads). Empty for packed W8 convolutions.
    pub(crate) w: Vec<f32>,
    /// Packed W8 time-major conv weights (`__c4_w8a8.<prefix>.weight.codes`,
    /// shape `[ks, tiles, ng, 16, 16, 4]`) and per-`(ks, tile, group, column)`
    /// scales (`[ks, tiles, ng, 16]`). Absent on FP32 checkpoints.
    pub(crate) codes: Option<Handle>,
    pub(crate) scales: Option<Handle>,
    pub(crate) b: Option<Vec<f32>>,
    pub(crate) cout: usize,
    pub(crate) cin: usize,
    pub(crate) ks: usize,
    pub(crate) dilation: usize,
}

/// WaveNet head (dilated convs, gated activations, residual + skip).
pub(crate) struct Wn {
    pub(crate) in_layers: Vec<Conv1dW>,
    pub(crate) res_skip: Vec<Conv1dW>,
    pub(crate) cond_layer: Conv1dW,
}

pub(crate) struct DitBlock {
    pub(crate) wqkv: Lin,
    pub(crate) wo: Lin,
    pub(crate) w1: Lin,
    pub(crate) w3: Lin,
    pub(crate) w2: Lin,
    pub(crate) attention_norm: (Handle, Lin), // (rms weight, modulation)
    pub(crate) ffn_norm: (Handle, Lin),
    pub(crate) skip_in: Option<Lin>, // (dim*2 -> dim), always present in the reference
}

pub(crate) struct DiT {
    pub(crate) mu_projection: Lin,
    pub(crate) proj: Lin,
    pub(crate) t0: Lin,
    pub(crate) t2: Lin,
    pub(crate) t_embedder_out: Lin,
    pub(crate) t_embedder2_out: Lin,
    pub(crate) blocks: Vec<DitBlock>,
    pub(crate) transformer_norm: (Handle, Lin),
    pub(crate) skip_linear: Lin,
    pub(crate) conv1: Lin,
    pub(crate) wavenet: Wn,
    pub(crate) final_linear: Lin,
    pub(crate) final_ada: Lin,
    pub(crate) res_projection: Lin,
    pub(crate) conv2: Conv1dW,
    pub(crate) freqs: Vec<f32>, // (max_len, HEAD_DIM), cos/sin interleaved as [cos, sin] pairs
    pub(crate) max_len: usize,
}

pub struct S2a {
    pub(crate) weights: Weights,
    pub(crate) embed: Handle,      // (8192, 8)
    pub(crate) out_project: Lin,   // 8 -> 1024 (Conv1d 1x1)
    pub(crate) encoder_proj: Lin,  // 2304 -> 1024
    pub(crate) content_in_proj: Lin, // 1024 -> 512
    pub(crate) lr_convs: Vec<Conv1dW>, // 4 x conv3x3 512 -> 512
    pub(crate) lr_norms: Vec<(Handle, Handle)>, // 4 x GroupNorm(1 group) weight/bias
    pub(crate) lr_out: Conv1dW,    // 1x1 512 -> 512
    pub(crate) prompt_cond: Vec<f32>,
    pub(crate) dit: DiT,
}

fn lin(weights: &Weights, prefix: &str, rows: usize, cols: usize, bias: bool) -> Result<Lin> {
    let b = if bias {
        Some(weights.handle(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    // Packed W8 checkpoints replace `.weight` with `__c4_w8a8.*.codes` (int8,
    // [tiles, ng, 16, 16, 4]) and `.scales` (f32, [tiles, ng, 16]).
    let packed_codes = format!("__c4_w8a8.{prefix}.weight.codes");
    if weights.contains(&packed_codes) {
        let w = weights.handle(&packed_codes)?;
        let scales = weights.handle(&format!("__c4_w8a8.{prefix}.weight.scales"))?;
        let tiles = rows.div_ceil(16);
        let ng = cols.div_ceil(64);
        let want_codes = [tiles, ng, 16, 16, 4];
        let want_scales = [tiles, ng, 16];
        if w.shape() != want_codes {
            bail!(
                "{packed_codes} is {:?}, expected {want_codes:?}",
                w.shape()
            );
        }
        if scales.shape() != want_scales {
            bail!(
                "{prefix}.weight packed scales are {:?}, expected {want_scales:?}",
                scales.shape()
            );
        }
        return Ok(Lin {
            w,
            scales: Some(scales),
            b,
            rows,
            cols,
        });
    }
    let w = weights.handle(&format!("{prefix}.weight"))?;
    // A 1x1 convolution stores the same matrix with a trailing unit dimension
    // (`Conv1d` in `SemanticTokenEmbedding.out_project`), so both shapes are
    // accepted here.
    let shape = w.shape();
    let ok = shape == [rows, cols] || shape == [rows, cols, 1];
    if !ok {
        bail!("{prefix}.weight is {shape:?}, expected [{rows}, {cols}]");
    }
    Ok(Lin {
        w,
        scales: None,
        b,
        rows,
        cols,
    })
}

fn conv1d(
    weights: &Weights,
    prefix: &str,
    cout: usize,
    cin: usize,
    ks: usize,
    dilation: usize,
    weight_norm: bool,
    bias: bool,
) -> Result<Conv1dW> {
    let b = if bias {
        let view = weights.require(&format!("{prefix}.bias"))?;
        if view.data.len() != cout {
            bail!("{prefix}.bias has {} values, expected {cout}", view.data.len());
        }
        Some(view.data.to_vec())
    } else {
        None
    };
    // Packed W8 checkpoints replace `weight_g`/`weight_v` with folded int8
    // codes in the kernel's `[ks, cin, cout]` tap layout plus scales.
    let packed_codes = format!("__c4_w8a8.{prefix}.weight.codes");
    if weights.contains(&packed_codes) {
        if !weight_norm {
            bail!("{prefix}: unexpected packed W8 weights for an un-normalized convolution");
        }
        let codes = weights.handle(&packed_codes)?;
        let scales = weights.handle(&format!("__c4_w8a8.{prefix}.weight.scales"))?;
        let tiles = cout.div_ceil(16);
        let ng = cin.div_ceil(64);
        let want_codes = [ks, tiles, ng, 16, 16, 4];
        let want_scales = [ks, tiles, ng, 16];
        if codes.shape() != want_codes {
            bail!("{packed_codes} is {:?}, expected {want_codes:?}", codes.shape());
        }
        if scales.shape() != want_scales {
            bail!(
                "{prefix}.weight packed scales are {:?}, expected {want_scales:?}",
                scales.shape()
            );
        }
        return Ok(Conv1dW {
            w: Vec::new(),
            codes: Some(codes),
            scales: Some(scales),
            b,
            cout,
            cin,
            ks,
            dilation,
        });
    }
    let w = if weight_norm {
        let v = weights.require(&format!("{prefix}.weight_v"))?;
        let g = weights.require(&format!("{prefix}.weight_g"))?;
        weights::fold_weight_norm(g.data, v, prefix)?
    } else {
        weights.require(&format!("{prefix}.weight"))?.data.to_vec()
    };
    if w.len() != cout * cin * ks {
        bail!("{prefix}: folded weight has {} values, expected {cout}x{cin}x{ks}", w.len());
    }
    Ok(Conv1dW {
        w,
        codes: None,
        scales: None,
        b,
        cout,
        cin,
        ks,
        dilation,
    })
}

fn view<'a>(weights: &'a Weights, handle: &Handle, what: &str) -> Result<View<'a>> {
    weights.view(handle).with_context(|| what.to_string())
}

fn precompute_freqs(max_len: usize) -> Vec<f32> {
    let half = HEAD_DIM / 2;
    let mut table = vec![0.0f32; max_len * HEAD_DIM];
    for t in 0..max_len {
        for i in 0..half {
            let exponent = (2 * i) as f64 / HEAD_DIM as f64;
            let freq = 1.0 / 10000f64.powf(exponent);
            let angle = t as f64 * freq;
            table[t * HEAD_DIM + 2 * i] = angle.cos() as f32;
            table[t * HEAD_DIM + 2 * i + 1] = angle.sin() as f32;
        }
    }
    table
}

#[derive(serde::Deserialize)]
struct W8Manifest {
    format: String,
    version: u32,
    layout: String,
    matrices: usize,
    #[serde(default)]
    convs: Vec<String>,
}

const W8_MANIFEST: &str = "__c4_w8a8.manifest";
const W8_FORMAT: &str = "confucius4-s2a-w8a8";
const W8_LAYOUT: &str = "n16-k64-j16-c16-i8le";
const W8_DENSE_MATRICES: usize = S2A_DIT_DEPTH * 6 + 8;
const W8_CONV_MATRICES: usize = S2A_WN_LAYERS * 2;
const W8_VERSION: u32 = 2;

/// Validate the packed-W8 manifest when the checkpoint carries one. An FP32
/// torch checkpoint has no manifest and is accepted unchanged.
fn check_w8_manifest(weights: &Weights) -> Result<()> {
    if !weights.contains(W8_MANIFEST) {
        if weights.contains("__c4_w8a8.encoder_proj.weight.codes") {
            bail!("s2a: packed W8 tensors present without {W8_MANIFEST}");
        }
        return Ok(());
    }
    let (bytes, dtype) = weights.raw_bytes(W8_MANIFEST)?;
    if dtype != weights::SafeDtype::U8 {
        bail!("s2a: {W8_MANIFEST} must be u8, got {dtype:?}");
    }
    let m: W8Manifest =
        serde_json::from_slice(bytes).context("s2a: invalid W8 manifest JSON")?;
    if m.format != W8_FORMAT
        || m.version != W8_VERSION
        || m.layout != W8_LAYOUT
        || m.matrices != W8_DENSE_MATRICES
        || m.convs.len() != W8_CONV_MATRICES
    {
        bail!(
            "s2a: unsupported W8 manifest format={} version={} layout={} matrices={} convs={}",
            m.format,
            m.version,
            m.layout,
            m.matrices,
            m.convs.len()
        );
    }
    Ok(())
}

impl S2a {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let weights = Weights::open(path)?;
        check_w8_manifest(&weights)?;
        let embed = weights.handle("input_embedding.embedding.weight")?;
        let out_project = lin(&weights, "input_embedding.out_project", S2A_SEM_OUT, S2A_CODEBOOK_DIM, true)?;
        let encoder_proj = lin(
            &weights,
            "encoder_proj",
            S2A_SEM_OUT,
            S2A_LM_LATENT + S2A_SEM_EMBED,
            true,
        )?;
        let content_in_proj = lin(&weights, "length_regulator.content_in_proj", 512, 1024, true)?;
        let mut lr_convs = Vec::new();
        for i in 0..4 {
            lr_convs.push(conv1d(
                &weights,
                &format!("length_regulator.model.{}", i * 3),
                512,
                512,
                3,
                1,
                false,
                true,
            )?);
        }
        let mut lr_norms = Vec::new();
        for i in 0..4 {
            lr_norms.push((
                weights.handle(&format!("length_regulator.model.{}.weight", i * 3 + 1))?,
                weights.handle(&format!("length_regulator.model.{}.bias", i * 3 + 1))?,
            ));
        }
        let lr_out = conv1d(&weights, "length_regulator.model.12", 512, 512, 1, 1, false, true)?;
        let prompt_cond = weights.require("prompt_cond")?.data.to_vec();

        // ---- DiT ----
        let p = "decoder.estimator";
        let mu_projection = lin(&weights, &format!("{p}.input_embed.mu_projection"), 512, 512, true)?;
        let proj = lin(&weights, &format!("{p}.input_embed.proj"), 512, 864, true)?;
        let t0 = lin(&weights, &format!("{p}.t_embedder.time_mlp.0"), 512, 256, true)?;
        let t_embedder_out = lin(&weights, &format!("{p}.t_embedder.time_mlp.2"), 512, 512, true)?;
        let t2 = lin(&weights, &format!("{p}.t_embedder2.time_mlp.0"), 512, 256, true)?;
        let t_embedder2_out = lin(&weights, &format!("{p}.t_embedder2.time_mlp.2"), 512, 512, true)?;
        let mut blocks = Vec::new();
        for i in 0..S2A_DIT_DEPTH {
            let b = format!("{p}.transformer_blocks.{i}");
            blocks.push(DitBlock {
                wqkv: lin(&weights, &format!("{b}.attention.wqkv"), 3 * S2A_DIT_HIDDEN, S2A_DIT_HIDDEN, false)?,
                wo: lin(&weights, &format!("{b}.attention.wo"), S2A_DIT_HIDDEN, S2A_DIT_HIDDEN, false)?,
                w1: lin(&weights, &format!("{b}.feed_forward.w1"), S2A_DIT_FF, S2A_DIT_HIDDEN, false)?,
                w3: lin(&weights, &format!("{b}.feed_forward.w3"), S2A_DIT_FF, S2A_DIT_HIDDEN, false)?,
                w2: lin(&weights, &format!("{b}.feed_forward.w2"), S2A_DIT_HIDDEN, S2A_DIT_FF, false)?,
                attention_norm: (
                    weights.handle(&format!("{b}.attention_norm.norm.weight"))?,
                    lin(&weights, &format!("{b}.attention_norm.modulation"), 1024, 512, true)?,
                ),
                ffn_norm: (
                    weights.handle(&format!("{b}.ffn_norm.norm.weight"))?,
                    lin(&weights, &format!("{b}.ffn_norm.modulation"), 1024, 512, true)?,
                ),
                skip_in: Some(lin(&weights, &format!("{b}.skip_in_linear"), 512, 1024, true)?),
            });
        }
        let transformer_norm = (
            weights.handle(&format!("{p}.transformer_norm.norm.weight"))?,
            lin(&weights, &format!("{p}.transformer_norm.modulation"), 1024, 512, true)?,
        );
        let skip_linear = lin(&weights, &format!("{p}.skip_linear"), 512, 592, true)?;
        let conv1 = lin(&weights, &format!("{p}.conv1"), 512, 512, true)?;
        let mut in_layers = Vec::new();
        let mut res_skip = Vec::new();
        for i in 0..S2A_WN_LAYERS {
            in_layers.push(conv1d(
                &weights,
                &format!("{p}.wavenet.in_layers.{i}.conv"),
                2 * S2A_WN_HIDDEN,
                S2A_WN_HIDDEN,
                S2A_WN_KERNEL,
                1,
                true,
                true,
            )?);
            let out = if i < S2A_WN_LAYERS - 1 {
                2 * S2A_WN_HIDDEN
            } else {
                S2A_WN_HIDDEN
            };
            res_skip.push(conv1d(
                &weights,
                &format!("{p}.wavenet.res_skip_layers.{i}.conv"),
                out,
                S2A_WN_HIDDEN,
                1,
                1,
                true,
                true,
            )?);
        }
        let cond_layer = conv1d(
            &weights,
            &format!("{p}.wavenet.cond_layer.conv"),
            2 * S2A_WN_HIDDEN * S2A_WN_LAYERS,
            S2A_WN_HIDDEN,
            1,
            1,
            true,
            true,
        )?;
        let wavenet = Wn {
            in_layers,
            res_skip,
            cond_layer,
        };
        let final_linear = lin(&weights, &format!("{p}.final_layer.linear"), 512, 512, true)?;
        let final_ada = lin(&weights, &format!("{p}.final_layer.adaLN_modulation.1"), 1024, 512, true)?;
        let res_projection = lin(&weights, &format!("{p}.res_projection"), 512, 512, true)?;
        let conv2 = conv1d(&weights, &format!("{p}.conv2"), MEL_DIM, 512, 1, 1, false, true)?;
        let max_len = 4096;
        let dit = DiT {
            mu_projection,
            proj,
            t0,
            t2,
            t_embedder_out,
            t_embedder2_out,
            blocks,
            transformer_norm,
            skip_linear,
            conv1,
            wavenet,
            final_linear,
            final_ada,
            res_projection,
            conv2,
            freqs: precompute_freqs(max_len),
            max_len,
        };

        Ok(Self {
            weights,
            embed,
            out_project,
            encoder_proj,
            content_in_proj,
            lr_convs,
            lr_norms,
            lr_out,
            prompt_cond,
            dit,
        })
    }
}
