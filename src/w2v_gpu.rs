//! GPU-resident Wav2Vec2-BERT semantic encoder (wgpu 30, f32, Vulkan).
//!
//! Mirrors [`crate::w2v::W2vBert`] exactly: feature-projection LayerNorm/Linear
//! followed by 17 Conformer layers (FFN1 with 0.5 residual, relative-key
//! self-attention, convolution module, FFN2 with 0.5 residual, final LN) and
//! the statistics normalisation. All weights are uploaded once as the kernels'
//! layouts and all activations stay resident on the GPU for the whole forward;
//! only the final `(rows, 1024)` semantic tensor is read back.
//!
//! The attention kernel is one 64-thread workgroup per (head, query row) with
//! a workgroup score array of up to `W2V_MAX_PAIRS` rows.
//! It is a direct implementation of `src/w2v.rs`, including the relative-key
//! term, with no shift trick.

use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::path::Path;

use crate::gpu::bindings::{
    make_bind_group, make_layout, make_pipeline, make_pipeline_layout, BindingKind,
};
use crate::gpu::buffers::{storage_buffer, uniform_op_buffer};
use crate::gpu::device::{open_device, AdapterReport};
use crate::gpu::dispatch::Batch;
use crate::gpu::readback::{download_f32, ensure_finite, ReadbackLabel};
use crate::gpu::layout::transpose_2d;
use crate::gpu::shaders::{validate_shader, GEMV_SHADER, GEMM_SHADER, TILED_GEMM_SHADER};
use crate::gpu::upload::BulkUploader;
use crate::w2v::{
    W2vBert, W2V_DEPTHWISE_KERNEL, W2V_FFN, W2V_HEAD_DIM, W2V_HEADS, W2V_HIDDEN,
    W2V_LAYERS_USED, W2V_LEFT, W2V_RIGHT,
};

/// Maximum Wav2Vec2-BERT pair count accepted by the attention scratch array
/// (about 41 seconds of 16 kHz audio at 50 pair frames per second).
pub(crate) const W2V_MAX_PAIRS: usize = 2048;

const H: usize = W2V_HIDDEN;
const FF: usize = W2V_FFN;
const HEADS: usize = W2V_HEADS;
const HD: usize = W2V_HEAD_DIM;
const POS: usize = (W2V_LEFT + W2V_RIGHT + 1) as usize; // 73
const MAX_T: usize = W2V_MAX_PAIRS;
const DW_K: usize = W2V_DEPTHWISE_KERNEL;

const READBACK: ReadbackLabel = ReadbackLabel {
    resource: "prompt",
    error_prefix: "prompt ",
    callback_with_source: true,
};

// ---------------------------------------------------------------------------
// WGSL shaders
// ---------------------------------------------------------------------------

const LN_SHADER: &str = include_str!("shaders/w2v/ln.wgsl");

const LN_INPLACE_SHADER: &str = include_str!("shaders/w2v/ln_inplace.wgsl");

const SILU_SHADER: &str = include_str!("shaders/w2v/silu.wgsl");

const GLU_SHADER: &str = include_str!("shaders/w2v/glu.wgsl");

const DEPTHWISE_SHADER: &str = include_str!("shaders/w2v/depthwise.wgsl");

const ADD_SCALED_SHADER: &str = include_str!("shaders/w2v/add_scaled.wgsl");

const FINAL_NORM_SHADER: &str = include_str!("shaders/w2v/final_norm.wgsl");

const MASK_ROWS_SHADER: &str = include_str!("shaders/w2v/mask_rows.wgsl");

const ATTENTION_SHADER: &str = include_str!("shaders/w2v/attention.wgsl");

/// Every WGSL source compiled by this module, for static Naga validation.
pub const SHADERS: &[(&str, &str)] = &[
    ("w2v_gemm", GEMM_SHADER),
    ("w2v_tiled_gemm", TILED_GEMM_SHADER),
    ("w2v_gemv", GEMV_SHADER),
    ("w2v_layer_norm", LN_SHADER),
    ("w2v_layer_norm_inplace", LN_INPLACE_SHADER),
    ("w2v_silu", SILU_SHADER),
    ("w2v_glu", GLU_SHADER),
    ("w2v_depthwise", DEPTHWISE_SHADER),
    ("w2v_add_scaled", ADD_SCALED_SHADER),
    ("w2v_final_norm", FINAL_NORM_SHADER),
    ("w2v_mask_rows", MASK_ROWS_SHADER),
    ("w2v_attention", ATTENTION_SHADER),
];

pub fn validate_w2v_gpu_shader(name: &str, wgsl: &str) -> Result<u32> {
    validate_shader(name, wgsl)
}

// ---------------------------------------------------------------------------
// Device op wrappers
// ---------------------------------------------------------------------------

struct LnOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct LnInplaceOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct LinOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    n: usize,
    k: usize,
}

struct ElemOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct AttnOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

fn mk_ln(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    y: &wgpu::Buffer,
) -> LnOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, w, b, y]);
    LnOp { uniform, bg }
}

fn mk_ln_inplace(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
) -> LnInplaceOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, w, b]);
    LnInplaceOp { uniform, bg }
}

fn mk_lin(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    y: &wgpu::Buffer,
    n: usize,
    k: usize,
) -> LinOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, w, b, y]);
    LinOp {
        uniform,
        bg,
        n,
        k,
    }
}

fn mk_elem(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> ElemOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let mut all: Vec<&wgpu::Buffer> = Vec::with_capacity(buffers.len() + 1);
    all.push(&uniform);
    all.extend_from_slice(buffers);
    let bg = make_bind_group(device, layout, label, &all);
    ElemOp { uniform, bg }
}

struct Pipelines {
    ln: wgpu::ComputePipeline,
    ln_inplace: wgpu::ComputePipeline,
    gemv: wgpu::ComputePipeline,
    gemm: wgpu::ComputePipeline,
    tiled_gemm: wgpu::ComputePipeline,
    silu: wgpu::ComputePipeline,
    glu: wgpu::ComputePipeline,
    depthwise: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    final_norm: wgpu::ComputePipeline,
    mask_rows: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
}

struct NormW {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
}

struct LinW {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
}

struct LayerW {
    ffn1_ln: NormW,
    ffn1_inter: LinW,
    ffn1_out: LinW,
    attn_ln: NormW,
    q: LinW,
    k: LinW,
    v: LinW,
    out: LinW,
    dist: wgpu::Buffer,
    conv_ln: NormW,
    pw1: LinW,
    dw: wgpu::Buffer,
    dw_ln: NormW,
    pw2: LinW,
    ffn2_ln: NormW,
    ffn2_inter: LinW,
    ffn2_out: LinW,
    final_ln: NormW,
}

struct W2vWeights {
    proj_ln: NormW,
    proj: LinW,
    layers: Vec<LayerW>,
    mean: wgpu::Buffer,
    inv_std: wgpu::Buffer,
    _zero_bias: wgpu::Buffer,
}

struct Scratch {
    in_feat: wgpu::Buffer,
    norm_feat: wgpu::Buffer,
    mask: wgpu::Buffer,
    x: wgpu::Buffer,
    norm: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    ff: wgpu::Buffer,
    proj: wgpu::Buffer,
    gate: wgpu::Buffer,
    gated: wgpu::Buffer,
    dw: wgpu::Buffer,
    sem: wgpu::Buffer,
}

struct LayerOps {
    ffn1_ln: LnOp,
    ffn1_inter: LinOp,
    silu_ff: ElemOp,
    ffn1_out: LinOp,
    add_ffn1: ElemOp,
    attn_ln: LnOp,
    q: LinOp,
    k: LinOp,
    v: LinOp,
    attn: AttnOp,
    attn_out: LinOp,
    add_attn: ElemOp,
    conv_ln: LnOp,
    pw1: LinOp,
    glu: ElemOp,
    dw: ElemOp,
    dw_ln: LnOp,
    silu_norm: ElemOp,
    pw2: LinOp,
    add_conv: ElemOp,
    ffn2_ln: LnOp,
    ffn2_inter: LinOp,
    ffn2_out: LinOp,
    add_ffn2: ElemOp,
    final_ln: LnInplaceOp,
    mask_conv: ElemOp,
}

struct W2vOps {
    proj_ln: LnOp,
    proj: LinOp,
    mask_x: ElemOp,
    layers: Vec<LayerOps>,
    final_norm: ElemOp,
}

fn upload_norm(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    dim: usize,
) -> Result<NormW> {
    let w = upload_vec(up, weights, &format!("{prefix}.weight"), &[dim])?;
    let b = upload_vec(up, weights, &format!("{prefix}.bias"), &[dim])?;
    Ok(NormW { w, b })
}

fn upload_vec(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    name: &str,
    shape: &[usize],
) -> Result<wgpu::Buffer> {
    let view = weights
        .get(name)
        .with_context(|| format!("w2v-gpu: missing tensor {name}"))?;
    if view.shape != shape {
        bail!(
            "w2v-gpu: {name} has shape {:?}, expected {shape:?}",
            view.shape
        );
    }
    Ok(up.push(name, view.data))
}

fn upload_linear_weight(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<wgpu::Buffer> {
    let name = format!("{prefix}.weight");
    let view = weights
        .get(&name)
        .with_context(|| format!("w2v-gpu: missing tensor {name}"))?;
    if view.shape != [rows, cols] && view.shape != [rows, cols, 1] {
        bail!(
            "w2v-gpu: {name} has shape {:?}, expected [{rows}, {cols}] or [{rows}, {cols}, 1]",
            view.shape
        );
    }
    if view.data.len() != rows * cols {
        bail!(
            "w2v-gpu: {name} has {} values, expected {}",
            view.data.len(),
            rows * cols
        );
    }
    // The checkpoint stores [n, k]; the shared GEMM/GEMV kernels read [k, n].
    let transposed = transpose_2d(view.data, rows, cols);
    Ok(up.push(&name, &transposed))
}

fn upload_linear(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<LinW> {
    let w = upload_linear_weight(up, weights, prefix, rows, cols)?;
    let b = upload_vec(up, weights, &format!("{prefix}.bias"), &[rows])?;
    Ok(LinW { w, b })
}

fn upload_linear_nobias(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    zero_bias: &wgpu::Buffer,
) -> Result<LinW> {
    let w = upload_linear_weight(up, weights, prefix, rows, cols)?;
    Ok(LinW {
        w,
        b: zero_bias.clone(),
    })
}

fn upload_weights(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    w2v: &W2vBert,
) -> Result<W2vWeights> {
    let weights = w2v.weights();
    let mut up = BulkUploader::new(device, queue);
    let zeros = vec![0.0f32; 8192];
    let zero_bias = up.push("w2v.zero_bias", &zeros);
    drop(zeros);

    let proj_ln = upload_norm(&mut up, weights, "feature_projection.layer_norm", 160)?;
    let proj = upload_linear(&mut up, weights, "feature_projection.projection", H, 160)?;

    let mut layers = Vec::with_capacity(W2V_LAYERS_USED);
    for i in 0..W2V_LAYERS_USED {
        let p = format!("encoder.layers.{i}");
        let ffn1_ln = upload_norm(&mut up, weights, &format!("{p}.ffn1_layer_norm"), H)?;
        let ffn1_inter = upload_linear(
            &mut up,
            weights,
            &format!("{p}.ffn1.intermediate_dense"),
            FF,
            H,
        )?;
        let ffn1_out = upload_linear(
            &mut up,
            weights,
            &format!("{p}.ffn1.output_dense"),
            H,
            FF,
        )?;
        let attn_ln = upload_norm(&mut up, weights, &format!("{p}.self_attn_layer_norm"), H)?;
        let q = upload_linear(&mut up, weights, &format!("{p}.self_attn.linear_q"), H, H)?;
        let k = upload_linear(&mut up, weights, &format!("{p}.self_attn.linear_k"), H, H)?;
        let v = upload_linear(&mut up, weights, &format!("{p}.self_attn.linear_v"), H, H)?;
        let out = upload_linear(&mut up, weights, &format!("{p}.self_attn.linear_out"), H, H)?;
        let dist = upload_vec(
            &mut up,
            weights,
            &format!("{p}.self_attn.distance_embedding.weight"),
            &[POS, HD],
        )?;
        let conv_ln = upload_norm(&mut up, weights, &format!("{p}.conv_module.layer_norm"), H)?;
        let pw1 = upload_linear_nobias(
            &mut up,
            weights,
            &format!("{p}.conv_module.pointwise_conv1"),
            2 * H,
            H,
            &zero_bias,
        )?;
        let dw = upload_vec(
            &mut up,
            weights,
            &format!("{p}.conv_module.depthwise_conv.weight"),
            &[H, 1, DW_K],
        )?;
        let dw_ln = upload_norm(
            &mut up,
            weights,
            &format!("{p}.conv_module.depthwise_layer_norm"),
            H,
        )?;
        let pw2 = upload_linear_nobias(
            &mut up,
            weights,
            &format!("{p}.conv_module.pointwise_conv2"),
            H,
            H,
            &zero_bias,
        )?;
        let ffn2_ln = upload_norm(&mut up, weights, &format!("{p}.ffn2_layer_norm"), H)?;
        let ffn2_inter = upload_linear(
            &mut up,
            weights,
            &format!("{p}.ffn2.intermediate_dense"),
            FF,
            H,
        )?;
        let ffn2_out = upload_linear(
            &mut up,
            weights,
            &format!("{p}.ffn2.output_dense"),
            H,
            FF,
        )?;
        let final_ln = upload_norm(&mut up, weights, &format!("{p}.final_layer_norm"), H)?;
        layers.push(LayerW {
            ffn1_ln,
            ffn1_inter,
            ffn1_out,
            attn_ln,
            q,
            k,
            v,
            out,
            dist,
            conv_ln,
            pw1,
            dw,
            dw_ln,
            pw2,
            ffn2_ln,
            ffn2_inter,
            ffn2_out,
            final_ln,
        });
    }

    let (mean, inv_std) = w2v.normalization();
    if mean.len() != H || inv_std.len() != H {
        bail!("w2v-gpu: normalization stats are not {H}-dimensional");
    }
    let mean_buf = up.push("w2v.mean", mean);
    let inv_std_buf = up.push("w2v.inv_std", inv_std);
    up.flush();
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow::anyhow!("poll after w2v weight upload: {e:?}"))?;

    Ok(W2vWeights {
        proj_ln,
        proj,
        layers,
        mean: mean_buf,
        inv_std: inv_std_buf,
        _zero_bias: zero_bias,
    })
}

/// GPU-resident Wav2Vec2-BERT semantic encoder.
pub struct W2vGpu {
    _w2v: W2vBert,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterReport,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    _weights: W2vWeights,
    scratch: Scratch,
    ops: W2vOps,
    pipes: Pipelines,
    primed: Cell<bool>,
}

impl W2vGpu {
    /// Open the Vulkan adapter (`None` = first discrete GPU) and upload the
    /// whole Wav2Vec2-BERT prompt encoder.
    pub fn load(
        model_path: &Path,
        stats_path: &Path,
        device_spec: Option<&str>,
    ) -> Result<Self> {
        let dev = open_device(device_spec)?;
        let w2v = W2vBert::load(model_path, stats_path)?;
        let weights = upload_weights(&dev.device, &dev.queue, &w2v)?;
        let device = &dev.device;

        let mk = |elems: usize, label: &str| storage_buffer(device, elems, label);
        let scratch = Scratch {
            in_feat: mk(MAX_T * 160, "w2v.in_feat"),
            norm_feat: mk(MAX_T * 160, "w2v.norm_feat"),
            mask: mk(MAX_T, "w2v.mask"),
            x: mk(MAX_T * H, "w2v.x"),
            norm: mk(MAX_T * H, "w2v.norm"),
            q: mk(MAX_T * H, "w2v.q"),
            k: mk(MAX_T * H, "w2v.k"),
            v: mk(MAX_T * H, "w2v.v"),
            attn: mk(MAX_T * H, "w2v.attn"),
            ff: mk(MAX_T * FF, "w2v.ff"),
            proj: mk(MAX_T * H, "w2v.proj"),
            gate: mk(MAX_T * 2 * H, "w2v.gate"),
            gated: mk(MAX_T * H, "w2v.gated"),
            dw: mk(MAX_T * H, "w2v.dw"),
            sem: mk(MAX_T * H, "w2v.sem"),
        };

        use BindingKind::{Read as R, Uniform as U, Write as W};
        let lay_lin = make_layout(device, "w2v.lin", &[U, R, R, R, W]);
        let lay_ln_inplace = make_layout(device, "w2v.ln_inplace", &[U, W, R, R]);
        let lay_unary = make_layout(device, "w2v.unary", &[U, W]);
        let lay_glu = make_layout(device, "w2v.glu", &[U, R, W]);
        let lay_dw = make_layout(device, "w2v.dw", &[U, R, R, W]);
        let lay_add = make_layout(device, "w2v.add", &[U, W, R]);
        let lay_mask = make_layout(device, "w2v.mask", &[U, R, W]);
        let lay_attn = make_layout(device, "w2v.attn", &[U, R, R, R, R, R, W]);

        let pl_lin = make_pipeline_layout(device, "w2v.pl.lin", &lay_lin);
        let pl_ln_inplace =
            make_pipeline_layout(device, "w2v.pl.ln_inplace", &lay_ln_inplace);
        let pl_unary = make_pipeline_layout(device, "w2v.pl.unary", &lay_unary);
        let pl_glu = make_pipeline_layout(device, "w2v.pl.glu", &lay_glu);
        let pl_dw = make_pipeline_layout(device, "w2v.pl.dw", &lay_dw);
        let pl_add = make_pipeline_layout(device, "w2v.pl.add", &lay_add);
        let pl_mask = make_pipeline_layout(device, "w2v.pl.mask", &lay_mask);
        let pl_attn = make_pipeline_layout(device, "w2v.pl.attn", &lay_attn);

        let pipes = Pipelines {
            ln: make_pipeline(device, "w2v.ln", LN_SHADER, &pl_lin),
            ln_inplace: make_pipeline(
                device,
                "w2v.ln_inplace",
                LN_INPLACE_SHADER,
                &pl_ln_inplace,
            ),
            gemv: make_pipeline(device, "w2v.gemv", GEMV_SHADER, &pl_lin),
            gemm: make_pipeline(device, "w2v.gemm", GEMM_SHADER, &pl_lin),
            tiled_gemm: make_pipeline(device, "w2v.tiled_gemm", TILED_GEMM_SHADER, &pl_lin),
            silu: make_pipeline(device, "w2v.silu", SILU_SHADER, &pl_unary),
            glu: make_pipeline(device, "w2v.glu", GLU_SHADER, &pl_glu),
            depthwise: make_pipeline(device, "w2v.depthwise", DEPTHWISE_SHADER, &pl_dw),
            add: make_pipeline(device, "w2v.add", ADD_SCALED_SHADER, &pl_add),
            final_norm: make_pipeline(device, "w2v.final_norm", FINAL_NORM_SHADER, &pl_lin),
            mask_rows: make_pipeline(device, "w2v.mask_rows", MASK_ROWS_SHADER, &pl_mask),
            attention: make_pipeline(device, "w2v.attn", ATTENTION_SHADER, &pl_attn),
        };

        let proj_ln = mk_ln(
            device,
            &lay_lin,
            "w2v.op.proj_ln",
            &scratch.in_feat,
            &weights.proj_ln.w,
            &weights.proj_ln.b,
            &scratch.norm_feat,
        );
        let proj = mk_lin(
            device,
            &lay_lin,
            "w2v.op.proj",
            &scratch.norm_feat,
            &weights.proj.w,
            &weights.proj.b,
            &scratch.x,
            H,
            160,
        );
        let mask_x = mk_elem(
            device,
            &lay_mask,
            "w2v.op.mask_x",
            &[&scratch.mask, &scratch.x],
        );

        let mut layers = Vec::with_capacity(W2V_LAYERS_USED);
        for (i, lw) in weights.layers.iter().enumerate() {
            let p = |s: &str| format!("w2v.op.l{i}.{s}");
            let ffn1_ln = mk_ln(
                device,
                &lay_lin,
                &p("ffn1_ln"),
                &scratch.x,
                &lw.ffn1_ln.w,
                &lw.ffn1_ln.b,
                &scratch.norm,
            );
            let ffn1_inter = mk_lin(
                device,
                &lay_lin,
                &p("ffn1_inter"),
                &scratch.norm,
                &lw.ffn1_inter.w,
                &lw.ffn1_inter.b,
                &scratch.ff,
                FF,
                H,
            );
            let silu_ff = mk_elem(device, &lay_unary, &p("silu_ff"), &[&scratch.ff]);
            let ffn1_out = mk_lin(
                device,
                &lay_lin,
                &p("ffn1_out"),
                &scratch.ff,
                &lw.ffn1_out.w,
                &lw.ffn1_out.b,
                &scratch.proj,
                H,
                FF,
            );
            let add_ffn1 = mk_elem(
                device,
                &lay_add,
                &p("add_ffn1"),
                &[&scratch.x, &scratch.proj],
            );
            let attn_ln = mk_ln(
                device,
                &lay_lin,
                &p("attn_ln"),
                &scratch.x,
                &lw.attn_ln.w,
                &lw.attn_ln.b,
                &scratch.norm,
            );
            let q = mk_lin(
                device,
                &lay_lin,
                &p("q"),
                &scratch.norm,
                &lw.q.w,
                &lw.q.b,
                &scratch.q,
                H,
                H,
            );
            let k = mk_lin(
                device,
                &lay_lin,
                &p("k"),
                &scratch.norm,
                &lw.k.w,
                &lw.k.b,
                &scratch.k,
                H,
                H,
            );
            let v = mk_lin(
                device,
                &lay_lin,
                &p("v"),
                &scratch.norm,
                &lw.v.w,
                &lw.v.b,
                &scratch.v,
                H,
                H,
            );
            let attn_uniform = uniform_op_buffer(device, &p("attn.u"));
            let attn_bg = make_bind_group(
                device,
                &lay_attn,
                &p("attn"),
                &[
                    &attn_uniform,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    &lw.dist,
                    &scratch.mask,
                    &scratch.attn,
                ],
            );
            let attn = AttnOp {
                uniform: attn_uniform,
                bg: attn_bg,
            };
            let attn_out = mk_lin(
                device,
                &lay_lin,
                &p("attn_out"),
                &scratch.attn,
                &lw.out.w,
                &lw.out.b,
                &scratch.proj,
                H,
                H,
            );
            let add_attn = mk_elem(
                device,
                &lay_add,
                &p("add_attn"),
                &[&scratch.x, &scratch.proj],
            );
            let conv_ln = mk_ln(
                device,
                &lay_lin,
                &p("conv_ln"),
                &scratch.x,
                &lw.conv_ln.w,
                &lw.conv_ln.b,
                &scratch.norm,
            );
            let pw1 = mk_lin(
                device,
                &lay_lin,
                &p("pw1"),
                &scratch.norm,
                &lw.pw1.w,
                &lw.pw1.b,
                &scratch.gate,
                2 * H,
                H,
            );
            let glu = mk_elem(device, &lay_glu, &p("glu"), &[&scratch.gate, &scratch.gated]);
            let dw = mk_elem(
                device,
                &lay_dw,
                &p("dw"),
                &[&scratch.gated, &lw.dw, &scratch.dw],
            );
            let dw_ln = mk_ln(
                device,
                &lay_lin,
                &p("dw_ln"),
                &scratch.dw,
                &lw.dw_ln.w,
                &lw.dw_ln.b,
                &scratch.norm,
            );
            let silu_norm = mk_elem(device, &lay_unary, &p("silu_norm"), &[&scratch.norm]);
            let pw2 = mk_lin(
                device,
                &lay_lin,
                &p("pw2"),
                &scratch.norm,
                &lw.pw2.w,
                &lw.pw2.b,
                &scratch.proj,
                H,
                H,
            );
            let add_conv = mk_elem(
                device,
                &lay_add,
                &p("add_conv"),
                &[&scratch.x, &scratch.proj],
            );
            let ffn2_ln = mk_ln(
                device,
                &lay_lin,
                &p("ffn2_ln"),
                &scratch.x,
                &lw.ffn2_ln.w,
                &lw.ffn2_ln.b,
                &scratch.norm,
            );
            let ffn2_inter = mk_lin(
                device,
                &lay_lin,
                &p("ffn2_inter"),
                &scratch.norm,
                &lw.ffn2_inter.w,
                &lw.ffn2_inter.b,
                &scratch.ff,
                FF,
                H,
            );
            let ffn2_out = mk_lin(
                device,
                &lay_lin,
                &p("ffn2_out"),
                &scratch.ff,
                &lw.ffn2_out.w,
                &lw.ffn2_out.b,
                &scratch.proj,
                H,
                FF,
            );
            let add_ffn2 = mk_elem(
                device,
                &lay_add,
                &p("add_ffn2"),
                &[&scratch.x, &scratch.proj],
            );
            let final_ln = mk_ln_inplace(
                device,
                &lay_ln_inplace,
                &p("final_ln"),
                &scratch.x,
                &lw.final_ln.w,
                &lw.final_ln.b,
            );
            let mask_conv = mk_elem(
                device,
                &lay_mask,
                &p("mask_conv"),
                &[&scratch.mask, &scratch.norm],
            );
            layers.push(LayerOps {
                ffn1_ln,
                ffn1_inter,
                silu_ff,
                ffn1_out,
                add_ffn1,
                attn_ln,
                q,
                k,
                v,
                attn,
                attn_out,
                add_attn,
                conv_ln,
                pw1,
                glu,
                dw,
                dw_ln,
                silu_norm,
                pw2,
                add_conv,
                ffn2_ln,
                ffn2_inter,
                ffn2_out,
                add_ffn2,
                final_ln,
                mask_conv,
            });
            let _ = i;
        }

        let final_norm = mk_elem(
            device,
            &lay_lin,
            "w2v.op.final_norm",
            &[
                &scratch.x,
                &weights.mean,
                &weights.inv_std,
                &scratch.sem,
            ],
        );

        Ok(Self {
            _w2v: w2v,
            device: dev.device,
            queue: dev.queue,
            adapter: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            _weights: weights,
            scratch,
            ops: W2vOps {
                proj_ln,
                proj,
                mask_x,
                layers,
                final_norm,
            },
            pipes,
            primed: Cell::new(false),
        })
    }

    pub fn adapter(&self) -> &AdapterReport {
        &self.adapter
    }

    pub fn describe(&self) -> String {
        self.adapter.summary()
    }

    fn write_words(&self, buf: &wgpu::Buffer, words: &[u32]) {
        self.queue
            .write_buffer(buf, 0, bytemuck::cast_slice(words));
    }

    fn set_ln(&self, op: &LnOp, rows: usize, dim: usize) {
        self.write_words(&op.uniform, &[rows as u32, dim as u32, 0, 0]);
    }

    fn set_ln_inplace(&self, op: &LnInplaceOp, rows: usize, dim: usize) {
        self.write_words(&op.uniform, &[rows as u32, dim as u32, 0, 0]);
    }

    fn set_lin(&self, op: &LinOp, rows: usize) {
        self.write_words(
            &op.uniform,
            &[rows as u32, op.n as u32, op.k as u32, 0, 0],
        );
    }

    fn set_len(&self, op: &ElemOp, len: usize) {
        self.write_words(&op.uniform, &[len as u32, 0, 0, 0]);
    }

    fn set_add(&self, op: &ElemOp, len: usize, scale: f32) {
        self.write_words(&op.uniform, &[len as u32, scale.to_bits(), 0, 0]);
    }

    fn set_mask(&self, op: &ElemOp, rows: usize, dim: usize) {
        self.write_words(&op.uniform, &[rows as u32, dim as u32, 0, 0]);
    }

    fn set_attn(&self, op: &AttnOp, rows: usize) {
        self.write_words(&op.uniform, &[rows as u32, 0, 0, 0]);
    }

    fn record_linear(
        &self,
        batch: &mut Batch<'_>,
        rows: usize,
        op: &LinOp,
    ) {
        if rows == 1 {
            let grid = ((op.n as u32).div_ceil(64), 1, 1);
            batch.dispatch(&self.pipes.gemv, &op.bg, grid);
        } else if op.n % 4 == 0 && op.k % 4 == 0 {
            let grid = (
                (op.n as u32).div_ceil(64),
                (rows as u32).div_ceil(64),
                1,
            );
            batch.dispatch(&self.pipes.tiled_gemm, &op.bg, grid);
        } else {
            let grid = (
                (op.n as u32).div_ceil(64),
                (rows as u32).div_ceil(16),
                1,
            );
            batch.dispatch(&self.pipes.gemm, &op.bg, grid);
        }
    }

    /// Compute semantic features `(rows, 1024)` from pair features
    /// `(rows, 160)` on the GPU and read back only the final tensor.
    ///
    /// This is the unmasked path: every row is a valid attention key and no
    /// row is masked before the encoder or in the convolution modules.
    pub fn forward(&self, features: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.forward_impl(features, rows, None)
    }

    /// Compute semantic features `(rows, 1024)` with a `SeamlessM4T`-style
    /// per-pair attention mask (`1` = valid, `0` = padded). Masked rows are
    /// zeroed after feature projection before the encoder, excluded as
    /// attention keys, and zeroed in each convolution module after its layer
    /// norm, matching `Wav2Vec2BertModel`/`Wav2Vec2BertEncoder`.
    pub fn forward_with_mask(
        &self,
        features: &[f32],
        rows: usize,
        mask: &[u32],
    ) -> Result<Vec<f32>> {
        if mask.len() != rows {
            bail!(
                "w2v-gpu: mask has {} entries, expected {rows}",
                mask.len()
            );
        }
        if let Some((i, &value)) = mask.iter().enumerate().find(|(_, &v)| v > 1) {
            bail!("w2v-gpu: mask[{i}]={value} is not 0 or 1");
        }
        self.forward_impl(features, rows, Some(mask))
    }

    fn forward_impl(
        &self,
        features: &[f32],
        rows: usize,
        mask: Option<&[u32]>,
    ) -> Result<Vec<f32>> {
        if rows == 0 || rows > MAX_T {
            bail!("w2v-gpu: rows {rows} outside 1..={MAX_T}");
        }
        if features.len() != rows * 160 {
            bail!(
                "w2v-gpu: features has {} values, expected {rows}x160",
                features.len()
            );
        }
        if !features.iter().all(|v| v.is_finite()) {
            bail!("w2v-gpu: input features contain non-finite values");
        }
        let all_ones = vec![1u32; rows];
        let mask = match mask {
            Some(mask) => mask,
            None => all_ones.as_slice(),
        };

        self.queue
            .write_buffer(&self.scratch.in_feat, 0, bytemuck::cast_slice(features));
        self.queue
            .write_buffer(&self.scratch.mask, 0, bytemuck::cast_slice(mask));

        self.set_ln(&self.ops.proj_ln, rows, 160);
        self.set_lin(&self.ops.proj, rows);
        self.set_mask(&self.ops.mask_x, rows, H);
        for op in &self.ops.layers {
            self.set_ln(&op.ffn1_ln, rows, H);
            self.set_lin(&op.ffn1_inter, rows);
            self.set_len(&op.silu_ff, rows * FF);
            self.set_lin(&op.ffn1_out, rows);
            self.set_add(&op.add_ffn1, rows * H, 0.5);
            self.set_ln(&op.attn_ln, rows, H);
            self.set_lin(&op.q, rows);
            self.set_lin(&op.k, rows);
            self.set_lin(&op.v, rows);
            self.set_attn(&op.attn, rows);
            self.set_lin(&op.attn_out, rows);
            self.set_add(&op.add_attn, rows * H, 1.0);
            self.set_ln(&op.conv_ln, rows, H);
            self.set_mask(&op.mask_conv, rows, H);
            self.set_lin(&op.pw1, rows);
            self.set_len(&op.glu, rows * H);
            self.set_len(&op.dw, rows);
            self.set_ln(&op.dw_ln, rows, H);
            self.set_len(&op.silu_norm, rows * H);
            self.set_lin(&op.pw2, rows);
            self.set_add(&op.add_conv, rows * H, 1.0);
            self.set_ln(&op.ffn2_ln, rows, H);
            self.set_lin(&op.ffn2_inter, rows);
            self.set_lin(&op.ffn2_out, rows);
            self.set_add(&op.add_ffn2, rows * H, 0.5);
            self.set_ln_inplace(&op.final_ln, rows, H);
        }
        self.set_len(&self.ops.final_norm, rows * H);

        let mut batch = Batch::new(&self.device, &self.queue, &self.primed, "prompt-forward");
        let rows_u32 = rows as u32;
        let elem_h = ((rows * H) as u32).div_ceil(256);
        let elem_ff = ((rows * FF) as u32).div_ceil(256);

        batch.dispatch(&self.pipes.ln, &self.ops.proj_ln.bg, (rows_u32, 1, 1));
        self.record_linear(&mut batch, rows, &self.ops.proj);
        batch.dispatch(&self.pipes.mask_rows, &self.ops.mask_x.bg, (elem_h, 1, 1));

        for op in &self.ops.layers {
            batch.dispatch(&self.pipes.ln, &op.ffn1_ln.bg, (rows_u32, 1, 1));
            self.record_linear(&mut batch, rows, &op.ffn1_inter);
            batch.dispatch(&self.pipes.silu, &op.silu_ff.bg, (elem_ff, 1, 1));
            self.record_linear(&mut batch, rows, &op.ffn1_out);
            batch.dispatch(&self.pipes.add, &op.add_ffn1.bg, (elem_h, 1, 1));

            batch.dispatch(&self.pipes.ln, &op.attn_ln.bg, (rows_u32, 1, 1));
            self.record_linear(&mut batch, rows, &op.q);
            self.record_linear(&mut batch, rows, &op.k);
            self.record_linear(&mut batch, rows, &op.v);
            batch.dispatch(
                &self.pipes.attention,
                &op.attn.bg,
                (HEADS as u32, rows_u32, 1),
            );
            self.record_linear(&mut batch, rows, &op.attn_out);
            batch.dispatch(&self.pipes.add, &op.add_attn.bg, (elem_h, 1, 1));

            batch.dispatch(&self.pipes.ln, &op.conv_ln.bg, (rows_u32, 1, 1));
            batch.dispatch(&self.pipes.mask_rows, &op.mask_conv.bg, (elem_h, 1, 1));
            self.record_linear(&mut batch, rows, &op.pw1);
            batch.dispatch(&self.pipes.glu, &op.glu.bg, (elem_h, 1, 1));
            batch.dispatch(&self.pipes.depthwise, &op.dw.bg, (elem_h, 1, 1));
            batch.dispatch(&self.pipes.ln, &op.dw_ln.bg, (rows_u32, 1, 1));
            batch.dispatch(&self.pipes.silu, &op.silu_norm.bg, (elem_h, 1, 1));
            self.record_linear(&mut batch, rows, &op.pw2);
            batch.dispatch(&self.pipes.add, &op.add_conv.bg, (elem_h, 1, 1));

            batch.dispatch(&self.pipes.ln, &op.ffn2_ln.bg, (rows_u32, 1, 1));
            self.record_linear(&mut batch, rows, &op.ffn2_inter);
            batch.dispatch(&self.pipes.silu, &op.silu_ff.bg, (elem_ff, 1, 1));
            self.record_linear(&mut batch, rows, &op.ffn2_out);
            batch.dispatch(&self.pipes.add, &op.add_ffn2.bg, (elem_h, 1, 1));
            batch.dispatch(
                &self.pipes.ln_inplace,
                &op.final_ln.bg,
                (rows_u32, 1, 1),
            );
        }
        batch.dispatch(
            &self.pipes.final_norm,
            &self.ops.final_norm.bg,
            (elem_h, 1, 1),
        );
        batch.finish();

        let out = download_f32(
            &self.device,
            &self.queue,
            &self.scratch.sem,
            0,
            rows * H,
            READBACK,
        )?;
        ensure_finite("w2v-gpu semantic", &out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_w2v_gpu_shaders_validate_with_naga() {
        for (name, source) in SHADERS {
            let bytes = validate_w2v_gpu_shader(name, source)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
        }
    }
}
