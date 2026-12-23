//! GPU-resident S2A flow-matching backend (wgpu 30, f32, Vulkan).
//!
//! Mirrors [`crate::s2a::S2a`] and the reference
//! `MaskedDiffWithXvec.inference` graph end to end on the GPU:
//! conditioning (`SemanticTokenEmbedding` + `encoder_proj`), the
//! `InterpolateRegulator` length regulator (nearest upsample, four
//! conv3/GroupNorm/Mish layers, conv1), the 13 DiT blocks (RMSNorm adaptive
//! modulation, RoPE self-attention, SwiGLU FFN, U-Net skips), the WaveNet head,
//! the final layer, CFG, Euler steps and the prompt-region mask.
//!
//! Every weight is uploaded once (transposed into the kernels' `[k, n]` /
//! `[tap, cin, cout]` layouts) and all activations stay resident across ODE
//! steps; the only synchronization in the normal inference path is the final
//! readback of the produced mel. The opt-in traced entry points flush and copy
//! stage snapshots for parity bisection, and never run in normal inference.
//!
//! No CPU fallback is provided: the adapter is a discrete Vulkan GPU chosen
//! through the shared GPU device helper used by the T2S stage.

use anyhow::Result;
use std::cell::Cell;

use crate::config::{S2A_DIT_FF, S2A_DIT_HEADS, S2A_DIT_HIDDEN, S2A_WN_HIDDEN, S2A_WN_LAYERS};
use crate::gpu::device::AdapterReport;
use crate::gpu::readback::ReadbackLabel;
use crate::gpu::shaders::{validate_shader, ADD_SHADER, GEMV_SHADER, TILED_CONV_SHADER, TILED_GEMM_SHADER};
use crate::s2a::S2a;

pub use crate::gpu::device::AdapterReport as S2aAdapterReport;

const MEL_DIM: usize = 80;
const HEAD_DIM: usize = S2A_DIT_HIDDEN / S2A_DIT_HEADS;
const DIM: usize = S2A_DIT_HIDDEN;
const FF_DIM: usize = S2A_DIT_FF;
const HEADS: usize = S2A_DIT_HEADS;
const WN_HIDDEN: usize = S2A_WN_HIDDEN;
const WN_LAYERS: usize = S2A_WN_LAYERS;
const LR_CH: usize = 512;
/// Maximum total sequence length (prompt + target frames); matches the
/// reference DiT's `max_seq_len = 4096` rotary table.
pub const MAX_ROWS: usize = 4096;
/// Maximum semantic-token rows (conditioning side).
pub const MAX_SEM_ROWS: usize = 4096;
/// Maximum Euler steps handled by the batched modulation path. Larger step
/// counts fall back to recomputing the single-row modulation per step.
const MAX_MOD_STEPS: usize = 64;
const MAX_Q: usize = 2 * MAX_ROWS;
/// Activation-quantization scratch capacity in row-groups (`row * ng`):
/// Euler GEMMs need `MAX_Q * 24` (k up to 1536), conditioning needs
/// `MAX_SEM_ROWS * 36` (k up to 2304); the larger of the two is `MAX_Q * 24`.
const W8_MAX_ROW_GROUPS: usize = MAX_Q * 24;

fn wavenet_suffix_start(prompt_frames: usize, rows: usize, context: usize) -> Option<usize> {
    let start = prompt_frames.saturating_sub(context);
    if start > 0 && start < rows {
        Some(start)
    } else {
        None
    }
}

const READBACK: ReadbackLabel = ReadbackLabel {
    resource: "s2a",
    error_prefix: "s2a ",
    callback_with_source: false,
};

// ---------------------------------------------------------------------------
// WGSL shaders
// ---------------------------------------------------------------------------

const TIMESTEP_SHADER: &str = include_str!("shaders/s2a/timestep.wgsl");

const MOD_GEMV_BATCH_SHADER: &str = include_str!("shaders/s2a/mod_gemv_batch.wgsl");

const SILU_SHADER: &str = include_str!("shaders/s2a/silu.wgsl");

const SILU_MUL_SHADER: &str = include_str!("shaders/s2a/silu_mul.wgsl");

const TILED_GEMM_SILU_MUL_SHADER: &str = include_str!("shaders/s2a/tiled_gemm_silu_mul.wgsl");

const TILED_GEMM_ADD_SHADER: &str = include_str!("shaders/s2a/tiled_gemm_add.wgsl");

const ZERO_SHADER: &str = include_str!("shaders/s2a/zero.wgsl");

const COPY_SHADER: &str = include_str!("shaders/s2a/copy.wgsl");

const EMBED_SHADER: &str = include_str!("shaders/s2a/embed.wgsl");

const CONCAT_COND_SHADER: &str = include_str!("shaders/s2a/concat_cond.wgsl");

const NEAREST_SHADER: &str = include_str!("shaders/s2a/nearest.wgsl");

const GN_RED_SHADER: &str = include_str!("shaders/s2a/gn_red.wgsl");

const GN_APPLY_SHADER: &str = include_str!("shaders/s2a/gn_apply.wgsl");

const BUILD_MU_SHADER: &str = include_str!("shaders/s2a/build_mu.wgsl");

const BUILD_PROMPT_X_SHADER: &str = include_str!("shaders/s2a/build_prompt_x.wgsl");

const ZERO_PROMPT_SHADER: &str = include_str!("shaders/s2a/zero_prompt.wgsl");

const INPUT_EMBED_SHADER: &str = include_str!("shaders/s2a/input_embed.wgsl");

const ROPE_SHADER: &str = include_str!("shaders/s2a/rope.wgsl");

const ATTENTION_SHADER: &str = include_str!("shaders/s2a/attention.wgsl");

const ADAPTIVE_NORM_SHADER: &str = include_str!("shaders/s2a/adaptive_norm.wgsl");

const ADAPTIVE_NORM_PREP_SHADER: &str = include_str!("shaders/s2a/adaptive_norm_prep.wgsl");

const FINAL_LN_SHADER: &str = include_str!("shaders/s2a/final_ln.wgsl");

const FINAL_LN_PREP_SHADER: &str = include_str!("shaders/s2a/final_ln_prep.wgsl");

const CONCAT2_SHADER: &str = include_str!("shaders/s2a/concat2.wgsl");

const CONCAT_LONG_SHADER: &str = include_str!("shaders/s2a/concat_long.wgsl");

const WN_GATE_SHADER: &str = include_str!("shaders/s2a/wn_gate.wgsl");

const WN_GATE_PREP_SHADER: &str = include_str!("shaders/s2a/wn_gate_prep.wgsl");

const WN_UPDATE_SHADER: &str = include_str!("shaders/s2a/wn_update.wgsl");

const WN_PACK_SHADER: &str = include_str!("shaders/s2a/wn_pack.wgsl");

const WN_UNPACK_SHADER: &str = include_str!("shaders/s2a/wn_unpack.wgsl");

const TRANSPOSE_MEL_SHADER: &str = include_str!("shaders/s2a/transpose_mel.wgsl");

const EULER_SHADER: &str = include_str!("shaders/s2a/euler.wgsl");

const DROP_PROMPT_SHADER: &str = include_str!("shaders/s2a/drop_prompt.wgsl");

/// Shared W8A8 kernels (same activation layout as the T2S W8 checkpoints).
const W8A8_PREPARE_SHADER: &str = include_str!("shaders/shared/w8a8_prepare.wgsl");
const W8A8_GEMM_SHADER: &str = include_str!("shaders/shared/w8a8_gemm.wgsl");
const W8A8_GEMM64_SHADER: &str = include_str!("shaders/shared/w8a8_gemm64.wgsl");
const W8A8_CONV_SHADER: &str = include_str!("shaders/shared/w8a8_conv.wgsl");

/// Every S2A WGSL source, for static Naga validation (no GPU needed).
pub const SHADERS: &[(&str, &str)] = &[
    ("s2a_gemv", GEMV_SHADER),
    ("s2a_gemm", TILED_GEMM_SHADER),
    ("s2a_add", ADD_SHADER),
    ("s2a_conv", TILED_CONV_SHADER),
    ("s2a_timestep", TIMESTEP_SHADER),
    ("s2a_mod_gemv_batch", MOD_GEMV_BATCH_SHADER),
    ("s2a_silu", SILU_SHADER),
    ("s2a_silu_mul", SILU_MUL_SHADER),
    ("s2a_tiled_gemm_silu_mul", TILED_GEMM_SILU_MUL_SHADER),
    ("s2a_tiled_gemm_add", TILED_GEMM_ADD_SHADER),
    ("s2a_zero", ZERO_SHADER),
    ("s2a_copy", COPY_SHADER),
    ("s2a_embed", EMBED_SHADER),
    ("s2a_concat_cond", CONCAT_COND_SHADER),
    ("s2a_nearest", NEAREST_SHADER),
    ("s2a_gn_red", GN_RED_SHADER),
    ("s2a_gn_apply", GN_APPLY_SHADER),
    ("s2a_build_mu", BUILD_MU_SHADER),
    ("s2a_build_prompt_x", BUILD_PROMPT_X_SHADER),
    ("s2a_zero_prompt", ZERO_PROMPT_SHADER),
    ("s2a_input_embed", INPUT_EMBED_SHADER),
    ("s2a_rope", ROPE_SHADER),
    ("s2a_attention", ATTENTION_SHADER),
    ("s2a_adaptive_norm", ADAPTIVE_NORM_SHADER),
    ("s2a_adaptive_norm_prep", ADAPTIVE_NORM_PREP_SHADER),
    ("s2a_final_ln", FINAL_LN_SHADER),
    ("s2a_final_ln_prep", FINAL_LN_PREP_SHADER),
    ("s2a_concat2", CONCAT2_SHADER),
    ("s2a_concat_long", CONCAT_LONG_SHADER),
    ("s2a_wn_gate", WN_GATE_SHADER),
    ("s2a_wn_gate_prep", WN_GATE_PREP_SHADER),
    ("s2a_wn_update", WN_UPDATE_SHADER),
    ("s2a_wn_pack", WN_PACK_SHADER),
    ("s2a_wn_unpack", WN_UNPACK_SHADER),
    ("s2a_transpose_mel", TRANSPOSE_MEL_SHADER),
    ("s2a_euler", EULER_SHADER),
    ("s2a_drop_prompt", DROP_PROMPT_SHADER),
    ("s2a_w8a8_prepare", W8A8_PREPARE_SHADER),
    ("s2a_w8a8_gemm", W8A8_GEMM_SHADER),
    ("s2a_w8a8_gemm64", W8A8_GEMM64_SHADER),
    ("s2a_w8a8_conv", W8A8_CONV_SHADER),
];

/// Validate one S2A WGSL source through Naga and enforce the 16 KiB workgroup
/// storage ceiling.
pub fn validate_s2a_shader(name: &str, wgsl: &str) -> Result<u32> {
    validate_shader(name, wgsl)
}

// ---------------------------------------------------------------------------
// Device helpers / op wrappers
// ---------------------------------------------------------------------------

struct LinearOp {
    uniform: wgpu::Buffer,
    /// FP32 bind group (`None` for packed W8 linears).
    bg: Option<wgpu::BindGroup>,
    n: u32,
    k: u32,
    /// Packed W8 execution state (`None` on FP32 checkpoints).
    w8: Option<W8Linear>,
}

/// Packed W8 linear: activation quantization bind group + dp4a GEMM bind group.
struct W8Linear {
    prep_uniform: wgpu::Buffer,
    prep_bg: wgpu::BindGroup,
    gemm_bg: wgpu::BindGroup,
    ng: u32,
    /// Prep workgroups per row: `ceil(ng / 8)` (8 groups = 512 k each).
    nblocks: u32,
}


struct ConvOp {
    uniform: wgpu::Buffer,
    /// FP32 bind group (`None` for packed W8 convolutions).
    bg: Option<wgpu::BindGroup>,
    cin: u32,
    cout: u32,
    ks: u32,
    /// Packed W8 execution state (`None` on FP32 checkpoints).
    w8: Option<W8Conv>,
}

/// Packed W8 convolution: activation quantization bind group + dp4a conv bind
/// group, both reading the shared split scale/quad scratch.
struct W8Conv {
    prep_bg: wgpu::BindGroup,
    conv_bg: wgpu::BindGroup,
    ng: u32,
    nblocks: u32,
}

struct ElemOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

// ---------------------------------------------------------------------------
// Ops containers
// ---------------------------------------------------------------------------

struct CondOps {
    embed: ElemOp,
    out_proj: LinearOp,
    concat_cond: ElemOp,
    encoder_proj: LinearOp,
    content_in: LinearOp,
    nearest: ElemOp,
    lr_conv: Vec<ConvOp>,
    gn_red: Vec<ElemOp>,
    gn_apply: Vec<ElemOp>,
    lr_out: ConvOp,
    build_mu: ElemOp,
}

struct BlockOps {
    skip_in: Option<LinearOp>,
    attn_mod: LinearOp,
    /// Batch modulation GEMM and adaptive-norm bind groups for the pre-Euler
    /// modulation path (reads the batched modulation buffer).
    attn_mod_batch: LinearOp,
    attn_norm: ElemOp,
    attn_norm_batch_bg: wgpu::BindGroup,
    /// Fused adaptive RMSNorm + A8 prepare for packed W8 wqkv.
    attn_norm_prep: Option<wgpu::BindGroup>,
    attn_norm_prep_batch_bg: Option<wgpu::BindGroup>,
    wqkv: LinearOp,
    wo: LinearOp,
    /// Fused residual-add GEMM (FP32 checkpoints only).
    wo_fused: Option<wgpu::BindGroup>,
    /// Fused residual-add W8A8 GEMM (packed W8 checkpoints only).
    wo_w8_add: Option<wgpu::BindGroup>,
    ffn_mod: LinearOp,
    ffn_mod_batch: LinearOp,
    ffn_norm: ElemOp,
    ffn_norm_batch_bg: wgpu::BindGroup,
    /// Fused adaptive RMSNorm + A8 prepare for packed W8 w1/w3.
    ffn_norm_prep: Option<wgpu::BindGroup>,
    ffn_norm_prep_batch_bg: Option<wgpu::BindGroup>,
    w1: LinearOp,
    w3: LinearOp,
    /// Fused silu(gate)*up GEMM (FP32 checkpoints only).
    w3_fused: Option<wgpu::BindGroup>,
    w2: LinearOp,
    /// Fused silu(gate)*up activation prepare for packed W8 w2.
    w2_prep_silu_mul: Option<wgpu::BindGroup>,
    /// Fused residual-add GEMM (FP32 checkpoints only).
    w2_fused: Option<wgpu::BindGroup>,
    /// Fused residual-add W8A8 GEMM (packed W8 checkpoints only).
    w2_w8_add: Option<wgpu::BindGroup>,
}

struct BlockModBatch {
    attn_mod: wgpu::Buffer,
    ffn_mod: wgpu::Buffer,
}

/// Batched per-Euler-step modulation buffers (one row per step).
struct ModBatch {
    t: wgpu::Buffer,
    temb: wgpu::Buffer,
    t_h: wgpu::Buffer,
    t1: wgpu::Buffer,
    t2: wgpu::Buffer,
    wn_cond: wgpu::Buffer,
    ada: wgpu::Buffer,
    trans_mod: wgpu::Buffer,
    blocks: Vec<BlockModBatch>,
}

struct DitOps {
    mu_proj: LinearOp,
    input_embed: ElemOp,
    proj: LinearOp,
    blocks: Vec<BlockOps>,
    rope: ElemOp,
    attention: ElemOp,
    add_hidden: ElemOp,
    silu_mul: ElemOp,
    copy_skip: Vec<ElemOp>,
    concat2: Vec<ElemOp>,
    trans_mod: LinearOp,
    trans_mod_batch: LinearOp,
    trans_norm: ElemOp,
    trans_norm_batch_bg: wgpu::BindGroup,
    concat_long: ElemOp,
    skip_linear: LinearOp,
    conv1: LinearOp,
    conv1_suffix: LinearOp,
    cond_conv: ConvOp,
    cond_conv_batch_bg: wgpu::BindGroup,
    in_layers: Vec<ConvOp>,
    gates: Vec<ElemOp>,
    gates_batch_bg: Vec<wgpu::BindGroup>,
    /// Fused WaveNet gate + A8 prepare for packed W8 res_skip.
    gates_prep: Vec<Option<wgpu::BindGroup>>,
    gates_prep_batch_bg: Vec<Option<wgpu::BindGroup>>,
    res_skip: Vec<ConvOp>,
    wn_update: ElemOp,
    wn_final_add: ElemOp,
    wn_zero: ElemOp,
    wn_pack_x: ElemOp,
    wn_unpack: ElemOp,
    in_layers_suffix: Vec<ConvOp>,
    wn_update_suffix: ElemOp,
    wn_final_add_suffix: ElemOp,
    wn_zero_suffix: ElemOp,
    res_proj: LinearOp,
    add_wn_res: ElemOp,
    silu_t1: ElemOp,
    silu_t1_batch: ElemOp,
    final_ada: LinearOp,
    final_ada_batch: LinearOp,
    final_ln: ElemOp,
    final_ln_batch_bg: wgpu::BindGroup,
    /// Fused final LayerNorm + A8 prepare for packed W8 final_linear.
    final_ln_prep: Option<wgpu::BindGroup>,
    final_ln_prep_batch_bg: Option<wgpu::BindGroup>,
    final_linear: LinearOp,
    conv2: LinearOp,
    transpose: ElemOp,
    sinusoid: ElemOp,
    sinusoid_batch: ElemOp,
    t0: LinearOp,
    t0_batch: LinearOp,
    t_out: LinearOp,
    t_out_batch: LinearOp,
    t2_first: LinearOp,
    t2_first_batch: LinearOp,
    t2_out: LinearOp,
    t2_out_batch: LinearOp,
    silu_t_h: ElemOp,
    silu_t_h_batch: ElemOp,
    build_prompt: ElemOp,
    zero_prompt: ElemOp,
    zero_mu_tail: ElemOp,
    euler: ElemOp,
    drop_prompt: ElemOp,
}

struct Buffers {
    codes: wgpu::Buffer,
    latent: wgpu::Buffer,
    sem_emb: wgpu::Buffer,
    sem_out: wgpu::Buffer,
    joined_cond: wgpu::Buffer,
    text_cond: wgpu::Buffer,
    cond_proj: wgpu::Buffer,
    lr_a: wgpu::Buffer,
    lr_b: wgpu::Buffer,
    stats: wgpu::Buffer,
    prompt_mel_src: wgpu::Buffer,
    prompt_x: wgpu::Buffer,
    x_state: wgpu::Buffer,
    mu_buf: wgpu::Buffer,
    spks: wgpu::Buffer,
    mu_proj: wgpu::Buffer,
    joined_in: wgpu::Buffer,
    hidden: wgpu::Buffer,
    normed: wgpu::Buffer,
    qkv: wgpu::Buffer,
    up: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    cat: wgpu::Buffer,
    skip_stack: Vec<wgpu::Buffer>,
    x_res: wgpu::Buffer,
    wn_cur: wgpu::Buffer,
    wn_xin: wgpu::Buffer,
    wn_acts: wgpu::Buffer,
    wn_rs: wgpu::Buffer,
    wn_out: wgpu::Buffer,
    wn_cond: wgpu::Buffer,
    res_buf: wgpu::Buffer,
    mel_time: wgpu::Buffer,
    dphi: wgpu::Buffer,
    final_mel: wgpu::Buffer,
    temb: wgpu::Buffer,
    t_h: wgpu::Buffer,
    t1: wgpu::Buffer,
    t2: wgpu::Buffer,
    mod_buf: wgpu::Buffer,
    ada: wgpu::Buffer,
}

struct Pipelines {
    gemv: wgpu::ComputePipeline,
    mod_gemv_batch: wgpu::ComputePipeline,
    gemm: wgpu::ComputePipeline,
    gemm_silu_mul: wgpu::ComputePipeline,
    gemm_add: wgpu::ComputePipeline,
    w8_prep: wgpu::ComputePipeline,
    w8_prep_silu_mul: wgpu::ComputePipeline,
    adaptive_norm_prep: wgpu::ComputePipeline,
    wn_gate_prep: wgpu::ComputePipeline,
    final_ln_prep: wgpu::ComputePipeline,
    w8_gemm: wgpu::ComputePipeline,
    w8_gemm64: wgpu::ComputePipeline,
    w8_gemm_add: wgpu::ComputePipeline,
    w8_gemm64_add: wgpu::ComputePipeline,
    w8_conv: wgpu::ComputePipeline,
    conv: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    timestep: wgpu::ComputePipeline,
    silu: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    zero: wgpu::ComputePipeline,
    copy: wgpu::ComputePipeline,
    embed: wgpu::ComputePipeline,
    concat_cond: wgpu::ComputePipeline,
    nearest: wgpu::ComputePipeline,
    gn_red: wgpu::ComputePipeline,
    gn_apply: wgpu::ComputePipeline,
    build_mu: wgpu::ComputePipeline,
    build_prompt: wgpu::ComputePipeline,
    zero_prompt: wgpu::ComputePipeline,
    input_embed: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    adaptive_norm: wgpu::ComputePipeline,
    final_ln: wgpu::ComputePipeline,
    concat2: wgpu::ComputePipeline,
    concat_long: wgpu::ComputePipeline,
    wn_gate: wgpu::ComputePipeline,
    wn_update: wgpu::ComputePipeline,
    wn_pack: wgpu::ComputePipeline,
    wn_unpack: wgpu::ComputePipeline,
    transpose_mel: wgpu::ComputePipeline,
    euler: wgpu::ComputePipeline,
    drop_prompt: wgpu::ComputePipeline,
}

// ---------------------------------------------------------------------------
// S2aGpu
// ---------------------------------------------------------------------------

/// GPU-resident S2A flow-matching model. Owns the validated host checkpoint
/// view, device copies of every weight, scratch activations and all pipelines.
pub struct S2aGpu {
    s2a: S2a,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterReport,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    _weights: Vec<wgpu::Buffer>,
    buf: Buffers,
    mod_batch: ModBatch,
    cond: CondOps,
    dit: DitOps,
    pipes: Pipelines,
    primed: Cell<bool>,
    #[cfg(test)]
    last_wn_rows: Cell<usize>,
}

mod exec;
mod setup;

#[cfg(test)]
mod tests;
