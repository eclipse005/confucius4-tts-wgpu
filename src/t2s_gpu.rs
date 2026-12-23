//! GPU-resident T2S GPT2 backend (wgpu 30, f32).
//!
//! The host-side [`crate::t2s::T2s`] remains the loader/validation snapshot and
//! the CPU host helper path (`prepare_embeds`, semantic token lookup, argmax).
//! Everything inside the 24 GPT2 blocks, `ln_f`, `final_norm`, the semantic head
//! and the per-layer KV cache are uploaded once and live on the GPU. A forward
//! pass records all dispatches without host readbacks and submits them in
//! bounded batches (8 dispatches for the first compute submit on Pascal, 64
//! afterwards), so there is no per-op synchronisation.
//!
//! Weight layout follows the GPT2 `Conv1D` checkpoint: every linear kernel reads
//! `w[k, n]` row-major. The semantic head is stored `[n, k]` on disk, so it is
//! transposed once during upload into the same `[k, n]` layout.

use std::cell::{Cell, RefCell};

use crate::config::{T2S_DIM, T2S_HEADS, T2S_SEM_VOCAB};
use crate::gpu::readback::ReadbackLabel;
use crate::gpu::shaders::{ADD_SHADER, GEMM_SHADER, GEMV_SHADER, TILED_GEMM_SHADER};
use crate::t2s::T2s;

pub use crate::gpu::device::AdapterReport;
pub use crate::gpu::shaders::validate_shader;

/// Maximum sequence length (prefill rows + cached decode positions). The
/// reference generation uses `max_length = 1520`; 2048 also covers the
/// 520-text + 1520-semantic model bounds.
pub const MAX_SEQ: usize = 2048;

const DIM: usize = T2S_DIM;
const QKV_DIM: usize = 3 * T2S_DIM;
const FF_DIM: usize = 5120;
const HEADS: usize = T2S_HEADS;
const SEM_VOCAB: usize = T2S_SEM_VOCAB;
/// Semantic head columns padded to a multiple of four so the vectorized
/// `gemv_beam4` / `tiled_gemm` kernels cover the head; the two extra columns
/// are zero weights with zero bias and are trimmed after readback.
const SEM_VOCAB_PAD: usize = SEM_VOCAB.next_multiple_of(4);

const READBACK: ReadbackLabel = ReadbackLabel {
    resource: "t2s",
    error_prefix: "",
    callback_with_source: false,
};

const LN_SHADER: &str = include_str!("shaders/t2s/ln.wgsl");

const LN_ADD_SHADER: &str = include_str!("shaders/t2s/ln_add.wgsl");

const GELU_SHADER: &str = include_str!("shaders/t2s/gelu.wgsl");

pub(crate) const GEMV_BEAM_SHADER: &str = include_str!("shaders/t2s/gemv_beam.wgsl");

const GEMV_BEAM4_SHADER: &str = include_str!("shaders/t2s/gemv_beam4.wgsl");

const GEMV_BEAM_X4_SHADER: &str = include_str!("shaders/t2s/gemv_beam_x4.wgsl");

const KV_WRITE_SHADER: &str = include_str!("shaders/t2s/kv_write.wgsl");

const ATTENTION_SHADER: &str = include_str!("shaders/t2s/attention.wgsl");

const ATTENTION_BEAM_SHADER: &str = include_str!("shaders/t2s/attention_beam.wgsl");

const W8A8_PREPARE_SHADER: &str = include_str!("shaders/shared/w8a8_prepare.wgsl");
const W8A8_GEMV_SHADER: &str = include_str!("shaders/t2s/w8a8_gemv.wgsl");
const W8A8_GEMM_SHADER: &str = include_str!("shaders/shared/w8a8_gemm.wgsl");
const W8A8_GEMM64_SHADER: &str = include_str!("shaders/shared/w8a8_gemm64.wgsl");
const W8A32_GEMV_SHADER: &str = include_str!("shaders/t2s/w8a32_gemv.wgsl");
const W8A32_GEMM_SHADER: &str = include_str!("shaders/t2s/w8a32_gemm.wgsl");

/// Number of 64-input-channel quantization groups for each T2S weight shape.
const W8A8_NG_1280: u32 = 20;
const W8A8_NG_5120: u32 = 80;
// Activation-prep workgroups cover 8 groups (512 k) each: ceil(ng / 8).
const W8A8_NB_1280: u32 = 3;
const W8A8_NB_5120: u32 = 10;

/// Every WGSL source compiled by this module, for static Naga validation.
pub const SHADERS: &[(&str, &str)] = &[
    ("t2s_layer_norm", LN_SHADER),
    ("t2s_layer_norm_add", LN_ADD_SHADER),
    ("t2s_gelu", GELU_SHADER),
    ("t2s_add", ADD_SHADER),
    ("t2s_gemv", GEMV_SHADER),
    ("t2s_gemv_beam", GEMV_BEAM_SHADER),
    ("t2s_gemv_beam4", GEMV_BEAM4_SHADER),
    ("t2s_gemv_beam_x4", GEMV_BEAM_X4_SHADER),
    ("t2s_gemm", GEMM_SHADER),
    ("t2s_tiled_gemm", TILED_GEMM_SHADER),
    ("t2s_kv_write", KV_WRITE_SHADER),
    ("t2s_attention", ATTENTION_SHADER),
    ("t2s_attention_beam", ATTENTION_BEAM_SHADER),
    ("t2s_w8a8_prepare", W8A8_PREPARE_SHADER),
    ("t2s_w8a8_gemv", W8A8_GEMV_SHADER),
    ("t2s_w8a8_gemm", W8A8_GEMM_SHADER),
    ("t2s_w8a8_gemm64", W8A8_GEMM64_SHADER),
    ("t2s_w8a32_gemv", W8A32_GEMV_SHADER),
    ("t2s_w8a32_gemm", W8A32_GEMM_SHADER),
];

#[allow(dead_code)]
struct LayerWeights {
    ln1_w: wgpu::Buffer,
    ln1_b: wgpu::Buffer,
    qkv_b: wgpu::Buffer,
    proj_b: wgpu::Buffer,
    ln2_w: wgpu::Buffer,
    ln2_b: wgpu::Buffer,
    fc_b: wgpu::Buffer,
    mlp_b: wgpu::Buffer,
}

/// FP32 GPT block weight buffers (absent on W8A8 checkpoints).
#[allow(dead_code)]
struct GptLayerWeights {
    qkv_w: wgpu::Buffer,
    proj_w: wgpu::Buffer,
    fc_w: wgpu::Buffer,
    mlp_w: wgpu::Buffer,
}

#[allow(dead_code)]
struct ModelWeights {
    layers: Vec<LayerWeights>,
    gpt: Option<Vec<GptLayerWeights>>,
    lnf_w: wgpu::Buffer,
    lnf_b: wgpu::Buffer,
    final_norm_w: wgpu::Buffer,
    final_norm_b: wgpu::Buffer,
    head_w: wgpu::Buffer,
    head_b: wgpu::Buffer,
}

/// GPU-resident grouped-int8 weight buffers for one T2S layer (shared by the
/// A8 and A32 execution paths).
#[allow(dead_code)]
struct W8LayerWeights {
    qkv_w8: wgpu::Buffer,
    qkv_sw: wgpu::Buffer,
    proj_w8: wgpu::Buffer,
    proj_sw: wgpu::Buffer,
    fc_w8: wgpu::Buffer,
    fc_sw: wgpu::Buffer,
    mlp_w8: wgpu::Buffer,
    mlp_sw: wgpu::Buffer,
}

/// Activation precision for a packed W8 checkpoint.
///
/// `A8` quantizes activations to int8 on the fly and uses `dot4I8Packed`
/// (fast; used by sampled beam search, where stochastic sampling tolerates the
/// small activation-quantization perturbation). `A32` keeps activations in
/// FP32 and dequantizes the int8 weights in-register, matching a weight-only
/// quantized model (accurate; used by deterministic greedy decoding and the
/// teacher-forced forward, where argmax over slightly shifted logits can enter
/// repetition loops).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum W8Precision {
    A8,
    A32,
}

/// Which linear projection of a GPT layer is being dispatched.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum W8Slot {
    Qkv,
    Proj,
    Fc,
    Mlp,
}

/// `A8` execution path: activation quantization kernels + dp4a GEMV/GEMM.
struct W8a8Path {
    prep_row: wgpu::ComputePipeline,
    prep_inter: wgpu::ComputePipeline,
    /// [beam_rows - 1][out_mode]: beam_rows 1..=4, out_mode 0/1.
    gemv: [[wgpu::ComputePipeline; 2]; 4],
    gemm: wgpu::ComputePipeline,
    gemm64: wgpu::ComputePipeline,
    prep_norm: wgpu::BindGroup,
    prep_proj: wgpu::BindGroup,
    prep_mlp: wgpu::BindGroup,
    qkv: Vec<wgpu::BindGroup>,
    proj: Vec<wgpu::BindGroup>,
    fc: Vec<wgpu::BindGroup>,
    mlp: Vec<wgpu::BindGroup>,
}

/// `A32` execution path: FP32 activations, weights dequantized in-register.
struct W8a32Path {
    /// [x_interleaved][beam_rows - 1][out_mode].
    gemv: [[[wgpu::ComputePipeline; 2]; 4]; 2],
    gemm: wgpu::ComputePipeline,
    qkv: Vec<wgpu::BindGroup>,
    proj: Vec<wgpu::BindGroup>,
    fc: Vec<wgpu::BindGroup>,
    mlp: Vec<wgpu::BindGroup>,
}

/// GPU-resident W8 T2S state for grouped-int8 checkpoints: one packed weight
/// copy with two activation-precision execution paths.
struct W8State {
    a8: W8a8Path,
    a32: W8a32Path,
    _a8_scales: wgpu::Buffer,
    _a8_quads: wgpu::Buffer,
    _prep_uniforms: [wgpu::Buffer; 2],
    _weights: Vec<W8LayerWeights>,
}

impl W8State {
    fn bind_group(&self, slot: W8Slot, layer: usize, precision: W8Precision) -> &wgpu::BindGroup {
        let path = match precision {
            W8Precision::A8 => (
                &self.a8.qkv[layer],
                &self.a8.proj[layer],
                &self.a8.fc[layer],
                &self.a8.mlp[layer],
            ),
            W8Precision::A32 => (
                &self.a32.qkv[layer],
                &self.a32.proj[layer],
                &self.a32.fc[layer],
                &self.a32.mlp[layer],
            ),
        };
        match slot {
            W8Slot::Qkv => path.0,
            W8Slot::Proj => path.1,
            W8Slot::Fc => path.2,
            W8Slot::Mlp => path.3,
        }
    }
}

#[allow(dead_code)]
struct Scratch {
    x: wgpu::Buffer,
    norm: wgpu::Buffer,
    qkv: wgpu::Buffer,
    attn: wgpu::Buffer,
    proj: wgpu::Buffer,
    fc: wgpu::Buffer,
    hidden: wgpu::Buffer,
    latent: wgpu::Buffer,
}

struct KvBuffers {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
}

/// Lazily allocated KV cache and bind groups for one extra beam slot. Slot 0
/// reuses the long-lived `T2sGpu::_kv` buffers (capacity `MAX_SEQ`); extra
/// slots are sized to the requested `max_length` to bound memory on 8 GB cards.
struct BeamKvSlot {
    k: Vec<wgpu::Buffer>,
    v: Vec<wgpu::Buffer>,
    // Used by the serial per-beam reference path (tests only); the batched
    // path selects slots through BeamKvGroups binding arrays.
    #[cfg_attr(not(test), allow(dead_code))]
    uniform: wgpu::Buffer,
    #[cfg_attr(not(test), allow(dead_code))]
    kv_bgs: Vec<wgpu::BindGroup>,
    #[cfg_attr(not(test), allow(dead_code))]
    attn_bgs: Vec<wgpu::BindGroup>,
}

/// Per-layer bind groups covering every beam's physical KV slot.
struct BeamKvGroups {
    attn_bgs: Vec<wgpu::BindGroup>,
}

#[derive(Debug, PartialEq, Eq)]
struct BeamSlotPlan {
    /// New logical beam index -> physical KV slot.
    next: Vec<usize>,
    /// Duplicate child suffix copies as (surviving parent slot, unused slot).
    copies: Vec<(usize, usize)>,
}

struct Uniforms {
    ln_layer: wgpu::Buffer,
    ln_final: wgpu::Buffer,
    lin_qkv: wgpu::Buffer,
    lin_proj: wgpu::Buffer,
    lin_fc: wgpu::Buffer,
    lin_mlp: wgpu::Buffer,
    lin_head: wgpu::Buffer,
    kv_attn: wgpu::Buffer,
    gelu: wgpu::Buffer,
    add: wgpu::Buffer,
}

struct Pipelines {
    ln: wgpu::ComputePipeline,
    ln_add: wgpu::ComputePipeline,
    gemv: wgpu::ComputePipeline,
    gemv_beam: [wgpu::ComputePipeline; 3],
    gemv_beam4: [wgpu::ComputePipeline; 3],
    gemv_beam4_fc: [wgpu::ComputePipeline; 3],
    gemv_beam_x4: [wgpu::ComputePipeline; 3],
    gemm: wgpu::ComputePipeline,
    tiled_gemm: wgpu::ComputePipeline,
    kv_write: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    attention_beam: Option<wgpu::ComputePipeline>,
    gelu: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
}

struct BindGroups {
    ln1: Vec<wgpu::BindGroup>,
    ln2: Vec<wgpu::BindGroup>,
    qkv: Vec<wgpu::BindGroup>,
    kv: Vec<wgpu::BindGroup>,
    attn: Vec<wgpu::BindGroup>,
    proj: Vec<wgpu::BindGroup>,
    fc: Vec<wgpu::BindGroup>,
    mlp: Vec<wgpu::BindGroup>,
    ln1_add: Vec<wgpu::BindGroup>,
    ln2_add: Vec<wgpu::BindGroup>,
    lnf_add: wgpu::BindGroup,
    lnf: wgpu::BindGroup,
    final_norm: wgpu::BindGroup,
    gelu: wgpu::BindGroup,
    add: wgpu::BindGroup,
}

/// Result of a teacher-forced or prefill forward pass.
pub struct ForwardOutput {
    /// Post-`ln_f` hidden states `[rows, 1280]`.
    pub hidden: Option<Vec<f32>>,
    /// Post-`final_norm` + `semantic_head` logits `[logit_rows, 8194]`.
    pub logits: Option<Vec<f32>>,
}

/// GPU-resident T2S GPT2. Owns the validated host checkpoint view and the
/// device copies of every GPT2 weight, scratch buffer and KV cache.
pub struct T2sGpu {
    t2s: T2s,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterReport,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    _weights: ModelWeights,
    scratch: Scratch,
    _kv: Vec<KvBuffers>,
    kv_bgl: wgpu::BindGroupLayout,
    attn_bgl: wgpu::BindGroupLayout,
    attn_beam_bgl: Option<wgpu::BindGroupLayout>,
    uniforms: Uniforms,
    beam_params: wgpu::Buffer,
    logits_staging: wgpu::Buffer,
    /// Semantic-head output scratch, grown on demand from 4 rows (the beam
    /// decode width) when a forward asks for more rows.
    logits_buf: RefCell<wgpu::Buffer>,
    logits_cap_rows: Cell<usize>,
    head_bg: RefCell<wgpu::BindGroup>,
    lin_ln_bgl: wgpu::BindGroupLayout,
    _pipes: Pipelines,
    w8: Option<W8State>,
    bgs: BindGroups,
    primed: Cell<bool>,
}

impl T2sGpu {
    /// The adapter actually in use.
    pub fn adapter(&self) -> &AdapterReport {
        &self.adapter
    }

    pub fn describe(&self) -> String {
        self.adapter.summary()
    }

    /// The validated host T2S model, for `prepare_embeds` / text / speaker
    /// helpers that remain on the host.
    pub fn model(&self) -> &T2s {
        &self.t2s
    }
}

mod cache;
mod decode;
mod forward;
mod load;

#[cfg(test)]
mod tests;
