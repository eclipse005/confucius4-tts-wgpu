//! GPU-resident CAMPPlus speaker/style encoder (wgpu 30, f32, Vulkan).
//!
//! Mirrors [`crate::spk::CAMPPlus`] exactly: FCM (Conv2d + BatchNorm + ReLU and
//! four BasicResBlocks), TDNN, three CAM densnet blocks with CAM context/mask,
//! transition layers, statistics pooling and the final 192-d dense layer.
//! Every weight is uploaded once in its native PyTorch layout and every
//! activation is channel-major `[channels, time]` on the GPU. BatchNorm is kept
//! as the exact eval-mode affine `(x - mean) * inv_std * gamma + beta` rather
//! than folded, matching the CPU reference's operation order. Only the final
//! 192-value style vector is read back.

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
use crate::gpu::shaders::validate_shader;
use crate::gpu::upload::BulkUploader;
use crate::spk::{CAMPPlus, SPK_EMBED_DIM, SPK_FEAT_DIM};

const FEAT: usize = SPK_FEAT_DIM;
const EMBED: usize = SPK_EMBED_DIM;
const GROWTH: usize = 32;
const BN_CHANNELS: usize = 128;
const INIT_CHANNELS: usize = 128;
const BN_EPS: f32 = 1e-5;
/// Maximum CAMPPlus fbank frame count (the 16 kHz frame-10 ms stream).
pub(crate) const CAMP_MAX_FRAMES: usize = 4096;
/// Maximum post-TDNN CAMPPlus time length (ceil(CAMP_MAX_FRAMES / 2)).
pub(crate) const CAMP_MAX_T: usize = 2048;
const MAX_FRAMES: usize = CAMP_MAX_FRAMES;
const MAX_T: usize = CAMP_MAX_T;
const MAX_C: usize = 1024;

const READBACK: ReadbackLabel = ReadbackLabel {
    resource: "prompt",
    error_prefix: "prompt ",
    callback_with_source: true,
};

// ---------------------------------------------------------------------------
// WGSL shaders
// ---------------------------------------------------------------------------

const CONV2D_SHADER: &str = include_str!("shaders/spk/conv2d.wgsl");

const CONV1D_SHADER: &str = include_str!("shaders/spk/conv1d.wgsl");

const LINEAR_SHADER: &str = include_str!("shaders/spk/linear.wgsl");

const BN_SHADER: &str = include_str!("shaders/spk/bn.wgsl");

const SIGMOID_SHADER: &str = include_str!("shaders/spk/sigmoid.wgsl");

const ADD_SHADER: &str = include_str!("shaders/spk/add.wgsl");

const MUL_SHADER: &str = include_str!("shaders/spk/mul.wgsl");

const CONTEXT_SHADER: &str = include_str!("shaders/spk/context.wgsl");

const STATS_SHADER: &str = include_str!("shaders/spk/stats.wgsl");

const COPY_SHADER: &str = include_str!("shaders/spk/copy.wgsl");

/// Every WGSL source compiled by this module, for static Naga validation.
pub const SHADERS: &[(&str, &str)] = &[
    ("spk_conv2d", CONV2D_SHADER),
    ("spk_conv1d", CONV1D_SHADER),
    ("spk_linear", LINEAR_SHADER),
    ("spk_bn", BN_SHADER),
    ("spk_sigmoid", SIGMOID_SHADER),
    ("spk_add", ADD_SHADER),
    ("spk_mul", MUL_SHADER),
    ("spk_context", CONTEXT_SHADER),
    ("spk_stats", STATS_SHADER),
    ("spk_copy", COPY_SHADER),
];

pub fn validate_spk_gpu_shader(name: &str, wgsl: &str) -> Result<u32> {
    validate_shader(name, wgsl)
}

// ---------------------------------------------------------------------------
// Mix in Naga source helper from the extended shader list (kept separate so
// the regular tests validate every shader).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum TimeBase {
    Frames,
    T,
    One,
}

fn time_count(base: TimeBase, frames: usize, t: usize) -> usize {
    match base {
        TimeBase::Frames => frames,
        TimeBase::T => t,
        TimeBase::One => 1,
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct Conv1dW {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

struct Conv2dW {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    pad: usize,
}

struct BnW {
    mean: wgpu::Buffer,
    inv_std: wgpu::Buffer,
    gamma: wgpu::Buffer,
    beta: wgpu::Buffer,
    channels: usize,
}

struct ResBlockW {
    conv1: Conv2dW,
    bn1: BnW,
    conv2: Conv2dW,
    bn2: BnW,
    shortcut: Option<(Conv2dW, BnW)>,
}

struct FcmW {
    conv1: Conv2dW,
    bn1: BnW,
    layer1: Vec<ResBlockW>,
    layer2: Vec<ResBlockW>,
    conv2: Conv2dW,
    bn2: BnW,
}

struct CamLayerW {
    bn1: BnW,
    linear1: Conv1dW,
    bn2: BnW,
    linear_local: Conv1dW,
    cam1: Conv1dW,
    cam2: Conv1dW,
}

struct CamBlockW {
    layers: Vec<CamLayerW>,
}

struct TransitW {
    bn: BnW,
    linear: Conv1dW,
}

struct SpkWeights {
    fcm: FcmW,
    tdnn: Conv1dW,
    tdnn_bn: BnW,
    blocks: Vec<CamBlockW>,
    transits: Vec<TransitW>,
    out_bn: BnW,
    dense: Conv1dW,
    dense_bn: BnW,
    _zero_bias: wgpu::Buffer,
}

fn upload_tensor(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    name: &str,
    shape: &[usize],
) -> Result<wgpu::Buffer> {
    let view = weights
        .get(name)
        .with_context(|| format!("spk-gpu: missing tensor {name}"))?;
    if view.shape != shape {
        bail!(
            "spk-gpu: {name} has shape {:?}, expected {shape:?}",
            view.shape
        );
    }
    Ok(up.push(name, view.data))
}

fn upload_bn(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    channels: usize,
    affine: bool,
) -> Result<BnW> {
    let mean = upload_tensor(
        up,
        weights,
        &format!("{prefix}.running_mean"),
        &[channels],
    )?;
    let var_name = format!("{prefix}.running_var");
    let var = weights
        .get(&var_name)
        .with_context(|| format!("spk-gpu: missing tensor {var_name}"))?;
    if var.shape != [channels] {
        bail!(
            "spk-gpu: {var_name} has shape {:?}, expected [{channels}]",
            var.shape
        );
    }
    let inv: Vec<f32> = var
        .data
        .iter()
        .map(|&v| 1.0 / (v + BN_EPS).sqrt())
        .collect();
    let inv_std = up.push(&format!("{prefix}.inv_std"), &inv);
    let gamma = if affine {
        upload_tensor(
            up,
            weights,
            &format!("{prefix}.weight"),
            &[channels],
        )?
    } else {
        let ones = vec![1.0f32; channels];
        up.push(&format!("{prefix}.ones"), &ones)
    };
    let beta = if affine {
        upload_tensor(
            up,
            weights,
            &format!("{prefix}.bias"),
            &[channels],
        )?
    } else {
        let zeros = vec![0.0f32; channels];
        up.push(&format!("{prefix}.zeros"), &zeros)
    };
    Ok(BnW {
        mean,
        inv_std,
        gamma,
        beta,
        channels,
    })
}

fn upload_conv1d(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    bias: bool,
    zero_bias: &wgpu::Buffer,
) -> Result<Conv1dW> {
    let w = upload_tensor(
        up,
        weights,
        &format!("{prefix}.weight"),
        &[cout, cin, ks],
    )?;
    let b = if bias {
        upload_tensor(up, weights, &format!("{prefix}.bias"), &[cout])?
    } else {
        zero_bias.clone()
    };
    Ok(Conv1dW {
        w,
        b,
        cin,
        cout,
        ks,
        stride,
        pad,
        dilation,
    })
}

fn upload_conv2d(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    pad: usize,
    bias: bool,
    zero_bias: &wgpu::Buffer,
) -> Result<Conv2dW> {
    let w = upload_tensor(
        up,
        weights,
        &format!("{prefix}.weight"),
        &[cout, cin, kh, kw],
    )?;
    let b = if bias {
        upload_tensor(up, weights, &format!("{prefix}.bias"), &[cout])?
    } else {
        zero_bias.clone()
    };
    Ok(Conv2dW {
        w,
        b,
        cin,
        cout,
        kh,
        kw,
        stride_h,
        pad,
    })
}

fn load_resblock(
    up: &mut BulkUploader<'_>,
    weights: &crate::weights::Weights,
    prefix: &str,
    in_planes: usize,
    planes: usize,
    stride: usize,
    zero_bias: &wgpu::Buffer,
) -> Result<ResBlockW> {
    let conv1 = upload_conv2d(
        up,
        weights,
        &format!("{prefix}.conv1"),
        in_planes,
        planes,
        3,
        3,
        stride,
        1,
        false,
        zero_bias,
    )?;
    let bn1 = upload_bn(up, weights, &format!("{prefix}.bn1"), planes, true)?;
    let conv2 = upload_conv2d(
        up,
        weights,
        &format!("{prefix}.conv2"),
        planes,
        planes,
        3,
        3,
        1,
        1,
        false,
        zero_bias,
    )?;
    let bn2 = upload_bn(up, weights, &format!("{prefix}.bn2"), planes, true)?;
    let shortcut = if stride != 1 || in_planes != planes {
        let conv = upload_conv2d(
            up,
            weights,
            &format!("{prefix}.shortcut.0"),
            in_planes,
            planes,
            1,
            1,
            stride,
            0,
            false,
            zero_bias,
        )?;
        let bn = upload_bn(up, weights, &format!("{prefix}.shortcut.1"), planes, true)?;
        Some((conv, bn))
    } else {
        None
    };
    Ok(ResBlockW {
        conv1,
        bn1,
        conv2,
        bn2,
        shortcut,
    })
}

fn load_spk_weights(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    spk: &CAMPPlus,
) -> Result<SpkWeights> {
    let weights = spk.weights();
    let mut up = BulkUploader::new(device, queue);
    let zero = vec![0.0f32; 4096];
    let zero_bias = up.push("spk.zero_bias", &zero);
    drop(zero);

    let conv1 = upload_conv2d(
        &mut up,
        weights,
        "head.conv1",
        1,
        32,
        3,
        3,
        1,
        1,
        false,
        &zero_bias,
    )?;
    let bn1 = upload_bn(&mut up, weights, "head.bn1", 32, true)?;
    let layer1 = vec![
        load_resblock(&mut up, weights, "head.layer1.0", 32, 32, 2, &zero_bias)?,
        load_resblock(&mut up, weights, "head.layer1.1", 32, 32, 1, &zero_bias)?,
    ];
    let layer2 = vec![
        load_resblock(&mut up, weights, "head.layer2.0", 32, 32, 2, &zero_bias)?,
        load_resblock(&mut up, weights, "head.layer2.1", 32, 32, 1, &zero_bias)?,
    ];
    let conv2 = upload_conv2d(
        &mut up,
        weights,
        "head.conv2",
        32,
        32,
        3,
        3,
        2,
        1,
        false,
        &zero_bias,
    )?;
    let bn2 = upload_bn(&mut up, weights, "head.bn2", 32, true)?;
    let fcm = FcmW {
        conv1,
        bn1,
        layer1,
        layer2,
        conv2,
        bn2,
    };

    let tdnn = upload_conv1d(
        &mut up,
        weights,
        "xvector.tdnn.linear",
        320,
        INIT_CHANNELS,
        5,
        2,
        2,
        1,
        false,
        &zero_bias,
    )?;
    let tdnn_bn = upload_bn(
        &mut up,
        weights,
        "xvector.tdnn.nonlinear.batchnorm",
        INIT_CHANNELS,
        true,
    )?;

    let mut channels = INIT_CHANNELS;
    let mut blocks = Vec::with_capacity(3);
    let mut transits = Vec::with_capacity(3);
    let configs = [(12usize, 1usize), (24, 2), (16, 2)];
    for (bi, (num_layers, dilation)) in configs.into_iter().enumerate() {
        let block_idx = bi + 1;
        let mut layers = Vec::with_capacity(num_layers);
        let mut in_ch = channels;
        for li in 0..num_layers {
            let p = format!("xvector.block{block_idx}.tdnnd{}", li + 1);
            let bn1 = upload_bn(
                &mut up,
                weights,
                &format!("{p}.nonlinear1.batchnorm"),
                in_ch,
                true,
            )?;
            let linear1 = upload_conv1d(
                &mut up,
                weights,
                &format!("{p}.linear1"),
                in_ch,
                BN_CHANNELS,
                1,
                1,
                0,
                1,
                false,
                &zero_bias,
            )?;
            let bn2 = upload_bn(
                &mut up,
                weights,
                &format!("{p}.nonlinear2.batchnorm"),
                BN_CHANNELS,
                true,
            )?;
            let linear_local = upload_conv1d(
                &mut up,
                weights,
                &format!("{p}.cam_layer.linear_local"),
                BN_CHANNELS,
                GROWTH,
                3,
                1,
                dilation,
                dilation,
                false,
                &zero_bias,
            )?;
            let cam1 = upload_conv1d(
                &mut up,
                weights,
                &format!("{p}.cam_layer.linear1"),
                BN_CHANNELS,
                BN_CHANNELS / 2,
                1,
                1,
                0,
                1,
                true,
                &zero_bias,
            )?;
            let cam2 = upload_conv1d(
                &mut up,
                weights,
                &format!("{p}.cam_layer.linear2"),
                BN_CHANNELS / 2,
                GROWTH,
                1,
                1,
                0,
                1,
                true,
                &zero_bias,
            )?;
            layers.push(CamLayerW {
                bn1,
                linear1,
                bn2,
                linear_local,
                cam1,
                cam2,
            });
            in_ch += GROWTH;
        }
        blocks.push(CamBlockW { layers });
        channels += num_layers * GROWTH;
        let bn = upload_bn(
            &mut up,
            weights,
            &format!("xvector.transit{block_idx}.nonlinear.batchnorm"),
            channels,
            true,
        )?;
        let linear = upload_conv1d(
            &mut up,
            weights,
            &format!("xvector.transit{block_idx}.linear"),
            channels,
            channels / 2,
            1,
            1,
            0,
            1,
            false,
            &zero_bias,
        )?;
        transits.push(TransitW { bn, linear });
        channels /= 2;
    }
    if channels != 512 {
        bail!("spk-gpu: unexpected final CAMPPlus channel count {channels}, expected 512");
    }
    let out_bn = upload_bn(
        &mut up,
        weights,
        "xvector.out_nonlinear.batchnorm",
        channels,
        true,
    )?;
    let dense = upload_conv1d(
        &mut up,
        weights,
        "xvector.dense.linear",
        channels * 2,
        EMBED,
        1,
        1,
        0,
        1,
        false,
        &zero_bias,
    )?;
    let dense_bn = upload_bn(
        &mut up,
        weights,
        "xvector.dense.nonlinear.batchnorm",
        EMBED,
        false,
    )?;

    up.flush();
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow::anyhow!("poll after spk weight upload: {e:?}"))?;

    Ok(SpkWeights {
        fcm,
        tdnn,
        tdnn_bn,
        blocks,
        transits,
        out_bn,
        dense,
        dense_bn,
        _zero_bias: zero_bias,
    })
}

// ---------------------------------------------------------------------------
// Device op wrappers
// ---------------------------------------------------------------------------

struct Conv2dOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    cin: usize,
    cout: usize,
    h_in: usize,
    h_out: usize,
    kh: usize,
    kw: usize,
    pad: usize,
    stride_h: usize,
    relu: u32,
}

struct Conv1dOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    /// Alternate shared-matrix bindings for pointwise 1x1 layers:
    /// (uniform, bind group with x = weights and w = activations).
    gemm: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    relu: u32,
}

struct BnOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    channels: usize,
    per_frame: usize,
    base: TimeBase,
    relu: u32,
}

struct ElemOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    len_factor: usize,
    base: TimeBase,
}

struct AddOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    len_factor: usize,
    base: TimeBase,
    relu: u32,
}

struct CopyOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    len_factor: usize,
    dst_factor: usize,
    base: TimeBase,
}

struct ContextOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    channels: usize,
}

struct StatsOp {
    uniform: wgpu::Buffer,
    bg: wgpu::BindGroup,
    channels: usize,
}

fn conv2d_out_h(w: &Conv2dW, h_in: usize) -> usize {
    (h_in + 2 * w.pad - w.kh) / w.stride_h + 1
}

fn mk_conv2d(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &Conv2dW,
    h_in: usize,
    y: &wgpu::Buffer,
    relu: u32,
) -> Conv2dOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, &w.w, &w.b, y]);
    Conv2dOp {
        uniform,
        bg,
        cin: w.cin,
        cout: w.cout,
        h_in,
        h_out: conv2d_out_h(w, h_in),
        kh: w.kh,
        kw: w.kw,
        pad: w.pad,
        stride_h: w.stride_h,
        relu,
    }
}

fn mk_conv1d(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &Conv1dW,
    y: &wgpu::Buffer,
    relu: u32,
) -> Conv1dOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, &w.w, &w.b, y]);
    let gemm = (w.ks == 1 && w.stride == 1 && w.pad == 0 && w.dilation == 1).then(|| {
        let u = uniform_op_buffer(device, &format!("{label}.gemm.u"));
        let gbg = make_bind_group(
            device,
            layout,
            &format!("{label}.gemm"),
            &[&u, &w.w, x, &w.b, y],
        );
        (u, gbg)
    });
    Conv1dOp {
        uniform,
        bg,
        gemm,
        cin: w.cin,
        cout: w.cout,
        ks: w.ks,
        stride: w.stride,
        pad: w.pad,
        dilation: w.dilation,
        relu,
    }
}

fn mk_bn(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    w: &BnW,
    per_frame: usize,
    base: TimeBase,
    relu: u32,
) -> BnOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(
        device,
        layout,
        label,
        &[
            &uniform,
            x,
            &w.mean,
            &w.inv_std,
            &w.gamma,
            &w.beta,
            y,
        ],
    );
    BnOp {
        uniform,
        bg,
        channels: w.channels,
        per_frame,
        base,
        relu,
    }
}

fn mk_elem(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
    len_factor: usize,
    base: TimeBase,
) -> ElemOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let mut all: Vec<&wgpu::Buffer> = Vec::with_capacity(buffers.len() + 1);
    all.push(&uniform);
    all.extend_from_slice(buffers);
    let bg = make_bind_group(device, layout, label, &all);
    ElemOp {
        uniform,
        bg,
        len_factor,
        base,
    }
}

fn mk_add(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    len_factor: usize,
    base: TimeBase,
    relu: u32,
) -> AddOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, a, b]);
    AddOp {
        uniform,
        bg,
        len_factor,
        base,
        relu,
    }
}

fn mk_copy(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    len_factor: usize,
    dst_factor: usize,
    base: TimeBase,
) -> CopyOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, src, dst]);
    CopyOp {
        uniform,
        bg,
        len_factor,
        dst_factor,
        base,
    }
}

fn mk_context(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    channels: usize,
) -> ContextOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, y]);
    ContextOp {
        uniform,
        bg,
        channels,
    }
}

fn mk_stats(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    channels: usize,
) -> StatsOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, y]);
    StatsOp {
        uniform,
        bg,
        channels,
    }
}

struct SpkPipes {
    conv2d: wgpu::ComputePipeline,
    conv1d: wgpu::ComputePipeline,
    linear: wgpu::ComputePipeline,
    bn: wgpu::ComputePipeline,
    sigmoid: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    mul: wgpu::ComputePipeline,
    context: wgpu::ComputePipeline,
    stats: wgpu::ComputePipeline,
    copy: wgpu::ComputePipeline,
}

struct Scratch {
    fcm_in: wgpu::Buffer,
    fcm: [wgpu::Buffer; 4],
    block: [wgpu::Buffer; 2],
    bn_out: wgpu::Buffer,
    lin1: wgpu::Buffer,
    lin1_act: wgpu::Buffer,
    local: wgpu::Buffer,
    context: wgpu::Buffer,
    cam1: wgpu::Buffer,
    mask: wgpu::Buffer,
    stats: wgpu::Buffer,
    style_raw: wgpu::Buffer,
    style: wgpu::Buffer,
}

struct FcmOps {
    conv1: Conv2dOp,
    bn1: BnOp,
    layer1: Vec<ResBlockOps>,
    layer2: Vec<ResBlockOps>,
    conv2: Conv2dOp,
    bn2: BnOp,
}

struct ResBlockOps {
    conv1: Conv2dOp,
    bn1: BnOp,
    conv2: Conv2dOp,
    bn2: BnOp,
    shortcut: Option<(Conv2dOp, BnOp)>,
    add: AddOp,
}

struct CamLayerOps {
    bn1: BnOp,
    linear1: Conv1dOp,
    bn2: BnOp,
    linear_local: Conv1dOp,
    context: ContextOp,
    cam1: Conv1dOp,
    cam2: Conv1dOp,
    sigmoid: ElemOp,
    mul: ElemOp,
    copy_block: CopyOp,
    copy_y: CopyOp,
}

struct CamBlockOps {
    layers: Vec<CamLayerOps>,
}

struct TransitOps {
    bn: BnOp,
    linear: Conv1dOp,
}

struct SpkOps {
    fcm: FcmOps,
    tdnn: Conv1dOp,
    tdnn_bn: BnOp,
    blocks: Vec<CamBlockOps>,
    transits: Vec<TransitOps>,
    out_bn: BnOp,
    stats: StatsOp,
    dense: Conv1dOp,
    dense_bn: BnOp,
}

/// GPU-resident CAMPPlus style encoder.
pub struct SpkGpu {
    _spk: CAMPPlus,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterReport,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    _weights: SpkWeights,
    scratch: Scratch,
    ops: SpkOps,
    pipes: SpkPipes,
    primed: Cell<bool>,
}

impl SpkGpu {
    /// Open the Vulkan adapter (`None` = first discrete GPU) and upload the
    /// whole CAMPPlus speaker encoder.
    pub fn load(model_path: &Path, device_spec: Option<&str>) -> Result<Self> {
        let dev = open_device(device_spec)?;
        let spk = CAMPPlus::load(model_path)?;
        let weights = load_spk_weights(&dev.device, &dev.queue, &spk)?;
        let device = &dev.device;

        let mk = |elems: usize, label: &str| storage_buffer(device, elems, label);
        let fcm_size = 32 * FEAT * MAX_FRAMES;
        let block_size = MAX_C * MAX_T;
        let scratch = Scratch {
            fcm_in: mk(FEAT * MAX_FRAMES, "spk.fcm_in"),
            fcm: [
                mk(fcm_size, "spk.fcm0"),
                mk(fcm_size, "spk.fcm1"),
                mk(fcm_size, "spk.fcm2"),
                mk(fcm_size, "spk.fcm3"),
            ],
            block: [
                mk(block_size, "spk.block0"),
                mk(block_size, "spk.block1"),
            ],
            bn_out: mk(block_size, "spk.bn_out"),
            lin1: mk(BN_CHANNELS * MAX_T, "spk.lin1"),
            lin1_act: mk(BN_CHANNELS * MAX_T, "spk.lin1_act"),
            local: mk(GROWTH * MAX_T, "spk.local"),
            context: mk(BN_CHANNELS * MAX_T, "spk.context"),
            cam1: mk((BN_CHANNELS / 2) * MAX_T, "spk.cam1"),
            mask: mk(GROWTH * MAX_T, "spk.mask"),
            stats: mk(2 * MAX_C, "spk.stats"),
            style_raw: mk(EMBED, "spk.style_raw"),
            style: mk(EMBED, "spk.style"),
        };

        use BindingKind::{Read as R, Uniform as U, Write as W};
        let lay_conv = make_layout(device, "spk.conv", &[U, R, R, R, W]);
        let lay_bn = make_layout(device, "spk.bn", &[U, R, R, R, R, R, W]);
        let lay_unary = make_layout(device, "spk.unary", &[U, W]);
        let lay_rw_r = make_layout(device, "spk.rw_r", &[U, W, R]);
        let lay_r_w = make_layout(device, "spk.r_w", &[U, R, W]);

        let pl_conv = make_pipeline_layout(device, "spk.pl.conv", &lay_conv);
        let pl_bn = make_pipeline_layout(device, "spk.pl.bn", &lay_bn);
        let pl_unary = make_pipeline_layout(device, "spk.pl.unary", &lay_unary);
        let pl_rw_r = make_pipeline_layout(device, "spk.pl.rw_r", &lay_rw_r);
        let pl_r_w = make_pipeline_layout(device, "spk.pl.r_w", &lay_r_w);

        let pipes = SpkPipes {
            conv2d: make_pipeline(device, "spk.conv2d", CONV2D_SHADER, &pl_conv),
            conv1d: make_pipeline(device, "spk.conv1d", CONV1D_SHADER, &pl_conv),
            linear: make_pipeline(device, "spk.linear", LINEAR_SHADER, &pl_conv),
            bn: make_pipeline(device, "spk.bn", BN_SHADER, &pl_bn),
            sigmoid: make_pipeline(device, "spk.sigmoid", SIGMOID_SHADER, &pl_unary),
            add: make_pipeline(device, "spk.add", ADD_SHADER, &pl_rw_r),
            mul: make_pipeline(device, "spk.mul", MUL_SHADER, &pl_rw_r),
            context: make_pipeline(device, "spk.context", CONTEXT_SHADER, &pl_r_w),
            stats: make_pipeline(device, "spk.stats", STATS_SHADER, &pl_r_w),
            copy: make_pipeline(device, "spk.copy", COPY_SHADER, &pl_r_w),
        };

        // ---- FCM ----
        let fw = &weights.fcm;
        let f = &scratch.fcm;
        let conv1 = mk_conv2d(
            device,
            &lay_conv,
            "spk.fcm.conv1",
            &scratch.fcm_in,
            &fw.conv1,
            FEAT,
            &f[0],
            0,
        );
        let bn1 = mk_bn(
            device,
            &lay_bn,
            "spk.fcm.bn1",
            &f[0],
            &f[1],
            &fw.bn1,
            FEAT,
            TimeBase::Frames,
            1,
        );

        let build_res = |w: &ResBlockW,
                         in_idx: usize,
                         out_idx: usize,
                         b_idx: usize,
                         c_idx: usize,
                         h_in: usize,
                         label: &str|
         -> ResBlockOps {
            let conv1 = mk_conv2d(
                device,
                &lay_conv,
                &format!("{label}.conv1"),
                &f[in_idx],
                &w.conv1,
                h_in,
                &f[out_idx],
                0,
            );
            let h_out = conv1.h_out;
            let bn1 = mk_bn(
                device,
                &lay_bn,
                &format!("{label}.bn1"),
                &f[out_idx],
                &f[b_idx],
                &w.bn1,
                h_out,
                TimeBase::Frames,
                1,
            );
            let conv2 = mk_conv2d(
                device,
                &lay_conv,
                &format!("{label}.conv2"),
                &f[b_idx],
                &w.conv2,
                h_out,
                &f[c_idx],
                0,
            );
            let bn2 = mk_bn(
                device,
                &lay_bn,
                &format!("{label}.bn2"),
                &f[c_idx],
                &f[out_idx],
                &w.bn2,
                h_out,
                TimeBase::Frames,
                0,
            );
            let shortcut = match &w.shortcut {
                Some((sc, sb)) => {
                    let sc_op = mk_conv2d(
                        device,
                        &lay_conv,
                        &format!("{label}.shortcut.conv"),
                        &f[in_idx],
                        sc,
                        h_in,
                        &f[b_idx],
                        0,
                    );
                    let sb_op = mk_bn(
                        device,
                        &lay_bn,
                        &format!("{label}.shortcut.bn"),
                        &f[b_idx],
                        &f[c_idx],
                        sb,
                        h_out,
                        TimeBase::Frames,
                        0,
                    );
                    Some((sc_op, sb_op))
                }
                None => None,
            };
            let add = if shortcut.is_some() {
                mk_add(
                    device,
                    &lay_rw_r,
                    &format!("{label}.add"),
                    &f[out_idx],
                    &f[c_idx],
                    32 * h_out,
                    TimeBase::Frames,
                    1,
                )
            } else {
                mk_add(
                    device,
                    &lay_rw_r,
                    &format!("{label}.add"),
                    &f[out_idx],
                    &f[in_idx],
                    32 * h_out,
                    TimeBase::Frames,
                    1,
                )
            };
            ResBlockOps {
                conv1,
                bn1,
                conv2,
                bn2,
                shortcut,
                add,
            }
        };

        let l1_0 = build_res(&fw.layer1[0], 1, 0, 2, 3, FEAT, "spk.l1.0");
        let l1_1 = build_res(&fw.layer1[1], 0, 1, 2, 3, 40, "spk.l1.1");
        let l2_0 = build_res(&fw.layer2[0], 1, 0, 2, 3, 40, "spk.l2.0");
        let l2_1 = build_res(&fw.layer2[1], 0, 1, 2, 3, 20, "spk.l2.1");
        let head_conv2 = mk_conv2d(
            device,
            &lay_conv,
            "spk.fcm.conv2",
            &f[1],
            &fw.conv2,
            20,
            &f[0],
            0,
        );
        let head_bn2 = mk_bn(
            device,
            &lay_bn,
            "spk.fcm.bn2",
            &f[0],
            &f[2],
            &fw.bn2,
            10,
            TimeBase::Frames,
            1,
        );
        let fcm_ops = FcmOps {
            conv1,
            bn1,
            layer1: vec![l1_0, l1_1],
            layer2: vec![l2_0, l2_1],
            conv2: head_conv2,
            bn2: head_bn2,
        };

        // ---- TDNN + dense blocks ----
        let tdnn = mk_conv1d(
            device,
            &lay_conv,
            "spk.tdnn",
            &f[2],
            &weights.tdnn,
            &scratch.block[1],
            0,
        );
        let tdnn_bn = mk_bn(
            device,
            &lay_bn,
            "spk.tdnn.bn",
            &scratch.block[1],
            &scratch.block[0],
            &weights.tdnn_bn,
            1,
            TimeBase::T,
            1,
        );

        let mut cur = 0usize;
        let mut next = 1usize;
        let mut channels = INIT_CHANNELS;
        let mut blocks_ops = Vec::with_capacity(3);
        let mut transits_ops = Vec::with_capacity(3);
        for (bi, block) in weights.blocks.iter().enumerate() {
            let mut layers = Vec::with_capacity(block.layers.len());
            let mut in_ch = channels;
            for (li, layer) in block.layers.iter().enumerate() {
                let label = format!("spk.b{bi}.l{li}");
                let bn1 = mk_bn(
                    device,
                    &lay_bn,
                    &format!("{label}.bn1"),
                    &scratch.block[cur],
                    &scratch.bn_out,
                    &layer.bn1,
                    1,
                    TimeBase::T,
                    1,
                );
                let linear1 = mk_conv1d(
                    device,
                    &lay_conv,
                    &format!("{label}.linear1"),
                    &scratch.bn_out,
                    &layer.linear1,
                    &scratch.lin1,
                    0,
                );
                let bn2 = mk_bn(
                    device,
                    &lay_bn,
                    &format!("{label}.bn2"),
                    &scratch.lin1,
                    &scratch.lin1_act,
                    &layer.bn2,
                    1,
                    TimeBase::T,
                    1,
                );
                let linear_local = mk_conv1d(
                    device,
                    &lay_conv,
                    &format!("{label}.local"),
                    &scratch.lin1_act,
                    &layer.linear_local,
                    &scratch.local,
                    0,
                );
                let context = mk_context(
                    device,
                    &lay_r_w,
                    &format!("{label}.context"),
                    &scratch.lin1_act,
                    &scratch.context,
                    BN_CHANNELS,
                );
                let cam1 = mk_conv1d(
                    device,
                    &lay_conv,
                    &format!("{label}.cam1"),
                    &scratch.context,
                    &layer.cam1,
                    &scratch.cam1,
                    1,
                );
                let cam2 = mk_conv1d(
                    device,
                    &lay_conv,
                    &format!("{label}.cam2"),
                    &scratch.cam1,
                    &layer.cam2,
                    &scratch.mask,
                    0,
                );
                let sigmoid = mk_elem(
                    device,
                    &lay_unary,
                    &format!("{label}.sigmoid"),
                    &[&scratch.mask],
                    GROWTH,
                    TimeBase::T,
                );
                let mul = mk_elem(
                    device,
                    &lay_rw_r,
                    &format!("{label}.mul"),
                    &[&scratch.local, &scratch.mask],
                    GROWTH,
                    TimeBase::T,
                );
                let copy_block = mk_copy(
                    device,
                    &lay_r_w,
                    &format!("{label}.copy_cur"),
                    &scratch.block[cur],
                    &scratch.block[next],
                    in_ch,
                    0,
                    TimeBase::T,
                );
                let copy_y = mk_copy(
                    device,
                    &lay_r_w,
                    &format!("{label}.copy_y"),
                    &scratch.local,
                    &scratch.block[next],
                    GROWTH,
                    in_ch,
                    TimeBase::T,
                );
                layers.push(CamLayerOps {
                    bn1,
                    linear1,
                    bn2,
                    linear_local,
                    context,
                    cam1,
                    cam2,
                    sigmoid,
                    mul,
                    copy_block,
                    copy_y,
                });
                std::mem::swap(&mut cur, &mut next);
                in_ch += GROWTH;
            }
            blocks_ops.push(CamBlockOps { layers });
            channels += block.layers.len() * GROWTH;
            let transit = &weights.transits[bi];
            let bn = mk_bn(
                device,
                &lay_bn,
                &format!("spk.transit{bi}.bn"),
                &scratch.block[cur],
                &scratch.bn_out,
                &transit.bn,
                1,
                TimeBase::T,
                1,
            );
            let linear = mk_conv1d(
                device,
                &lay_conv,
                &format!("spk.transit{bi}.linear"),
                &scratch.bn_out,
                &transit.linear,
                &scratch.block[next],
                0,
            );
            transits_ops.push(TransitOps { bn, linear });
            channels /= 2;
            std::mem::swap(&mut cur, &mut next);
        }

        let out_bn = mk_bn(
            device,
            &lay_bn,
            "spk.out_bn",
            &scratch.block[cur],
            &scratch.bn_out,
            &weights.out_bn,
            1,
            TimeBase::T,
            1,
        );
        let stats = mk_stats(
            device,
            &lay_r_w,
            "spk.stats",
            &scratch.bn_out,
            &scratch.stats,
            channels,
        );
        let dense = mk_conv1d(
            device,
            &lay_conv,
            "spk.dense",
            &scratch.stats,
            &weights.dense,
            &scratch.style_raw,
            0,
        );
        let dense_bn = mk_bn(
            device,
            &lay_bn,
            "spk.dense_bn",
            &scratch.style_raw,
            &scratch.style,
            &weights.dense_bn,
            1,
            TimeBase::One,
            0,
        );

        let ops = SpkOps {
            fcm: fcm_ops,
            tdnn,
            tdnn_bn,
            blocks: blocks_ops,
            transits: transits_ops,
            out_bn,
            stats,
            dense,
            dense_bn,
        };

        Ok(Self {
            _spk: spk,
            device: dev.device,
            queue: dev.queue,
            adapter: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            _weights: weights,
            scratch,
            ops,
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

    fn set_conv2d(&self, op: &Conv2dOp, w: usize) {
        let w = w as u32;
        self.write_words(
            &op.uniform,
            &[
                op.cin as u32,
                op.cout as u32,
                op.h_in as u32,
                w,
                op.h_out as u32,
                w,
                op.kh as u32,
                op.kw as u32,
                op.pad as u32,
                op.stride_h as u32,
                op.relu,
                0,
            ],
        );
    }

    fn set_conv1d(&self, op: &Conv1dOp, t_in: usize, t_out: usize) {
        self.write_words(
            &op.uniform,
            &[
                op.cin as u32,
                op.cout as u32,
                t_in as u32,
                t_out as u32,
                op.ks as u32,
                op.stride as u32,
                op.pad as u32,
                op.dilation as u32,
                op.relu,
                0,
                0,
                0,
            ],
        );
    }

    fn set_bn(&self, op: &BnOp, frames: usize, t: usize) {
        let spatial = op.per_frame * time_count(op.base, frames, t);
        self.write_words(
            &op.uniform,
            &[op.channels as u32, spatial as u32, op.relu, 0],
        );
    }

    fn set_elem(&self, op: &ElemOp, frames: usize, t: usize) {
        let len = op.len_factor * time_count(op.base, frames, t);
        self.write_words(&op.uniform, &[len as u32, 0, 0, 0]);
    }

    fn set_add(&self, op: &AddOp, frames: usize, t: usize) {
        let len = op.len_factor * time_count(op.base, frames, t);
        self.write_words(&op.uniform, &[len as u32, op.relu, 0, 0]);
    }

    fn set_copy(&self, op: &CopyOp, frames: usize, t: usize) {
        let time = time_count(op.base, frames, t);
        self.write_words(
            &op.uniform,
            &[
                (op.len_factor * time) as u32,
                (op.dst_factor * time) as u32,
                0,
                0,
            ],
        );
    }

    fn set_context(&self, op: &ContextOp, t: usize) {
        self.write_words(&op.uniform, &[op.channels as u32, t as u32, 0, 0]);
    }

    fn set_stats(&self, op: &StatsOp, t: usize) {
        self.write_words(&op.uniform, &[op.channels as u32, t as u32, 0, 0]);
    }

    fn dispatch_conv2d(&self, batch: &mut Batch<'_>, op: &Conv2dOp, w: usize) {
        let total = op.cout.div_ceil(4) * op.h_out * w;
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.conv2d, &op.bg, grid);
    }

    fn dispatch_conv1d(&self, batch: &mut Batch<'_>, op: &Conv1dOp, t_out: usize) {
        if let Some((u, bg)) = &op.gemm {
            self.write_words(
                u,
                &[op.cout as u32, t_out as u32, op.cin as u32, op.relu],
            );
            let grid = (
                (t_out as u32).div_ceil(64),
                (op.cout as u32).div_ceil(16),
                1,
            );
            batch.dispatch(&self.pipes.linear, bg, grid);
            return;
        }
        let total = op.cout * t_out;
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.conv1d, &op.bg, grid);
    }

    fn dispatch_bn(&self, batch: &mut Batch<'_>, op: &BnOp, frames: usize, t: usize) {
        let total = op.channels * op.per_frame * time_count(op.base, frames, t);
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.bn, &op.bg, grid);
    }

    fn dispatch_elem(&self, batch: &mut Batch<'_>, pipe: &wgpu::ComputePipeline, op: &ElemOp, frames: usize, t: usize) {
        let total = op.len_factor * time_count(op.base, frames, t);
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(pipe, &op.bg, grid);
    }

    fn dispatch_add(&self, batch: &mut Batch<'_>, op: &AddOp, frames: usize, t: usize) {
        let total = op.len_factor * time_count(op.base, frames, t);
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.add, &op.bg, grid);
    }

    fn dispatch_copy(&self, batch: &mut Batch<'_>, op: &CopyOp, frames: usize, t: usize) {
        let total = op.len_factor * time_count(op.base, frames, t);
        let grid = ((total as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.copy, &op.bg, grid);
    }

    fn dispatch_context(&self, batch: &mut Batch<'_>, op: &ContextOp) {
        let grid = ((op.channels as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.context, &op.bg, grid);
    }

    fn dispatch_stats(&self, batch: &mut Batch<'_>, op: &StatsOp) {
        let grid = ((op.channels as u32).div_ceil(256), 1, 1);
        batch.dispatch(&self.pipes.stats, &op.bg, grid);
    }

    /// Mean-centred Kaldi fbank `(frames, 80)` -> raw style vector `[192]`.
    pub fn forward(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames == 0 || frames > MAX_FRAMES {
            bail!("spk-gpu: frames {frames} outside 1..={MAX_FRAMES}");
        }
        if fbank.len() != frames * FEAT {
            bail!(
                "spk-gpu: fbank has {} values, expected {frames}x{FEAT}",
                fbank.len()
            );
        }
        if !fbank.iter().all(|v| v.is_finite()) {
            bail!("spk-gpu: fbank contains non-finite values");
        }
        let tdnn_out_len = |t_in: usize| -> usize {
            let ks = 5usize;
            let dil = 1usize;
            let stride = 2usize;
            let pad = 2usize;
            (t_in + 2 * pad).saturating_sub(dil * (ks - 1) + 1) / stride + 1
        };
        let t = tdnn_out_len(frames);
        if t == 0 || t > MAX_T {
            bail!("spk-gpu: post-TDNN length {t} outside 1..={MAX_T}");
        }

        // CPU preprocessing: fbank is (frames, 80), CAMPPlus is channel-major
        // [1, 80, frames] == [80, frames].
        let mut input = vec![0.0f32; FEAT * frames];
        for fr in 0..frames {
            let row = &fbank[fr * FEAT..(fr + 1) * FEAT];
            for f in 0..FEAT {
                input[f * frames + fr] = row[f];
            }
        }
        self.queue
            .write_buffer(&self.scratch.fcm_in, 0, bytemuck::cast_slice(&input));

        // ---- uniforms ----
        let fcm = &self.ops.fcm;
        self.set_conv2d(&fcm.conv1, frames);
        self.set_bn(&fcm.bn1, frames, t);
        for block in fcm.layer1.iter().chain(fcm.layer2.iter()) {
            self.set_conv2d(&block.conv1, frames);
            self.set_bn(&block.bn1, frames, t);
            self.set_conv2d(&block.conv2, frames);
            self.set_bn(&block.bn2, frames, t);
            if let Some((sc, sb)) = &block.shortcut {
                self.set_conv2d(sc, frames);
                self.set_bn(sb, frames, t);
            }
            self.set_add(&block.add, frames, t);
        }
        self.set_conv2d(&fcm.conv2, frames);
        self.set_bn(&fcm.bn2, frames, t);
        self.set_conv1d(&self.ops.tdnn, frames, t);
        self.set_bn(&self.ops.tdnn_bn, frames, t);
        for block in &self.ops.blocks {
            for layer in &block.layers {
                self.set_bn(&layer.bn1, frames, t);
                self.set_conv1d(&layer.linear1, t, t);
                self.set_bn(&layer.bn2, frames, t);
                self.set_conv1d(&layer.linear_local, t, t);
                self.set_context(&layer.context, t);
                self.set_conv1d(&layer.cam1, t, t);
                self.set_conv1d(&layer.cam2, t, t);
                self.set_elem(&layer.sigmoid, frames, t);
                self.set_elem(&layer.mul, frames, t);
                self.set_copy(&layer.copy_block, frames, t);
                self.set_copy(&layer.copy_y, frames, t);
            }
        }
        for transit in &self.ops.transits {
            self.set_bn(&transit.bn, frames, t);
            self.set_conv1d(&transit.linear, t, t);
        }
        self.set_bn(&self.ops.out_bn, frames, t);
        self.set_stats(&self.ops.stats, t);
        self.set_conv1d(&self.ops.dense, 1, 1);
        self.set_bn(&self.ops.dense_bn, frames, t);

        // ---- dispatch ----
        let mut batch = Batch::new(&self.device, &self.queue, &self.primed, "prompt-forward");
        self.dispatch_conv2d(&mut batch, &fcm.conv1, frames);
        self.dispatch_bn(&mut batch, &fcm.bn1, frames, t);
        for block in fcm.layer1.iter().chain(fcm.layer2.iter()) {
            self.dispatch_conv2d(&mut batch, &block.conv1, frames);
            self.dispatch_bn(&mut batch, &block.bn1, frames, t);
            self.dispatch_conv2d(&mut batch, &block.conv2, frames);
            self.dispatch_bn(&mut batch, &block.bn2, frames, t);
            if let Some((sc, sb)) = &block.shortcut {
                self.dispatch_conv2d(&mut batch, sc, frames);
                self.dispatch_bn(&mut batch, sb, frames, t);
            }
            self.dispatch_add(&mut batch, &block.add, frames, t);
        }
        self.dispatch_conv2d(&mut batch, &fcm.conv2, frames);
        self.dispatch_bn(&mut batch, &fcm.bn2, frames, t);
        self.dispatch_conv1d(&mut batch, &self.ops.tdnn, t);
        self.dispatch_bn(&mut batch, &self.ops.tdnn_bn, frames, t);
        for (bi, block) in self.ops.blocks.iter().enumerate() {
            for layer in &block.layers {
                self.dispatch_bn(&mut batch, &layer.bn1, frames, t);
                self.dispatch_conv1d(&mut batch, &layer.linear1, t);
                self.dispatch_bn(&mut batch, &layer.bn2, frames, t);
                self.dispatch_conv1d(&mut batch, &layer.linear_local, t);
                self.dispatch_context(&mut batch, &layer.context);
                self.dispatch_conv1d(&mut batch, &layer.cam1, t);
                self.dispatch_conv1d(&mut batch, &layer.cam2, t);
                self.dispatch_elem(&mut batch, &self.pipes.sigmoid, &layer.sigmoid, frames, t);
                self.dispatch_elem(&mut batch, &self.pipes.mul, &layer.mul, frames, t);
                self.dispatch_copy(&mut batch, &layer.copy_block, frames, t);
                self.dispatch_copy(&mut batch, &layer.copy_y, frames, t);
            }
            let transit = &self.ops.transits[bi];
            self.dispatch_bn(&mut batch, &transit.bn, frames, t);
            self.dispatch_conv1d(&mut batch, &transit.linear, t);
        }
        self.dispatch_bn(&mut batch, &self.ops.out_bn, frames, t);
        self.dispatch_stats(&mut batch, &self.ops.stats);
        self.dispatch_conv1d(&mut batch, &self.ops.dense, 1);
        self.dispatch_bn(&mut batch, &self.ops.dense_bn, frames, t);
        batch.finish();

        let out = download_f32(
            &self.device,
            &self.queue,
            &self.scratch.style,
            0,
            EMBED,
            READBACK,
        )?;
        ensure_finite("spk-gpu style", &out)?;
        Ok(out)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_spk_gpu_shaders_validate_with_naga() {
        for (name, source) in SHADERS {
            let bytes = validate_spk_gpu_shader(name, source)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
        }
    }
}
