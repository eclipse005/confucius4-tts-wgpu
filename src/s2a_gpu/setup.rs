use anyhow::{bail, Context, Result};
use std::path::Path;

use super::*;
use crate::config::{S2A_CODEBOOK, S2A_CODEBOOK_DIM, S2A_DIT_DEPTH};
use crate::gpu::bindings::{
    make_bind_group, make_layout, make_pipeline, make_pipeline_layout, BindingKind,
};
use crate::gpu::buffers::{storage_buffer, uniform_op_buffer};
use crate::gpu::device::open_device;
use crate::gpu::layout::{conv_weight_tap_in_out, transpose_2d};
use crate::gpu::upload::BulkUploader;
use crate::s2a::{Conv1dW, DitBlock, Lin};

fn mk_linear(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    y: &wgpu::Buffer,
    n: usize,
    k: usize,
) -> LinearOp {
    assert!(
        n.is_multiple_of(4) && k.is_multiple_of(4),
        "s2a: {label} shape n={n}, k={k} must be multiples of 4"
    );
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, w, b, y]);
    LinearOp {
        uniform,
        bg: Some(bg),
        n: n as u32,
        k: k as u32,
        w8: None,
    }
}

fn mk_conv(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    x: &wgpu::Buffer,
    w: &wgpu::Buffer,
    b: &wgpu::Buffer,
    y: &wgpu::Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
) -> ConvOp {
    let uniform = uniform_op_buffer(device, &format!("{label}.u"));
    let bg = make_bind_group(device, layout, label, &[&uniform, x, w, b, y]);
    ConvOp {
        uniform,
        bg: Some(bg),
        cin: cin as u32,
        cout: cout as u32,
        ks: ks as u32,
        w8: None,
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

fn make_pipeline_const(
    device: &wgpu::Device,
    label: &str,
    wgsl: &'static str,
    layout: &wgpu::PipelineLayout,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

// ---------------------------------------------------------------------------
// Weight upload helpers
// ---------------------------------------------------------------------------

fn upload_keep(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    label: &str,
    data: &[f32],
) -> wgpu::Buffer {
    let buf = up.push(label, data);
    keep.push(buf.clone());
    buf
}

fn upload_linear_weight(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    handle: &crate::weights::Handle,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<wgpu::Buffer> {
    let view = weights
        .view(handle)
        .with_context(|| format!("s2a-gpu: read {label}"))?;
    if view.data.len() != rows * cols {
        bail!(
            "s2a-gpu: {label} has {} values, expected {rows}x{cols}",
            view.data.len()
        );
    }
    // Checkpoint Linear layout is [rows, cols]; upload transposed [k=cols, n=rows].
    let t = transpose_2d(view.data, rows, cols);
    Ok(upload_keep(up, keep, label, &t))
}

fn upload_lin_pair(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    zero_bias: &wgpu::Buffer,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    let w = upload_linear_weight(up, keep, weights, &lin.w, lin.rows, lin.cols, label)?;
    let b = match &lin.b {
        Some(handle) => {
            let view = weights
                .view(handle)
                .with_context(|| format!("s2a-gpu: read {label}.bias"))?;
            if view.data.len() != lin.rows {
                bail!(
                    "s2a-gpu: {label}.bias has {} values, expected {}",
                    view.data.len(),
                    lin.rows
                );
            }
            upload_keep(up, keep, &format!("{label}.bias"), view.data)
        }
        None => zero_bias.clone(),
    };
    Ok((w, b))
}

fn upload_conv_pair(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    conv: &Conv1dW,
    label: &str,
    zero_bias: &wgpu::Buffer,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    if conv.dilation != 1 {
        bail!("s2a-gpu: {label} dilation {} is unsupported", conv.dilation);
    }
    if (conv.ks.saturating_sub(1) * conv.dilation) / 2 > 32 {
        bail!("s2a-gpu: {label} kernel {} exceeds the shared tile context", conv.ks);
    }
    let (cout, cin, ks) = (conv.cout, conv.cin, conv.ks);
    if !cin.is_multiple_of(4) || !cout.is_multiple_of(4) {
        bail!("s2a-gpu: {label} convolution channels must be multiples of 4");
    }
    if conv.w.len() != cout * cin * ks {
        bail!(
            "s2a-gpu: {label} has {} weight values, expected {cout}x{cin}x{ks}",
            conv.w.len()
        );
    }
    // PyTorch Conv1d is [cout, cin, ks]; upload [ks, cin, cout].
    let t = conv_weight_tap_in_out(&conv.w, cout, cin, ks);
    let w = upload_keep(up, keep, label, &t);
    let b = match &conv.b {
        Some(b) => {
            if b.len() != cout {
                bail!(
                    "s2a-gpu: {label}.bias has {} values, expected {cout}",
                    b.len()
                );
            }
            upload_keep(up, keep, &format!("{label}.bias"), b)
        }
        None => zero_bias.clone(),
    };
    Ok((w, b))
}

fn upload_prompt_lin_weight(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    handle: &crate::weights::Handle,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<wgpu::Buffer> {
    upload_linear_weight(up, keep, weights, handle, rows, cols, label)
}

fn block_op(
    ctx: &LinCtx<'_>,
    lay_lin_gate: &wgpu::BindGroupLayout,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    s2a: &S2a,
    block: &DitBlock,
    idx: usize,
    buf: &Buffers,
    mb: &ModBatch,
) -> Result<BlockOps> {
    let p = format!("block{idx}");
    let weights = &s2a.weights;
    let device = ctx.device;
    let lay_lin = ctx.lay_lin;

    let skip_in = match &block.skip_in {
        Some(lin) => Some(lin_from_lin(
            ctx,
            up,
            keep,
            weights,
            lin,
            &format!("{p}.skip_in_linear"),
            &buf.cat,
            &buf.hidden,
        )?),
        None => None,
    };

    let (attn_mod_w, attn_mod_b) = upload_lin_pair(
        up,
        keep,
        weights,
        &block.attention_norm.1,
        &format!("{p}.attention_norm.modulation"),
        ctx.zero_bias,
    )?;
    let (ffn_mod_w, ffn_mod_b) = upload_lin_pair(
        up,
        keep,
        weights,
        &block.ffn_norm.1,
        &format!("{p}.ffn_norm.modulation"),
        ctx.zero_bias,
    )?;
    let attn_norm_view = weights
        .view(&block.attention_norm.0)
        .with_context(|| format!("s2a-gpu: read {p}.attention_norm.norm.weight"))?;
    if attn_norm_view.data.len() != DIM {
        bail!("s2a-gpu: {p}.attention_norm.norm.weight shape mismatch");
    }
    let attn_norm_w = upload_keep(
        up,
        keep,
        &format!("{p}.attention_norm.norm.weight"),
        attn_norm_view.data,
    );
    let ffn_norm_view = weights
        .view(&block.ffn_norm.0)
        .with_context(|| format!("s2a-gpu: read {p}.ffn_norm.norm.weight"))?;
    if ffn_norm_view.data.len() != DIM {
        bail!("s2a-gpu: {p}.ffn_norm.norm.weight shape mismatch");
    }
    let ffn_norm_w = upload_keep(
        up,
        keep,
        &format!("{p}.ffn_norm.norm.weight"),
        ffn_norm_view.data,
    );

    let attn_mod = mk_linear(
        device,
        lay_lin,
        &format!("{p}.attn_mod"),
        &buf.t1,
        &attn_mod_w,
        &attn_mod_b,
        &buf.mod_buf,
        2 * DIM,
        DIM,
    );
    let attn_mod_batch = mk_linear(
        device,
        lay_lin,
        &format!("{p}.attn_mod.batch"),
        &mb.t1,
        &attn_mod_w,
        &attn_mod_b,
        &mb.blocks[idx].attn_mod,
        2 * DIM,
        DIM,
    );
    let attn_norm = mk_elem(
        device,
        lay_lin,
        &format!("{p}.attn_norm"),
        &[&buf.hidden, &attn_norm_w, &buf.mod_buf, &buf.normed],
    );
    let attn_norm_batch_bg = make_bind_group(
        device,
        lay_lin,
        &format!("{p}.attn_norm.batch"),
        &[
            &attn_norm.uniform,
            &buf.hidden,
            &attn_norm_w,
            &mb.blocks[idx].attn_mod,
            &buf.normed,
        ],
    );
    let wqkv_op = lin_from_lin(
        ctx,
        up,
        keep,
        weights,
        &block.wqkv,
        &format!("{p}.wqkv"),
        &buf.normed,
        &buf.qkv,
    )?;
    let attn_norm_prep = wqkv_op.w8.as_ref().map(|_| {
        make_bind_group(
            device,
            ctx.lay_prep_norm,
            &format!("{p}.attn_norm_prep"),
            &[
                &attn_norm.uniform,
                &buf.hidden,
                &attn_norm_w,
                &buf.mod_buf,
                ctx.a8_scales,
                ctx.a8_quads,
            ],
        )
    });
    let attn_norm_prep_batch_bg = wqkv_op.w8.as_ref().map(|_| {
        make_bind_group(
            device,
            ctx.lay_prep_norm,
            &format!("{p}.attn_norm_prep.batch"),
            &[
                &attn_norm.uniform,
                &buf.hidden,
                &attn_norm_w,
                &mb.blocks[idx].attn_mod,
                ctx.a8_scales,
                ctx.a8_quads,
            ],
        )
    });

    // wo / w2 fuse the residual add into the GEMM when rows > 1; packed W8
    // linears fuse it into the dp4a GEMM epilogue.
    let (wo_op, wo_fused, wo_w8_add) = if block.wo.scales.is_some() {
        let (op, add) = w8_linear_op(
            ctx,
            up,
            keep,
            weights,
            &block.wo,
            &format!("{p}.wo"),
            &buf.attn_out,
            &buf.normed,
            Some(&buf.hidden),
        )?;
        (op, None, add)
    } else {
        let wo_w = upload_prompt_lin_weight(
            up,
            keep,
            weights,
            &block.wo.w,
            DIM,
            DIM,
            &format!("{p}.wo"),
        )?;
        let op = mk_linear(
            device,
            lay_lin,
            &format!("{p}.wo"),
            &buf.attn_out,
            &wo_w,
            ctx.zero_bias,
            &buf.normed,
            DIM,
            DIM,
        );
        let fused = make_bind_group(
            device,
            lay_lin,
            &format!("{p}.wo_fused"),
            &[&op.uniform, &buf.attn_out, &wo_w, ctx.zero_bias, &buf.hidden],
        );
        (op, Some(fused), None)
    };

    let ffn_mod = mk_linear(
        device,
        lay_lin,
        &format!("{p}.ffn_mod"),
        &buf.t1,
        &ffn_mod_w,
        &ffn_mod_b,
        &buf.mod_buf,
        2 * DIM,
        DIM,
    );
    let ffn_mod_batch = mk_linear(
        device,
        lay_lin,
        &format!("{p}.ffn_mod.batch"),
        &mb.t1,
        &ffn_mod_w,
        &ffn_mod_b,
        &mb.blocks[idx].ffn_mod,
        2 * DIM,
        DIM,
    );
    let ffn_norm = mk_elem(
        device,
        lay_lin,
        &format!("{p}.ffn_norm"),
        &[&buf.hidden, &ffn_norm_w, &buf.mod_buf, &buf.normed],
    );
    let ffn_norm_batch_bg = make_bind_group(
        device,
        lay_lin,
        &format!("{p}.ffn_norm.batch"),
        &[
            &ffn_norm.uniform,
            &buf.hidden,
            &ffn_norm_w,
            &mb.blocks[idx].ffn_mod,
            &buf.normed,
        ],
    );
    let w1_op = lin_from_lin(
        ctx,
        up,
        keep,
        weights,
        &block.w1,
        &format!("{p}.w1"),
        &buf.normed,
        &buf.qkv,
    )?;
    let ffn_norm_prep = w1_op.w8.as_ref().map(|_| {
        make_bind_group(
            device,
            ctx.lay_prep_norm,
            &format!("{p}.ffn_norm_prep"),
            &[
                &ffn_norm.uniform,
                &buf.hidden,
                &ffn_norm_w,
                &buf.mod_buf,
                ctx.a8_scales,
                ctx.a8_quads,
            ],
        )
    });
    let ffn_norm_prep_batch_bg = w1_op.w8.as_ref().map(|_| {
        make_bind_group(
            device,
            ctx.lay_prep_norm,
            &format!("{p}.ffn_norm_prep.batch"),
            &[
                &ffn_norm.uniform,
                &buf.hidden,
                &ffn_norm_w,
                &mb.blocks[idx].ffn_mod,
                ctx.a8_scales,
                ctx.a8_quads,
            ],
        )
    });

    let (w3_op, w3_fused) = if block.w3.scales.is_some() {
        (
            lin_from_lin(
                ctx,
                up,
                keep,
                weights,
                &block.w3,
                &format!("{p}.w3"),
                &buf.normed,
                &buf.up,
            )?,
            None,
        )
    } else {
        let w3_w = upload_prompt_lin_weight(
            up,
            keep,
            weights,
            &block.w3.w,
            FF_DIM,
            DIM,
            &format!("{p}.w3"),
        )?;
        let op = mk_linear(
            device,
            lay_lin,
            &format!("{p}.w3"),
            &buf.normed,
            &w3_w,
            ctx.zero_bias,
            &buf.up,
            FF_DIM,
            DIM,
        );
        let fused = make_bind_group(
            device,
            lay_lin_gate,
            &format!("{p}.w3_fused"),
            &[
                &op.uniform,
                &buf.normed,
                &w3_w,
                ctx.zero_bias,
                &buf.up,
                &buf.qkv,
            ],
        );
        (op, Some(fused))
    };

    let (w2_op, w2_fused, w2_w8_add) = if block.w2.scales.is_some() {
        let (op, add) = w8_linear_op(
            ctx,
            up,
            keep,
            weights,
            &block.w2,
            &format!("{p}.w2"),
            &buf.up,
            &buf.normed,
            Some(&buf.hidden),
        )?;
        (op, None, add)
    } else {
        let w2_w = upload_prompt_lin_weight(
            up,
            keep,
            weights,
            &block.w2.w,
            DIM,
            FF_DIM,
            &format!("{p}.w2"),
        )?;
        let op = mk_linear(
            device,
            lay_lin,
            &format!("{p}.w2"),
            &buf.up,
            &w2_w,
            ctx.zero_bias,
            &buf.normed,
            DIM,
            FF_DIM,
        );
        let fused = make_bind_group(
            device,
            lay_lin,
            &format!("{p}.w2_fused"),
            &[&op.uniform, &buf.up, &w2_w, ctx.zero_bias, &buf.hidden],
        );
        (op, Some(fused), None)
    };

    let w2_prep_silu_mul = w2_op.w8.as_ref().map(|w8| {
        make_bind_group(
            device,
            ctx.lay_prep_silu_mul,
            &format!("{p}.w2_prep_silu_mul"),
            &[&w8.prep_uniform, &buf.up, ctx.a8_scales, ctx.a8_quads, &buf.qkv],
        )
    });

    Ok(BlockOps {
        skip_in,
        attn_mod,
        attn_mod_batch,
        attn_norm,
        attn_norm_batch_bg,
        attn_norm_prep,
        attn_norm_prep_batch_bg,
        wqkv: wqkv_op,
        wo: wo_op,
        wo_fused,
        wo_w8_add,
        ffn_mod,
        ffn_mod_batch,
        ffn_norm,
        ffn_norm_batch_bg,
        ffn_norm_prep,
        ffn_norm_prep_batch_bg,
        w1: w1_op,
        w3: w3_op,
        w3_fused,
        w2: w2_op,
        w2_prep_silu_mul,
        w2_fused,
        w2_w8_add,
    })
}

// ---------------------------------------------------------------------------
// Op builders / weights
// ---------------------------------------------------------------------------

fn upload_vec_weight(
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    handle: &crate::weights::Handle,
    expected: usize,
    label: &str,
) -> Result<wgpu::Buffer> {
    let view = weights
        .view(handle)
        .with_context(|| format!("s2a-gpu: read {label}"))?;
    if view.data.len() != expected {
        bail!(
            "s2a-gpu: {label} has {} values, expected {expected}",
            view.data.len()
        );
    }
    Ok(upload_keep(up, keep, label, view.data))
}

/// Shared context for building S2A linear ops (FP32 or packed W8).
struct LinCtx<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    lay_lin: &'a wgpu::BindGroupLayout,
    lay_w8: &'a wgpu::BindGroupLayout,
    lay_prep: &'a wgpu::BindGroupLayout,
    lay_prep_silu_mul: &'a wgpu::BindGroupLayout,
    lay_prep_norm: &'a wgpu::BindGroupLayout,
    lay_prep_ln: &'a wgpu::BindGroupLayout,
    a8_scales: &'a wgpu::Buffer,
    a8_quads: &'a wgpu::Buffer,
    zero_bias: &'a wgpu::Buffer,
}

/// Upload one packed W8 linear: codes/scales verbatim, plus a prepare bind
/// group for its activation input and a dp4a GEMM bind group.
#[allow(clippy::too_many_arguments)]
fn w8_linear_op_with_alt(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    add_y: Option<&wgpu::Buffer>,
    alt: Option<(&wgpu::BindGroup, &wgpu::Buffer)>,
    batch: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
) -> Result<(LinearOp, Option<wgpu::BindGroup>, Option<LinearOp>, Option<LinearOp>)> {
    use crate::weights::SafeDtype;
    let scales_handle = lin
        .scales
        .as_ref()
        .with_context(|| format!("s2a-gpu: {label} has no packed scales"))?;
    let rows = lin.rows;
    let cols = lin.cols;
    let tiles = rows.div_ceil(16);
    let ng = cols.div_ceil(64);
    let (codes, cdtype) = weights
        .raw_bytes_of(&lin.w)
        .with_context(|| format!("s2a-gpu: read {label} codes"))?;
    let (scales, sdtype) = weights
        .raw_bytes_of(scales_handle)
        .with_context(|| format!("s2a-gpu: read {label} scales"))?;
    if cdtype != SafeDtype::I8 {
        bail!("s2a-gpu: {label} codes are {cdtype:?}, expected i8");
    }
    if sdtype != SafeDtype::F32 {
        bail!("s2a-gpu: {label} scales are {sdtype:?}, expected f32");
    }
    if codes.len() != tiles * ng * 1024 {
        bail!(
            "s2a-gpu: {label} codes have {} bytes, expected {}",
            codes.len(),
            tiles * ng * 1024
        );
    }
    if scales.len() != tiles * ng * 16 * 4 {
        bail!(
            "s2a-gpu: {label} scales have {} bytes, expected {}",
            scales.len(),
            tiles * ng * 16 * 4
        );
    }
    for chunk in scales.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !(v.is_finite() && v > 0.0) {
            bail!("s2a-gpu: {label} scales contain non-positive or non-finite value {v}");
        }
    }
    let full = format!("s2a.{label}");
    let w8_buf = up.push_bytes(&format!("{full}.codes"), codes, codes.len() / 4);
    keep.push(w8_buf.clone());
    let sw_buf = up.push_bytes(&format!("{full}.scales"), scales, scales.len() / 4);
    keep.push(sw_buf.clone());
    let b = match &lin.b {
        Some(handle) => {
            let view = weights
                .view(handle)
                .with_context(|| format!("s2a-gpu: read {label}.bias"))?;
            if view.data.len() != rows {
                bail!(
                    "s2a-gpu: {label}.bias has {} values, expected {rows}",
                    view.data.len()
                );
            }
            upload_keep(up, keep, &format!("{full}.bias"), view.data)
        }
        None => ctx.zero_bias.clone(),
    };
    let uniform = uniform_op_buffer(ctx.device, &format!("{full}.u"));
    keep.push(uniform.clone());
    let prep_uniform = uniform_op_buffer(ctx.device, &format!("{full}.prep"));
    ctx.queue.write_buffer(
        &prep_uniform,
        0,
        bytemuck::cast_slice(&[cols as u32, ng as u32, 0u32, 0u32]),
    );
    keep.push(prep_uniform.clone());
    let prep_bg = make_bind_group(
        ctx.device,
        ctx.lay_prep,
        &format!("{full}.prep_bg"),
        &[&prep_uniform, x, ctx.a8_scales, ctx.a8_quads],
    );
    let gemm_bg = make_bind_group(
        ctx.device,
        ctx.lay_w8,
        &format!("{full}.w8_bg"),
        &[&uniform, ctx.a8_quads, ctx.a8_scales, &w8_buf, &sw_buf, &b, y],
    );
    let gemm_add_bg = add_y.map(|add_y| {
        make_bind_group(
            ctx.device,
            ctx.lay_w8,
            &format!("{full}.w8_add_bg"),
            &[&uniform, ctx.a8_quads, ctx.a8_scales, &w8_buf, &sw_buf, &b, add_y],
        )
    });
    let mut variant_op = |suffix: &str,
                          variant_prep_bg: &wgpu::BindGroup,
                          variant_y: &wgpu::Buffer|
     -> LinearOp {
        let variant_uniform = uniform_op_buffer(ctx.device, &format!("{full}.{suffix}.u"));
        keep.push(variant_uniform.clone());
        let variant_gemm_bg = make_bind_group(
            ctx.device,
            ctx.lay_w8,
            &format!("{full}.{suffix}.w8_bg"),
            &[
                &variant_uniform,
                ctx.a8_quads,
                ctx.a8_scales,
                &w8_buf,
                &sw_buf,
                &b,
                variant_y,
            ],
        );
        LinearOp {
            uniform: variant_uniform,
            bg: None,
            n: rows as u32,
            k: cols as u32,
            w8: Some(W8Linear {
                prep_uniform: prep_uniform.clone(),
                prep_bg: variant_prep_bg.clone(),
                gemm_bg: variant_gemm_bg,
                ng: ng as u32,
                nblocks: (ng as u32).div_ceil(8),
            }),
        }
    };
    let alt_op = alt.map(|(alt_prep_bg, alt_y)| variant_op("alt", alt_prep_bg, alt_y));
    let batch_op = batch.map(|(batch_x, batch_y)| {
        let batch_prep_bg = make_bind_group(
            ctx.device,
            ctx.lay_prep,
            &format!("{full}.batch.prep_bg"),
            &[&prep_uniform, batch_x, ctx.a8_scales, ctx.a8_quads],
        );
        variant_op("batch", &batch_prep_bg, batch_y)
    });
    Ok((
        LinearOp {
            uniform,
            bg: None,
            n: rows as u32,
            k: cols as u32,
            w8: Some(W8Linear {
                prep_uniform,
                prep_bg,
                gemm_bg,
                ng: ng as u32,
                nblocks: (ng as u32).div_ceil(8),
            }),
        },
        gemm_add_bg,
        alt_op,
        batch_op,
    ))
}

#[allow(clippy::too_many_arguments)]
fn w8_linear_op(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    add_y: Option<&wgpu::Buffer>,
) -> Result<(LinearOp, Option<wgpu::BindGroup>)> {
    let (op, add_bg, _, _) = w8_linear_op_with_alt(
        ctx, up, keep, weights, lin, label, x, y, add_y, None, None,
    )?;
    Ok((op, add_bg))
}

/// Upload one packed W8 time-major convolution and build its dp4a conv bind
/// group. The activation prep bind group is shared from the caller.
#[allow(clippy::too_many_arguments)]
fn w8_conv_op(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    conv: &Conv1dW,
    label: &str,
    prep_bg: &wgpu::BindGroup,
    y: &wgpu::Buffer,
) -> Result<ConvOp> {
    use crate::weights::SafeDtype;
    let codes_handle = conv
        .codes
        .as_ref()
        .with_context(|| format!("s2a-gpu: {label} has no packed codes"))?;
    let scales_handle = conv
        .scales
        .as_ref()
        .with_context(|| format!("s2a-gpu: {label} has no packed scales"))?;
    let (ks, tiles, ng) = (
        conv.ks,
        conv.cout.div_ceil(16),
        conv.cin.div_ceil(64),
    );
    let (codes, cdtype) = weights
        .raw_bytes_of(codes_handle)
        .with_context(|| format!("s2a-gpu: read {label} codes"))?;
    let (scales, sdtype) = weights
        .raw_bytes_of(scales_handle)
        .with_context(|| format!("s2a-gpu: read {label} scales"))?;
    if cdtype != SafeDtype::I8 {
        bail!("s2a-gpu: {label} codes are {cdtype:?}, expected i8");
    }
    if sdtype != SafeDtype::F32 {
        bail!("s2a-gpu: {label} scales are {sdtype:?}, expected f32");
    }
    if codes.len() != ks * tiles * ng * 1024 {
        bail!(
            "s2a-gpu: {label} codes have {} bytes, expected {}",
            codes.len(),
            ks * tiles * ng * 1024
        );
    }
    if scales.len() != ks * tiles * ng * 16 * 4 {
        bail!(
            "s2a-gpu: {label} scales have {} bytes, expected {}",
            scales.len(),
            ks * tiles * ng * 16 * 4
        );
    }
    for chunk in scales.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !(v.is_finite() && v > 0.0) {
            bail!("s2a-gpu: {label} scales contain non-positive or non-finite value {v}");
        }
    }
    let full = format!("s2a.{label}");
    let w8_buf = up.push_bytes(&format!("{full}.codes"), codes, codes.len() / 4);
    keep.push(w8_buf.clone());
    let sw_buf = up.push_bytes(&format!("{full}.scales"), scales, scales.len() / 4);
    keep.push(sw_buf.clone());
    let b = match &conv.b {
        Some(bias) => {
            if bias.len() != conv.cout {
                bail!(
                    "s2a-gpu: {label} bias has {} values, expected {}",
                    bias.len(),
                    conv.cout
                );
            }
            upload_keep(up, keep, &format!("{full}.bias"), bias)
        }
        None => ctx.zero_bias.clone(),
    };
    let uniform = uniform_op_buffer(ctx.device, &format!("{full}.u"));
    keep.push(uniform.clone());
    let conv_bg = make_bind_group(
        ctx.device,
        ctx.lay_w8,
        &format!("{full}.w8_bg"),
        &[
            &uniform,
            ctx.a8_quads,
            ctx.a8_scales,
            &w8_buf,
            &sw_buf,
            &b,
            y,
        ],
    );
    Ok(ConvOp {
        uniform,
        bg: None,
        cin: conv.cin as u32,
        cout: conv.cout as u32,
        ks: conv.ks as u32,
        w8: Some(W8Conv {
            prep_bg: prep_bg.clone(),
            conv_bg,
            ng: ng as u32,
            nblocks: (ng as u32).div_ceil(8),
        }),
    })
}

#[allow(clippy::too_many_arguments)]
fn lin_from_lin_alt(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    alt: Option<(&wgpu::BindGroup, &wgpu::Buffer, &wgpu::Buffer)>,
    batch: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
) -> Result<(LinearOp, Option<LinearOp>, Option<LinearOp>)> {
    let full = format!("s2a.{label}");
    if lin.scales.is_some() {
        let w8_alt = alt.map(|(prep_bg, _alt_x, alt_y)| (prep_bg, alt_y));
        let (op, _, alt_op, batch_op) = w8_linear_op_with_alt(
            ctx, up, keep, weights, lin, label, x, y, None, w8_alt, batch,
        )?;
        return Ok((op, alt_op, batch_op));
    }
    let (w, b) = upload_lin_pair(up, keep, weights, lin, &full, ctx.zero_bias)?;
    let base = mk_linear(
        ctx.device,
        ctx.lay_lin,
        &full,
        x,
        &w,
        &b,
        y,
        lin.rows,
        lin.cols,
    );
    let alt_op = alt.map(|(_prep_bg, alt_x, alt_y)| {
        mk_linear(
            ctx.device,
            ctx.lay_lin,
            &format!("{full}.alt"),
            alt_x,
            &w,
            &b,
            alt_y,
            lin.rows,
            lin.cols,
        )
    });
    let batch_op = batch.map(|(batch_x, batch_y)| {
        mk_linear(
            ctx.device,
            ctx.lay_lin,
            &format!("{full}.batch"),
            batch_x,
            &w,
            &b,
            batch_y,
            lin.rows,
            lin.cols,
        )
    });
    Ok((base, alt_op, batch_op))
}

#[allow(clippy::too_many_arguments)]
fn lin_from_lin(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
) -> Result<LinearOp> {
    let (op, _, _) = lin_from_lin_alt(ctx, up, keep, weights, lin, label, x, y, None, None)?;
    Ok(op)
}

#[allow(clippy::too_many_arguments)]
fn lin_from_lin_batch(
    ctx: &LinCtx<'_>,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    weights: &crate::weights::Weights,
    lin: &Lin,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    batch_x: &wgpu::Buffer,
    batch_y: &wgpu::Buffer,
) -> Result<(LinearOp, LinearOp)> {
    let (op, _, batch_op) = lin_from_lin_alt(
        ctx,
        up,
        keep,
        weights,
        lin,
        label,
        x,
        y,
        None,
        Some((batch_x, batch_y)),
    )?;
    Ok((op, batch_op.expect("batch linear op")))
}

#[allow(clippy::too_many_arguments)]
fn conv_from_weight(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    up: &mut BulkUploader<'_>,
    keep: &mut Vec<wgpu::Buffer>,
    conv: &Conv1dW,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    zero_bias: &wgpu::Buffer,
) -> Result<ConvOp> {
    let full = format!("s2a.{label}");
    let (w, b) = upload_conv_pair(up, keep, conv, &full, zero_bias)?;
    Ok(mk_conv(
        device, layout, &full, x, &w, &b, y, conv.cin, conv.cout, conv.ks,
    ))
}

impl S2aGpu {
    /// Open the discrete Vulkan adapter (`None` selects the first discrete
    /// Vulkan GPU; an explicit spec follows the shared device helper) and upload the
    /// whole S2A graph. No CPU adapter fallback exists.
    pub fn load(model_path: &Path, device_spec: Option<&str>) -> Result<Self> {
        let dev = open_device(device_spec)?;
        let s2a = S2a::load(model_path)?;
        if s2a.dit.max_len < MAX_ROWS {
            bail!(
                "s2a-gpu: rotary table has {} rows, need {MAX_ROWS}",
                s2a.dit.max_len
            );
        }
        let device = &dev.device;
        let mk = |elems: usize, label: &str| storage_buffer(device, elems, label);
        // Scratch buffers whose lifetimes are disjoint share one backing
        // allocation via `wgpu::Buffer::clone` (no shader uses arrayLength()):
        //   qkv (48 MiB): joined_in (input_embed -> proj), cat (concat2 ->
        //     skip_in; concat_long -> skip_linear), wn_xin (WaveNet in_layers
        //     -> gate/prep), joined_cond (conditioning concat_cond -> encoder_proj).
        //   up (48 MiB): latent (conditioning write -> concat_cond), text_cond
        //     (encoder_proj -> content_in), wn_rs (res_skip -> update/final_add).
        //   skip_stack[0] (16 MiB): sem_out (out_proj -> concat_cond), wn_cur.
        //   skip_stack[1] (16 MiB): cond_proj (content_in -> nearest), wn_out.
        //   skip_stack[2]/[3] (16 MiB): lr_a/lr_b length-regulator ping-pong.
        //   normed (16 MiB): wn_acts (WaveNet gate -> res_skip); normed is dead
        //     from block 12's end until final_ln.
        //   attn_out (16 MiB): res_buf (res_proj -> add_wn_res); attn_out is
        //     dead after block 12's wo.
        // skip_stack[4..6] stay distinct.
        let qkv = mk(MAX_Q * 3 * DIM, "s2a.qkv");
        let up = mk(MAX_Q * FF_DIM, "s2a.up");
        let normed = mk(MAX_Q * DIM, "s2a.normed");
        let attn_out = mk(MAX_Q * DIM, "s2a.attn_out");
        let mut skip_stack = Vec::with_capacity(6);
        for i in 0..6 {
            skip_stack.push(mk(MAX_Q * DIM, &format!("s2a.skip{i}")));
        }
        let skip0 = skip_stack[0].clone();
        let skip1 = skip_stack[1].clone();
        let skip2 = skip_stack[2].clone();
        let skip3 = skip_stack[3].clone();
        let buf = Buffers {
            codes: mk(MAX_SEM_ROWS, "s2a.codes"),
            latent: up.clone(),
            sem_emb: mk(MAX_SEM_ROWS * S2A_CODEBOOK_DIM, "s2a.sem_emb"),
            sem_out: skip0.clone(),
            joined_cond: qkv.clone(),
            text_cond: up.clone(),
            cond_proj: skip1.clone(),
            lr_a: skip2.clone(),
            lr_b: skip3.clone(),
            stats: mk(4, "s2a.stats"),
            prompt_mel_src: mk(MEL_DIM * MAX_ROWS, "s2a.prompt_mel"),
            prompt_x: mk(MEL_DIM * MAX_ROWS, "s2a.prompt_x"),
            x_state: mk(MEL_DIM * MAX_ROWS, "s2a.x"),
            mu_buf: mk(MAX_Q * DIM, "s2a.mu"),
            spks: mk(2 * 192, "s2a.spks"),
            mu_proj: mk(MAX_Q * DIM, "s2a.mu_proj"),
            joined_in: qkv.clone(),
            hidden: mk(MAX_Q * DIM, "s2a.hidden"),
            normed: normed.clone(),
            qkv: qkv.clone(),
            up: up.clone(),
            attn_out: attn_out.clone(),
            cat: qkv.clone(),
            skip_stack,
            x_res: mk(MAX_Q * DIM, "s2a.x_res"),
            wn_cur: skip0,
            wn_xin: qkv.clone(),
            wn_acts: normed.clone(),
            wn_rs: up.clone(),
            wn_out: skip1,
            wn_cond: mk(2 * WN_HIDDEN * WN_LAYERS, "s2a.wn_cond"),
            res_buf: attn_out.clone(),
            mel_time: mk(MAX_Q * MEL_DIM, "s2a.mel_time"),
            dphi: mk(MAX_Q * MEL_DIM, "s2a.dphi"),
            final_mel: mk(MEL_DIM * MAX_ROWS, "s2a.final_mel"),
            temb: mk(256, "s2a.temb"),
            t_h: mk(DIM, "s2a.t_h"),
            t1: mk(DIM, "s2a.t1"),
            t2: mk(DIM, "s2a.t2"),
            mod_buf: mk(2 * DIM, "s2a.mod"),
            ada: mk(2 * DIM, "s2a.ada"),
        };
        let mod_batch = ModBatch {
            t: mk(MAX_MOD_STEPS, "s2a.mod_t"),
            temb: mk(MAX_MOD_STEPS * 256, "s2a.mod_temb"),
            t_h: mk(MAX_MOD_STEPS * DIM, "s2a.mod_t_h"),
            t1: mk(MAX_MOD_STEPS * DIM, "s2a.mod_t1"),
            t2: mk(MAX_MOD_STEPS * DIM, "s2a.mod_t2"),
            wn_cond: mk(
                MAX_MOD_STEPS * 2 * WN_HIDDEN * WN_LAYERS,
                "s2a.mod_wn_cond",
            ),
            ada: mk(MAX_MOD_STEPS * 2 * DIM, "s2a.mod_ada"),
            trans_mod: mk(MAX_MOD_STEPS * 2 * DIM, "s2a.mod_trans"),
            blocks: (0..S2A_DIT_DEPTH)
                .map(|i| BlockModBatch {
                    attn_mod: mk(
                        MAX_MOD_STEPS * 2 * DIM,
                        &format!("s2a.mod_block{i}.attn"),
                    ),
                    ffn_mod: mk(
                        MAX_MOD_STEPS * 2 * DIM,
                        &format!("s2a.mod_block{i}.ffn"),
                    ),
                })
                .collect(),
        };

        use BindingKind::{Read as R, Uniform as U, Write as W};
        let lay_lin = make_layout(device, "s2a.lin", &[U, R, R, R, W]);
        let lay_lin_gate = make_layout(device, "s2a.lin_gate", &[U, R, R, R, W, R]);
        let lay_rw = make_layout(device, "s2a.rw", &[U, W]);
        let lay_rw_r = make_layout(device, "s2a.rw_r", &[U, W, R]);
        let lay_r_w = make_layout(device, "s2a.r_w", &[U, R, W]);
        let lay_r_r_w = make_layout(device, "s2a.r_r_w", &[U, R, R, W]);
        let lay_wn_update = make_layout(device, "s2a.wn_update", &[U, W, W, R]);
        let lay_gn_apply = make_layout(device, "s2a.gn_apply", &[U, W, R, R, R]);
        let lay_input_embed = make_layout(device, "s2a.input_embed", &[U, R, R, R, R, W]);
        // Packed W8 linears: [uniform, act_quads, act_scales, codes, scales, bias, out]
        // and activation preparation [uniform, x, act_scales, act_quads].
        let lay_w8 = make_layout(device, "s2a.w8a8_lin", &[U, R, R, R, R, R, W]);
        let lay_prep = make_layout(device, "s2a.w8a8_prep", &[U, R, W, W]);
        // Fused silu-mul preparation: [uniform, up, act_scales, act_quads, gate].
        let lay_prep_silu_mul =
            make_layout(device, "s2a.w8a8_prep_silu_mul", &[U, R, W, W, R]);
        // Fused adaptive norm preparation: [uniform, x, w, modu, act_scales, act_quads].
        let lay_prep_norm = make_layout(device, "s2a.w8a8_prep_norm", &[U, R, R, R, W, W]);
        // Fused gate/final-LN preparation: [uniform, x, cond/ada, act_scales, act_quads].
        let lay_prep_ln = make_layout(device, "s2a.w8a8_prep_ln", &[U, R, R, W, W]);

        let pl_lin = make_pipeline_layout(device, "s2a.pl.lin", &lay_lin);
        let pl_lin_gate = make_pipeline_layout(device, "s2a.pl.lin_gate", &lay_lin_gate);
        let pl_rw = make_pipeline_layout(device, "s2a.pl.rw", &lay_rw);
        let pl_rw_r = make_pipeline_layout(device, "s2a.pl.rw_r", &lay_rw_r);
        let pl_r_w = make_pipeline_layout(device, "s2a.pl.r_w", &lay_r_w);
        let pl_r_r_w = make_pipeline_layout(device, "s2a.pl.r_r_w", &lay_r_r_w);
        let pl_wn_update = make_pipeline_layout(device, "s2a.pl.wn_update", &lay_wn_update);
        let pl_gn_apply = make_pipeline_layout(device, "s2a.pl.gn_apply", &lay_gn_apply);
        let pl_input_embed = make_pipeline_layout(device, "s2a.pl.input_embed", &lay_input_embed);
        let pl_w8 = make_pipeline_layout(device, "s2a.pl.w8a8_lin", &lay_w8);
        let pl_prep = make_pipeline_layout(device, "s2a.pl.w8a8_prep", &lay_prep);
        let pl_prep_silu_mul =
            make_pipeline_layout(device, "s2a.pl.w8a8_prep_silu_mul", &lay_prep_silu_mul);
        let pl_prep_norm = make_pipeline_layout(device, "s2a.pl.w8a8_prep_norm", &lay_prep_norm);
        let pl_prep_ln = make_pipeline_layout(device, "s2a.pl.w8a8_prep_ln", &lay_prep_ln);
        let pipes = Pipelines {
            gemv: make_pipeline(device, "s2a.gemv", GEMV_SHADER, &pl_lin),
            mod_gemv_batch: make_pipeline(
                device,
                "s2a.mod_gemv_batch",
                MOD_GEMV_BATCH_SHADER,
                &pl_lin,
            ),
            gemm: make_pipeline(device, "s2a.gemm", TILED_GEMM_SHADER, &pl_lin),
            gemm_silu_mul: make_pipeline(
                device,
                "s2a.gemm_silu_mul",
                TILED_GEMM_SILU_MUL_SHADER,
                &pl_lin_gate,
            ),
            gemm_add: make_pipeline(device, "s2a.gemm_add", TILED_GEMM_ADD_SHADER, &pl_lin),
            w8_prep: make_pipeline(device, "s2a.w8a8_prep", W8A8_PREPARE_SHADER, &pl_prep),
            w8_prep_silu_mul: crate::gpu::bindings::make_pipeline_entry(
                device,
                "s2a.w8a8_prep_silu_mul",
                W8A8_PREPARE_SHADER,
                &pl_prep_silu_mul,
                "silu_mul",
            ),
            adaptive_norm_prep: make_pipeline(
                device,
                "s2a.adaptive_norm_prep",
                ADAPTIVE_NORM_PREP_SHADER,
                &pl_prep_norm,
            ),
            wn_gate_prep: make_pipeline(
                device,
                "s2a.wn_gate_prep",
                WN_GATE_PREP_SHADER,
                &pl_prep_ln,
            ),
            final_ln_prep: make_pipeline(
                device,
                "s2a.final_ln_prep",
                FINAL_LN_PREP_SHADER,
                &pl_prep_ln,
            ),
            w8_gemm: make_pipeline(device, "s2a.w8a8_gemm", W8A8_GEMM_SHADER, &pl_w8),
            w8_gemm64: make_pipeline(device, "s2a.w8a8_gemm64", W8A8_GEMM64_SHADER, &pl_w8),
            w8_gemm_add: make_pipeline_const(
                device,
                "s2a.w8a8_gemm_add",
                W8A8_GEMM_SHADER,
                &pl_w8,
                &[("add_residual", 1.0)],
            ),
            w8_gemm64_add: make_pipeline_const(
                device,
                "s2a.w8a8_gemm64_add",
                W8A8_GEMM64_SHADER,
                &pl_w8,
                &[("add_residual", 1.0)],
            ),
            w8_conv: make_pipeline(device, "s2a.w8a8_conv", W8A8_CONV_SHADER, &pl_w8),
            conv: make_pipeline(device, "s2a.conv", TILED_CONV_SHADER, &pl_lin),
            add: make_pipeline(device, "s2a.add", ADD_SHADER, &pl_rw_r),
            timestep: make_pipeline(device, "s2a.timestep", TIMESTEP_SHADER, &pl_r_w),
            silu: make_pipeline(device, "s2a.silu", SILU_SHADER, &pl_rw),
            silu_mul: make_pipeline(device, "s2a.silu_mul", SILU_MUL_SHADER, &pl_rw_r),
            zero: make_pipeline(device, "s2a.zero", ZERO_SHADER, &pl_rw),
            copy: make_pipeline(device, "s2a.copy", COPY_SHADER, &pl_r_w),
            embed: make_pipeline(device, "s2a.embed", EMBED_SHADER, &pl_r_r_w),
            concat_cond: make_pipeline(device, "s2a.concat_cond", CONCAT_COND_SHADER, &pl_r_r_w),
            nearest: make_pipeline(device, "s2a.nearest", NEAREST_SHADER, &pl_r_w),
            gn_red: make_pipeline(device, "s2a.gn_red", GN_RED_SHADER, &pl_r_w),
            gn_apply: make_pipeline(device, "s2a.gn_apply", GN_APPLY_SHADER, &pl_gn_apply),
            build_mu: make_pipeline(device, "s2a.build_mu", BUILD_MU_SHADER, &pl_r_r_w),
            build_prompt: make_pipeline(device, "s2a.build_prompt", BUILD_PROMPT_X_SHADER, &pl_r_w),
            zero_prompt: make_pipeline(device, "s2a.zero_prompt", ZERO_PROMPT_SHADER, &pl_rw),
            input_embed: make_pipeline(
                device,
                "s2a.input_embed",
                INPUT_EMBED_SHADER,
                &pl_input_embed,
            ),
            rope: make_pipeline(device, "s2a.rope", ROPE_SHADER, &pl_rw_r),
            attention: make_pipeline(device, "s2a.attention", ATTENTION_SHADER, &pl_r_w),
            adaptive_norm: make_pipeline(
                device,
                "s2a.adaptive_norm",
                ADAPTIVE_NORM_SHADER,
                &pl_lin,
            ),
            final_ln: make_pipeline(device, "s2a.final_ln", FINAL_LN_SHADER, &pl_r_r_w),
            concat2: make_pipeline(device, "s2a.concat2", CONCAT2_SHADER, &pl_r_r_w),
            concat_long: make_pipeline(device, "s2a.concat_long", CONCAT_LONG_SHADER, &pl_r_r_w),
            wn_gate: make_pipeline(device, "s2a.wn_gate", WN_GATE_SHADER, &pl_r_r_w),
            wn_update: make_pipeline(device, "s2a.wn_update", WN_UPDATE_SHADER, &pl_wn_update),
            wn_pack: make_pipeline(device, "s2a.wn_pack", WN_PACK_SHADER, &pl_r_w),
            wn_unpack: make_pipeline(device, "s2a.wn_unpack", WN_UNPACK_SHADER, &pl_r_w),
            transpose_mel: make_pipeline(
                device,
                "s2a.transpose_mel",
                TRANSPOSE_MEL_SHADER,
                &pl_r_w,
            ),
            euler: make_pipeline(device, "s2a.euler", EULER_SHADER, &pl_rw_r),
            drop_prompt: make_pipeline(device, "s2a.drop_prompt", DROP_PROMPT_SHADER, &pl_r_w),
        };

        let mut up = BulkUploader::new(device, &dev.queue);
        let mut keep: Vec<wgpu::Buffer> = Vec::new();
        let zeros = vec![0.0f32; 8192];
        let zero_bias = upload_keep(&mut up, &mut keep, "s2a.zero_bias", &zeros);
        // Activation-quantization scratch is only sized for packed W8
        // checkpoints; FP32 checkpoints keep a single placeholder word.
        let packed = s2a.weights.contains("__c4_w8a8.manifest");
        let w8_row_groups = if packed { W8_MAX_ROW_GROUPS } else { 1 };
        let a8_scales = upload_keep(
            &mut up,
            &mut keep,
            "s2a.w8.a8_scales",
            &vec![0.0f32; w8_row_groups],
        );
        let a8_quads = storage_buffer(device, w8_row_groups * 16, "s2a.w8.a8_quads");
        keep.push(a8_quads.clone());
        let ctx = LinCtx {
            device,
            queue: &dev.queue,
            lay_lin: &lay_lin,
            lay_w8: &lay_w8,
            lay_prep: &lay_prep,
            lay_prep_silu_mul: &lay_prep_silu_mul,
            lay_prep_norm: &lay_prep_norm,
            lay_prep_ln: &lay_prep_ln,
            a8_scales: &a8_scales,
            a8_quads: &a8_quads,
            zero_bias: &zero_bias,
        };
        // WaveNet conv inputs (wn_cur, wn_out, wn_acts) are all 512-wide;
        // one prepare uniform covers them, each buffer needs its own bind group.
        let u_wn_prep = uniform_op_buffer(device, "s2a.w8.wn_prep");
        dev.queue.write_buffer(
            &u_wn_prep,
            0,
            bytemuck::cast_slice(&[WN_HIDDEN as u32, (WN_HIDDEN / 64) as u32, 0u32, 0u32]),
        );
        keep.push(u_wn_prep.clone());
        let prep_wn_cur = make_bind_group(
            device,
            &lay_prep,
            "s2a.w8.prep_wn_cur",
            &[&u_wn_prep, &buf.wn_cur, &a8_scales, &a8_quads],
        );
        let prep_wn_out = make_bind_group(
            device,
            &lay_prep,
            "s2a.w8.prep_wn_out",
            &[&u_wn_prep, &buf.wn_out, &a8_scales, &a8_quads],
        );
        let prep_wn_acts = make_bind_group(
            device,
            &lay_prep,
            "s2a.w8.prep_wn_acts",
            &[&u_wn_prep, &buf.wn_acts, &a8_scales, &a8_quads],
        );

        let embed_view = s2a
            .weights
            .view(&s2a.embed)
            .context("s2a-gpu: read input_embedding.embedding.weight")?;
        if embed_view.data.len() != S2A_CODEBOOK * S2A_CODEBOOK_DIM {
            bail!(
                "s2a-gpu: embedding table has {} values, expected {}",
                embed_view.data.len(),
                S2A_CODEBOOK * S2A_CODEBOOK_DIM
            );
        }
        let embed_w = upload_keep(&mut up, &mut keep, "s2a.embed_table", embed_view.data);
        if s2a.prompt_cond.len() != DIM {
            bail!("s2a-gpu: prompt_cond has {} values", s2a.prompt_cond.len());
        }
        let prompt_cond_buf = upload_keep(&mut up, &mut keep, "s2a.prompt_cond", &s2a.prompt_cond);
        if s2a.dit.freqs.len() != MAX_ROWS * HEAD_DIM {
            bail!(
                "s2a-gpu: rotary table has {} values, expected {}",
                s2a.dit.freqs.len(),
                MAX_ROWS * HEAD_DIM
            );
        }
        let freqs_buf = upload_keep(&mut up, &mut keep, "s2a.freqs", &s2a.dit.freqs);

        // ---- conditioning ----
        let out_proj = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.out_project,
            "out_project",
            &buf.sem_emb,
            &buf.sem_out)?;
        let encoder_proj = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.encoder_proj,
            "encoder_proj",
            &buf.joined_cond,
            &buf.text_cond)?;
        let content_in = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.content_in_proj,
            "content_in_proj",
            &buf.text_cond,
            &buf.cond_proj)?;
        let mut lr_conv = Vec::with_capacity(4);
        let mut gn_red = Vec::with_capacity(4);
        let mut gn_apply = Vec::with_capacity(4);
        for i in 0..4 {
            let (src, dst) = if i % 2 == 0 {
                (&buf.lr_a, &buf.lr_b)
            } else {
                (&buf.lr_b, &buf.lr_a)
            };
            let conv = conv_from_weight(
                device,
                &lay_lin,
                &mut up,
                &mut keep,
                &s2a.lr_convs[i],
                &format!("lr_conv{i}"),
                src,
                dst,
                &zero_bias,
            )?;
            lr_conv.push(conv);
            let (nw_handle, nb_handle) = &s2a.lr_norms[i];
            let nw = upload_vec_weight(
                &mut up,
                &mut keep,
                &s2a.weights,
                nw_handle,
                LR_CH,
                &format!("s2a.lr_norm{i}.weight"),
            )?;
            let nb = upload_vec_weight(
                &mut up,
                &mut keep,
                &s2a.weights,
                nb_handle,
                LR_CH,
                &format!("s2a.lr_norm{i}.bias"),
            )?;
            gn_red.push(mk_elem(
                device,
                &lay_r_w,
                &format!("s2a.gn_red{i}"),
                &[dst, &buf.stats],
            ));
            gn_apply.push(mk_elem(
                device,
                &lay_gn_apply,
                &format!("s2a.gn_apply{i}"),
                &[dst, &nw, &nb, &buf.stats],
            ));
        }
        let lr_out = conv_from_weight(
            device,
            &lay_lin,
            &mut up,
            &mut keep,
            &s2a.lr_out,
            "lr_out",
            &buf.lr_a,
            &buf.lr_b,
            &zero_bias,
        )?;
        let cond = CondOps {
            embed: mk_elem(
                device,
                &lay_r_r_w,
                "s2a.embed",
                &[&buf.codes, &embed_w, &buf.sem_emb],
            ),
            out_proj,
            concat_cond: mk_elem(
                device,
                &lay_r_r_w,
                "s2a.concat_cond",
                &[&buf.latent, &buf.sem_out, &buf.joined_cond],
            ),
            encoder_proj,
            content_in,
            nearest: mk_elem(
                device,
                &lay_r_w,
                "s2a.nearest",
                &[&buf.cond_proj, &buf.lr_a],
            ),
            lr_conv,
            gn_red,
            gn_apply,
            lr_out,
            build_mu: mk_elem(
                device,
                &lay_r_r_w,
                "s2a.build_mu",
                &[&prompt_cond_buf, &buf.lr_b, &buf.mu_buf],
            ),
        };

        // ---- DiT ----
        let mu_proj = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.mu_projection,
            "mu_projection",
            &buf.mu_buf,
            &buf.mu_proj)?;
        let proj = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.proj,
            "proj",
            &buf.joined_in,
            &buf.hidden)?;
        let mut blocks = Vec::with_capacity(S2A_DIT_DEPTH);
        for (i, block) in s2a.dit.blocks.iter().enumerate() {
            blocks.push(block_op(
                &ctx,
                &lay_lin_gate,
                &mut up,
                &mut keep,
                &s2a,
                block,
                i,
                &buf,
                &mod_batch,
            )?);
        }
        let (trans_mod, trans_mod_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.transformer_norm.1,
            "transformer_norm.modulation",
            &buf.t1,
            &buf.mod_buf,
            &mod_batch.t1,
            &mod_batch.trans_mod)?;
        let trans_norm_w = upload_vec_weight(
            &mut up,
            &mut keep,
            &s2a.weights,
            &s2a.dit.transformer_norm.0,
            DIM,
            "s2a.transformer_norm.norm.weight",
        )?;
        let trans_norm = mk_elem(
            device,
            &lay_lin,
            "s2a.trans_norm",
            &[&buf.hidden, &trans_norm_w, &buf.mod_buf, &buf.x_res],
        );
        let trans_norm_batch_bg = make_bind_group(
            device,
            &lay_lin,
            "s2a.trans_norm.batch",
            &[
                &trans_norm.uniform,
                &buf.hidden,
                &trans_norm_w,
                &mod_batch.trans_mod,
                &buf.x_res,
            ],
        );
        let concat_long = mk_elem(
            device,
            &lay_r_r_w,
            "s2a.concat_long",
            &[&buf.x_res, &buf.x_state, &buf.cat],
        );
        let skip_linear = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.skip_linear,
            "skip_linear",
            &buf.cat,
            &buf.x_res)?;
        let (conv1, conv1_suffix, _) = lin_from_lin_alt(
            &ctx,
            &mut up,
            &mut keep,
            &s2a.weights,
            &s2a.dit.conv1,
            "conv1",
            &buf.x_res,
            &buf.wn_cur,
            Some((&prep_wn_cur, &buf.wn_cur, &buf.wn_out)),
            None,
        )?;
        let conv1_suffix = conv1_suffix.expect("conv1 suffix op");
        let (cond_w, cond_b) = upload_conv_pair(
            &mut up,
            &mut keep,
            &s2a.dit.wavenet.cond_layer,
            "s2a.wavenet.cond",
            &zero_bias,
        )?;
        let cond_conv = mk_conv(
            device,
            &lay_lin,
            "s2a.wavenet.cond",
            &buf.t2,
            &cond_w,
            &cond_b,
            &buf.wn_cond,
            s2a.dit.wavenet.cond_layer.cin,
            s2a.dit.wavenet.cond_layer.cout,
            s2a.dit.wavenet.cond_layer.ks,
        );
        let cond_conv_batch_bg = make_bind_group(
            device,
            &lay_lin,
            "s2a.wavenet.cond.batch",
            &[
                &cond_conv.uniform,
                &mod_batch.t2,
                &cond_w,
                &cond_b,
                &mod_batch.wn_cond,
            ],
        );
        let mut in_layers = Vec::with_capacity(WN_LAYERS);
        // Pack from wn_cur into wn_out. In the compact path the two buffers
        // then exchange roles until unpack restores the full wn_out layout.
        let mut in_layers_suffix = Vec::with_capacity(WN_LAYERS);
        let mut gates = Vec::with_capacity(WN_LAYERS);
        let mut gates_batch_bg = Vec::with_capacity(WN_LAYERS);
        let mut gates_prep = Vec::with_capacity(WN_LAYERS);
        let mut gates_prep_batch_bg = Vec::with_capacity(WN_LAYERS);
        let mut res_skip = Vec::with_capacity(WN_LAYERS);
        for i in 0..WN_LAYERS {
            let conv = &s2a.dit.wavenet.in_layers[i];
            let label = format!("s2a.wavenet.in_layers.{i}");
            if conv.codes.is_some() {
                // The suffix path shares weights, uniform and output buffer
                // with the full path; only the activation input differs.
                let base = w8_conv_op(
                    &ctx,
                    &mut up,
                    &mut keep,
                    &s2a.weights,
                    conv,
                    &label,
                    &prep_wn_cur,
                    &buf.wn_xin,
                )?;
                let shared = base.w8.as_ref().expect("w8 conv op");
                let suffix = ConvOp {
                    uniform: base.uniform.clone(),
                    bg: None,
                    cin: base.cin,
                    cout: base.cout,
                    ks: base.ks,
                    w8: Some(W8Conv {
                        prep_bg: prep_wn_out.clone(),
                        conv_bg: shared.conv_bg.clone(),
                        ng: shared.ng,
                        nblocks: shared.nblocks,
                    }),
                };
                in_layers.push(base);
                in_layers_suffix.push(suffix);
            } else {
                let (w, b) = upload_conv_pair(&mut up, &mut keep, conv, &label, &zero_bias)?;
                in_layers.push(mk_conv(
                    device,
                    &lay_lin,
                    &label,
                    &buf.wn_cur,
                    &w,
                    &b,
                    &buf.wn_xin,
                    conv.cin,
                    conv.cout,
                    conv.ks,
                ));
                in_layers_suffix.push(mk_conv(
                    device,
                    &lay_lin,
                    &format!("{label}.suffix"),
                    &buf.wn_out,
                    &w,
                    &b,
                    &buf.wn_xin,
                    conv.cin,
                    conv.cout,
                    conv.ks,
                ));
            }
            let gate_op = mk_elem(
                device,
                &lay_r_r_w,
                &format!("s2a.wn_gate{i}"),
                &[&buf.wn_xin, &buf.wn_cond, &buf.wn_acts],
            );
            let res = &s2a.dit.wavenet.res_skip[i];
            gates_batch_bg.push(make_bind_group(
                device,
                &lay_r_r_w,
                &format!("s2a.wn_gate{i}.batch"),
                &[
                    &gate_op.uniform,
                    &buf.wn_xin,
                    &mod_batch.wn_cond,
                    &buf.wn_acts,
                ],
            ));
            gates_prep.push(res.codes.as_ref().map(|_| {
                make_bind_group(
                    device,
                    ctx.lay_prep_ln,
                    &format!("s2a.wn_gate_prep{i}"),
                    &[
                        &gate_op.uniform,
                        &buf.wn_xin,
                        &buf.wn_cond,
                        ctx.a8_scales,
                        ctx.a8_quads,
                    ],
                )
            }));
            gates_prep_batch_bg.push(res.codes.as_ref().map(|_| {
                make_bind_group(
                    device,
                    ctx.lay_prep_ln,
                    &format!("s2a.wn_gate_prep{i}.batch"),
                    &[
                        &gate_op.uniform,
                        &buf.wn_xin,
                        &mod_batch.wn_cond,
                        ctx.a8_scales,
                        ctx.a8_quads,
                    ],
                )
            }));
            gates.push(gate_op);
            let res_label = format!("wavenet.res_skip.{i}");
            res_skip.push(if res.codes.is_some() {
                w8_conv_op(
                    &ctx,
                    &mut up,
                    &mut keep,
                    &s2a.weights,
                    res,
                    &res_label,
                    &prep_wn_acts,
                    &buf.wn_rs,
                )?
            } else {
                conv_from_weight(
                    device,
                    &lay_lin,
                    &mut up,
                    &mut keep,
                    res,
                    &res_label,
                    &buf.wn_acts,
                    &buf.wn_rs,
                    &zero_bias,
                )?
            });
        }
        let wn_update = mk_elem(
            device,
            &lay_wn_update,
            "s2a.wn_update",
            &[&buf.wn_cur, &buf.wn_out, &buf.wn_rs],
        );
        let wn_update_suffix = mk_elem(
            device,
            &lay_wn_update,
            "s2a.wn_update_suffix",
            &[&buf.wn_out, &buf.wn_cur, &buf.wn_rs],
        );
        let wn_final_add = mk_elem(
            device,
            &lay_rw_r,
            "s2a.wn_final_add",
            &[&buf.wn_out, &buf.wn_rs],
        );
        let wn_final_add_suffix = mk_elem(
            device,
            &lay_rw_r,
            "s2a.wn_final_add_suffix",
            &[&buf.wn_cur, &buf.wn_rs],
        );
        let wn_zero = mk_elem(device, &lay_rw, "s2a.wn_zero", &[&buf.wn_out]);
        let wn_zero_suffix = mk_elem(device, &lay_rw, "s2a.wn_zero_suffix", &[&buf.wn_cur]);
        let wn_pack_x = mk_elem(
            device,
            &lay_r_w,
            "s2a.wn_pack_x",
            &[&buf.x_res, &buf.wn_cur],
        );
        let wn_unpack = mk_elem(
            device,
            &lay_r_w,
            "s2a.wn_unpack",
            &[&buf.wn_cur, &buf.wn_out],
        );
        let res_proj = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.res_projection,
            "res_projection",
            &buf.x_res,
            &buf.res_buf)?;
        let add_wn_res = mk_elem(
            device,
            &lay_rw_r,
            "s2a.add_wn_res",
            &[&buf.wn_out, &buf.res_buf],
        );
        let silu_t1 = mk_elem(device, &lay_rw, "s2a.silu_t1", &[&buf.t1]);
        let silu_t1_batch = mk_elem(device, &lay_rw, "s2a.silu_t1.batch", &[&mod_batch.t1]);
        let (final_ada, final_ada_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.final_ada,
            "final_ada",
            &buf.t1,
            &buf.ada,
            &mod_batch.t1,
            &mod_batch.ada)?;
        let final_ln = mk_elem(
            device,
            &lay_r_r_w,
            "s2a.final_ln",
            &[&buf.wn_out, &buf.ada, &buf.normed],
        );
        let final_ln_batch_bg = make_bind_group(
            device,
            &lay_r_r_w,
            "s2a.final_ln.batch",
            &[
                &final_ln.uniform,
                &buf.wn_out,
                &mod_batch.ada,
                &buf.normed,
            ],
        );
        let final_linear = lin_from_lin(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.final_linear,
            "final_linear",
            &buf.normed,
            &buf.x_res)?;
        let final_ln_prep = final_linear.w8.as_ref().map(|_| {
            make_bind_group(
                device,
                ctx.lay_prep_ln,
                "s2a.final_ln_prep",
                &[
                    &final_ln.uniform,
                    &buf.wn_out,
                    &buf.ada,
                    ctx.a8_scales,
                    ctx.a8_quads,
                ],
            )
        });
        let final_ln_prep_batch_bg = final_linear.w8.as_ref().map(|_| {
            make_bind_group(
                device,
                ctx.lay_prep_ln,
                "s2a.final_ln_prep.batch",
                &[
                    &final_ln.uniform,
                    &buf.wn_out,
                    &mod_batch.ada,
                    ctx.a8_scales,
                    ctx.a8_quads,
                ],
            )
        });
        let (conv2_w, conv2_b) =
            upload_conv_pair(&mut up, &mut keep, &s2a.dit.conv2, "s2a.conv2", &zero_bias)?;
        let conv2 = mk_linear(
            device,
            &lay_lin,
            "s2a.conv2",
            &buf.x_res,
            &conv2_w,
            &conv2_b,
            &buf.mel_time,
            MEL_DIM,
            DIM,
        );
        let transpose = mk_elem(
            device,
            &lay_r_w,
            "s2a.transpose",
            &[&buf.mel_time, &buf.dphi],
        );
        let sinusoid = mk_elem(device, &lay_r_w, "s2a.sinusoid", &[&mod_batch.t, &buf.temb]);
        let sinusoid_batch = mk_elem(
            device,
            &lay_r_w,
            "s2a.sinusoid.batch",
            &[&mod_batch.t, &mod_batch.temb],
        );
        let (t0, t0_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.t0,
            "t0",
            &buf.temb,
            &buf.t_h,
            &mod_batch.temb,
            &mod_batch.t_h)?;
        let (t_out, t_out_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.t_embedder_out,
            "t_embedder_out",
            &buf.t_h,
            &buf.t1,
            &mod_batch.t_h,
            &mod_batch.t1)?;
        let (t2_first, t2_first_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.t2,
            "t2",
            &buf.temb,
            &buf.t_h,
            &mod_batch.temb,
            &mod_batch.t_h)?;
        let (t2_out, t2_out_batch) = lin_from_lin_batch(&ctx, &mut up, &mut keep, &s2a.weights,
            &s2a.dit.t_embedder2_out,
            "t_embedder2_out",
            &buf.t_h,
            &buf.t2,
            &mod_batch.t_h,
            &mod_batch.t2)?;
        let silu_t_h = mk_elem(device, &lay_rw, "s2a.silu_t_h", &[&buf.t_h]);
        let silu_t_h_batch = mk_elem(device, &lay_rw, "s2a.silu_t_h.batch", &[&mod_batch.t_h]);
        let build_prompt = mk_elem(
            device,
            &lay_r_w,
            "s2a.build_prompt",
            &[&buf.prompt_mel_src, &buf.prompt_x],
        );
        let zero_prompt = mk_elem(device, &lay_rw, "s2a.zero_prompt", &[&buf.x_state]);
        let zero_mu_tail = mk_elem(device, &lay_rw, "s2a.zero_mu_tail", &[&buf.mu_buf]);
        let euler = mk_elem(device, &lay_rw_r, "s2a.euler", &[&buf.x_state, &buf.dphi]);
        let drop_prompt = mk_elem(
            device,
            &lay_r_w,
            "s2a.drop_prompt",
            &[&buf.x_state, &buf.final_mel],
        );

        let mut copy_skip = Vec::with_capacity(6);
        let mut concat2 = Vec::with_capacity(6);
        for i in 0..6 {
            copy_skip.push(mk_elem(
                device,
                &lay_r_w,
                &format!("s2a.copy_skip{i}"),
                &[&buf.hidden, &buf.skip_stack[i]],
            ));
            concat2.push(mk_elem(
                device,
                &lay_r_r_w,
                &format!("s2a.concat2_{i}"),
                &[&buf.hidden, &buf.skip_stack[i], &buf.cat],
            ));
        }

        let dit = DitOps {
            mu_proj,
            input_embed: mk_elem(
                device,
                &lay_input_embed,
                "s2a.input_embed",
                &[
                    &buf.x_state,
                    &buf.prompt_x,
                    &buf.mu_proj,
                    &buf.spks,
                    &buf.joined_in,
                ],
            ),
            proj,
            blocks,
            rope: mk_elem(device, &lay_rw_r, "s2a.rope", &[&buf.qkv, &freqs_buf]),
            attention: mk_elem(
                device,
                &lay_r_w,
                "s2a.attention",
                &[&buf.qkv, &buf.attn_out],
            ),
            add_hidden: mk_elem(
                device,
                &lay_rw_r,
                "s2a.add_hidden",
                &[&buf.hidden, &buf.normed],
            ),
            silu_mul: mk_elem(device, &lay_rw_r, "s2a.silu_mul", &[&buf.up, &buf.qkv]),
            copy_skip,
            concat2,
            trans_mod,
            trans_mod_batch,
            trans_norm,
            trans_norm_batch_bg,
            concat_long,
            skip_linear,
            conv1,
            conv1_suffix,
            cond_conv,
            cond_conv_batch_bg,
            in_layers,
            gates,
            gates_batch_bg,
            gates_prep,
            gates_prep_batch_bg,
            res_skip,
            wn_update,
            wn_final_add,
            wn_zero,
            wn_pack_x,
            wn_unpack,
            in_layers_suffix,
            wn_update_suffix,
            wn_final_add_suffix,
            wn_zero_suffix,
            res_proj,
            add_wn_res,
            silu_t1,
            silu_t1_batch,
            final_ada,
            final_ada_batch,
            final_ln,
            final_ln_batch_bg,
            final_ln_prep,
            final_ln_prep_batch_bg,
            final_linear,
            conv2,
            transpose,
            sinusoid,
            sinusoid_batch,
            t0,
            t0_batch,
            t_out,
            t_out_batch,
            t2_first,
            t2_first_batch,
            t2_out,
            t2_out_batch,
            silu_t_h,
            silu_t_h_batch,
            build_prompt,
            zero_prompt,
            zero_mu_tail,
            euler,
            drop_prompt,
        };

        up.flush();
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("poll after s2a weight upload: {e:?}"))?;

        Ok(Self {
            s2a,
            device: dev.device,
            queue: dev.queue,
            adapter: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            _weights: keep,
            buf,
            mod_batch,
            cond,
            dit,
            pipes,
            primed: Cell::new(false),
            #[cfg(test)]
            last_wn_rows: Cell::new(0),
        })
    }
}
