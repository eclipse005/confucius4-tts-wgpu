use anyhow::{bail, Context, Result};
use std::path::Path;

use super::*;
use crate::config::T2S_LAYERS;
use crate::gpu::bindings::{
    make_bind_group, make_layout, make_pipeline, make_pipeline_layout, BindingKind,
};
use crate::gpu::buffers::{storage_buffer, uniform_buffer, uniform_op_buffer};
use crate::gpu::device::open_device;
use crate::gpu::layout::transpose_2d;
use crate::gpu::upload::BulkUploader;

fn push_weight(
    up: &mut BulkUploader<'_>,
    t2s: &T2s,
    name: &str,
    shape: &[usize],
) -> Result<wgpu::Buffer> {
    let view = t2s
        .weights()
        .get(name)
        .with_context(|| format!("t2s-gpu: missing weight {name}"))?;
    if view.shape != shape {
        bail!(
            "t2s-gpu: {name} has shape {:?}, expected {shape:?}",
            view.shape
        );
    }
    Ok(up.push(name, view.data))
}

const W8A8_PREFIX: &str = "__c4_w8a8";
const W8A8_MANIFEST: &str = "__c4_w8a8.manifest";
const W8A8_FORMAT: &str = "confucius4-t2s-w8a8";
const W8A8_VERSION: u32 = 1;
const W8A8_LAYOUT: &str = "n16-k64-j16-c16-i8le";

#[derive(serde::Deserialize)]
struct W8a8Manifest {
    format: String,
    version: u32,
    layout: String,
    matrices: usize,
}

fn w8a8_manifest(t2s: &T2s) -> Result<Option<W8a8Manifest>> {
    let w = t2s.weights();
    if !w.contains(W8A8_MANIFEST) {
        if w.contains(&format!(
            "{W8A8_PREFIX}.transformer.h.0.attn.c_attn.weight.codes"
        )) {
            bail!("t2s-gpu: packed W8A8 tensors present without {W8A8_MANIFEST}");
        }
        return Ok(None);
    }
    let (bytes, dtype) = w.raw_bytes(W8A8_MANIFEST)?;
    if dtype != crate::weights::SafeDtype::U8 {
        bail!("t2s-gpu: {W8A8_MANIFEST} must be u8, got {dtype:?}");
    }
    let m: W8a8Manifest =
        serde_json::from_slice(bytes).context("t2s-gpu: invalid W8A8 manifest JSON")?;
    if m.format != W8A8_FORMAT
        || m.version != W8A8_VERSION
        || m.layout != W8A8_LAYOUT
        || m.matrices != T2S_LAYERS * 4
    {
        bail!(
            "t2s-gpu: unsupported W8A8 manifest format={} version={} layout={} matrices={}",
            m.format,
            m.version,
            m.layout,
            m.matrices
        );
    }
    Ok(Some(m))
}

fn push_w8a8_matrix(
    up: &mut BulkUploader<'_>,
    t2s: &T2s,
    name: &str,
    k: usize,
    n: usize,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    let w = t2s.weights();
    let codes_name = format!("{W8A8_PREFIX}.{name}.codes");
    let scales_name = format!("{W8A8_PREFIX}.{name}.scales");
    let (codes, cdtype) = w
        .raw_bytes(&codes_name)
        .with_context(|| format!("t2s-gpu: missing packed weight {name}"))?;
    let (scales, sdtype) = w
        .raw_bytes(&scales_name)
        .with_context(|| format!("t2s-gpu: missing packed scales {name}"))?;
    let ng = k.div_ceil(64);
    let tiles = n.div_ceil(16);
    if cdtype != crate::weights::SafeDtype::I8 {
        bail!("t2s-gpu: {codes_name} is {cdtype:?}, expected i8");
    }
    if sdtype != crate::weights::SafeDtype::F32 {
        bail!("t2s-gpu: {scales_name} is {sdtype:?}, expected f32");
    }
    let codes_shape = w.handle(&codes_name)?.shape().to_vec();
    let scales_shape = w.handle(&scales_name)?.shape().to_vec();
    let want_codes_shape = vec![tiles, ng, 16, 16, 4];
    let want_scales_shape = vec![tiles, ng, 16];
    if codes_shape != want_codes_shape {
        bail!("t2s-gpu: {codes_name} has shape {codes_shape:?}, expected {want_codes_shape:?}");
    }
    if scales_shape != want_scales_shape {
        bail!("t2s-gpu: {scales_name} has shape {scales_shape:?}, expected {want_scales_shape:?}");
    }
    if codes.len() != k * n {
        bail!(
            "t2s-gpu: {codes_name} has {} bytes, expected {}",
            codes.len(),
            k * n
        );
    }
    if scales.len() != tiles * ng * 16 * 4 {
        bail!(
            "t2s-gpu: {scales_name} has {} bytes, expected {}",
            scales.len(),
            tiles * ng * 16 * 4
        );
    }
    if codes.len() % 4 != 0 || scales.len() % 4 != 0 {
        bail!("t2s-gpu: {name} packed buffers must be 4-byte aligned");
    }
    for chunk in scales.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !(v.is_finite() && v > 0.0) {
            bail!("t2s-gpu: {scales_name} contains non-positive or non-finite scale {v}");
        }
    }
    let w8 = up.push_bytes(&codes_name, codes, codes.len() / 4);
    let sw = up.push_bytes(&scales_name, scales, scales.len() / 4);
    Ok((w8, sw))
}

fn upload_weights(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    t2s: &T2s,
    packed: bool,
) -> Result<(ModelWeights, Option<Vec<W8LayerWeights>>)> {
    let mut up = BulkUploader::new(device, queue);
    let mut layers = Vec::with_capacity(T2S_LAYERS);
    let mut gpt_layers: Option<Vec<GptLayerWeights>> = if packed {
        None
    } else {
        Some(Vec::with_capacity(T2S_LAYERS))
    };
    let mut w8_layers: Option<Vec<W8LayerWeights>> = if packed {
        Some(Vec::with_capacity(T2S_LAYERS))
    } else {
        None
    };
    for i in 0..T2S_LAYERS {
        let p = format!("transformer.h.{i}");
        let ln1_w = push_weight(&mut up, t2s, &format!("{p}.ln_1.weight"), &[DIM])?;
        let ln1_b = push_weight(&mut up, t2s, &format!("{p}.ln_1.bias"), &[DIM])?;
        if packed {
            let (qkv_w8, qkv_sw) = push_w8a8_matrix(
                &mut up,
                t2s,
                &format!("{p}.attn.c_attn.weight"),
                DIM,
                QKV_DIM,
            )?;
            let (proj_w8, proj_sw) = push_w8a8_matrix(
                &mut up,
                t2s,
                &format!("{p}.attn.c_proj.weight"),
                DIM,
                DIM,
            )?;
            let (fc_w8, fc_sw) = push_w8a8_matrix(
                &mut up,
                t2s,
                &format!("{p}.mlp.c_fc.weight"),
                DIM,
                FF_DIM,
            )?;
            let (mlp_w8, mlp_sw) = push_w8a8_matrix(
                &mut up,
                t2s,
                &format!("{p}.mlp.c_proj.weight"),
                FF_DIM,
                DIM,
            )?;
            w8_layers.as_mut().unwrap().push(W8LayerWeights {
                qkv_w8,
                qkv_sw,
                proj_w8,
                proj_sw,
                fc_w8,
                fc_sw,
                mlp_w8,
                mlp_sw,
            });
        } else {
            let qkv_w = push_weight(
                &mut up,
                t2s,
                &format!("{p}.attn.c_attn.weight"),
                &[DIM, QKV_DIM],
            )?;
            let proj_w = push_weight(
                &mut up,
                t2s,
                &format!("{p}.attn.c_proj.weight"),
                &[DIM, DIM],
            )?;
            let fc_w = push_weight(
                &mut up,
                t2s,
                &format!("{p}.mlp.c_fc.weight"),
                &[DIM, FF_DIM],
            )?;
            let mlp_w = push_weight(
                &mut up,
                t2s,
                &format!("{p}.mlp.c_proj.weight"),
                &[FF_DIM, DIM],
            )?;
            gpt_layers.as_mut().unwrap().push(GptLayerWeights {
                qkv_w,
                proj_w,
                fc_w,
                mlp_w,
            });
        }
        let qkv_b = push_weight(&mut up, t2s, &format!("{p}.attn.c_attn.bias"), &[QKV_DIM])?;
        let proj_b = push_weight(&mut up, t2s, &format!("{p}.attn.c_proj.bias"), &[DIM])?;
        let ln2_w = push_weight(&mut up, t2s, &format!("{p}.ln_2.weight"), &[DIM])?;
        let ln2_b = push_weight(&mut up, t2s, &format!("{p}.ln_2.bias"), &[DIM])?;
        let fc_b = push_weight(&mut up, t2s, &format!("{p}.mlp.c_fc.bias"), &[FF_DIM])?;
        let mlp_b = push_weight(&mut up, t2s, &format!("{p}.mlp.c_proj.bias"), &[DIM])?;
        layers.push(LayerWeights {
            ln1_w,
            ln1_b,
            qkv_b,
            proj_b,
            ln2_w,
            ln2_b,
            fc_b,
            mlp_b,
        });
    }
    let lnf_w = push_weight(&mut up, t2s, "transformer.ln_f.weight", &[DIM])?;
    let lnf_b = push_weight(&mut up, t2s, "transformer.ln_f.bias", &[DIM])?;
    let final_norm_w = push_weight(&mut up, t2s, "final_norm.weight", &[DIM])?;
    let final_norm_b = push_weight(&mut up, t2s, "final_norm.bias", &[DIM])?;

    let head = t2s
        .weights()
        .get("semantic_head.weight")
        .context("t2s-gpu: missing weight semantic_head.weight")?;
    if head.shape != [SEM_VOCAB, DIM] {
        bail!(
            "t2s-gpu: semantic_head.weight has shape {:?}, expected [{}, {}]",
            head.shape,
            SEM_VOCAB,
            DIM
        );
    }
    // Checkpoint layout is [n, k]; transpose once to the kernels' [k, n] and
    // pad each row with two zero columns up to `SEM_VOCAB_PAD`.
    let head_t = transpose_2d(head.data, SEM_VOCAB, DIM);
    let mut head_pad = vec![0.0f32; DIM * SEM_VOCAB_PAD];
    for k in 0..DIM {
        head_pad[k * SEM_VOCAB_PAD..k * SEM_VOCAB_PAD + SEM_VOCAB]
            .copy_from_slice(&head_t[k * SEM_VOCAB..(k + 1) * SEM_VOCAB]);
    }
    drop(head_t);
    let head_w = up.push("semantic_head.weight.T", &head_pad);
    drop(head_pad);
    let head_b = {
        let bias = t2s
            .weights()
            .get("semantic_head.bias")
            .context("t2s-gpu: missing weight semantic_head.bias")?;
        if bias.shape != [SEM_VOCAB] {
            bail!(
                "t2s-gpu: semantic_head.bias has shape {:?}, expected [{SEM_VOCAB}]",
                bias.shape
            );
        }
        let mut padded = bias.data.to_vec();
        padded.resize(SEM_VOCAB_PAD, 0.0);
        up.push("semantic_head.bias", &padded)
    };
    up.flush();
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow::anyhow!("poll after weight upload: {e:?}"))?;
    Ok((
        ModelWeights {
            layers,
            gpt: gpt_layers,
            lnf_w,
            lnf_b,
            final_norm_w,
            final_norm_b,
            head_w,
            head_b,
        },
        w8_layers,
    ))
}

impl T2sGpu {
    /// Open the adapter (`None` = first discrete Vulkan GPU) and upload the
    /// entire T2S GPT2 to it. Fails clearly if the requested adapter is absent;
    /// never falls back to CPU.
    pub fn load(model_path: &Path, device_spec: Option<&str>) -> Result<Self> {
        let dev = open_device(device_spec)?;
        let t2s = T2s::load(model_path)?;
        let packed = w8a8_manifest(&t2s)?.is_some();
        let (weights, w8_weights) = upload_weights(&dev.device, &dev.queue, &t2s, packed)?;

        let mk = |elems: usize, label: &str| storage_buffer(&dev.device, elems, label);
        // Disjoint-lifetime scratch aliasing (no T2S shader uses arrayLength()):
        //   fc (40 MiB) backs qkv (30 MiB): qkv is dead from attention until
        //     the next layer's qkv write; fc is only written/read after ln2.
        //   norm (10 MiB) backs attn (10 MiB): norm is dead after qkv/prep_norm
        //     and attn is consumed by proj before ln2/ln2_add rewrites norm.
        let fc = mk(MAX_SEQ * FF_DIM, "t2s.fc");
        let norm = mk(MAX_SEQ * DIM, "t2s.norm");
        let scratch = Scratch {
            x: mk(MAX_SEQ * DIM, "t2s.x"),
            norm: norm.clone(),
            qkv: fc.clone(),
            attn: norm.clone(),
            proj: mk(MAX_SEQ * DIM, "t2s.proj"),
            fc: fc.clone(),
            hidden: mk(MAX_SEQ * DIM, "t2s.hidden"),
            latent: mk(MAX_SEQ * DIM, "t2s.latent"),
        };
        let initial_logits_rows = 4usize;
        let logits_buf = storage_buffer(
            &dev.device,
            initial_logits_rows * SEM_VOCAB_PAD,
            "t2s.logits",
        );
        let mut kv = Vec::with_capacity(T2S_LAYERS);
        for i in 0..T2S_LAYERS {
            kv.push(KvBuffers {
                k: mk(MAX_SEQ * DIM, &format!("t2s.kv.{i}.k")),
                v: mk(MAX_SEQ * DIM, &format!("t2s.kv.{i}.v")),
            });
        }
        let beam_params = storage_buffer(&dev.device, 4, "t2s.beam.params");
        let logits_staging = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("t2s.logits.readback"),
            size: (4 * SEM_VOCAB_PAD * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniforms = Uniforms {
            ln_layer: uniform_buffer(&dev.device, "t2s.u.ln_layer"),
            ln_final: uniform_buffer(&dev.device, "t2s.u.ln_final"),
            lin_qkv: uniform_op_buffer(&dev.device, "t2s.u.lin_qkv"),
            lin_proj: uniform_op_buffer(&dev.device, "t2s.u.lin_proj"),
            lin_fc: uniform_op_buffer(&dev.device, "t2s.u.lin_fc"),
            lin_mlp: uniform_op_buffer(&dev.device, "t2s.u.lin_mlp"),
            lin_head: uniform_op_buffer(&dev.device, "t2s.u.lin_head"),
            kv_attn: uniform_buffer(&dev.device, "t2s.u.kv_attn"),
            gelu: uniform_buffer(&dev.device, "t2s.u.gelu"),
            add: uniform_buffer(&dev.device, "t2s.u.add"),
        };

        use BindingKind::{Read, Uniform, Write, WriteArray4};
        let lin_ln_bgl = make_layout(
            &dev.device,
            "t2s.lin_ln",
            &[Uniform, Read, Read, Read, Write],
        );
        let kv_bgl = make_layout(&dev.device, "t2s.kv", &[Uniform, Read, Write, Write]);
        let attn_bgl = make_layout(&dev.device, "t2s.attn", &[Uniform, Read, Read, Read, Write]);
        let attn_beam_bgl = dev.binding_arrays.then(|| {
            make_layout(
                &dev.device,
                "t2s.attn_beam",
                &[Read, Read, WriteArray4, WriteArray4, Write],
            )
        });
        let gelu_bgl = make_layout(&dev.device, "t2s.gelu", &[Uniform, Write]);
        let add_bgl = make_layout(&dev.device, "t2s.add", &[Uniform, Write, Read]);
        let ln_add_bgl = make_layout(
            &dev.device,
            "t2s.ln_add",
            &[Uniform, Write, Read, Read, Write, Read],
        );

        let lin_ln_layout = make_pipeline_layout(&dev.device, "t2s.lin_ln", &lin_ln_bgl);
        let kv_layout = make_pipeline_layout(&dev.device, "t2s.kv", &kv_bgl);
        let attn_layout = make_pipeline_layout(&dev.device, "t2s.attn", &attn_bgl);
        let attn_beam_layout = attn_beam_bgl
            .as_ref()
            .map(|bgl| make_pipeline_layout(&dev.device, "t2s.attn_beam", bgl));
        let gelu_layout = make_pipeline_layout(&dev.device, "t2s.gelu", &gelu_bgl);
        let add_layout = make_pipeline_layout(&dev.device, "t2s.add", &add_bgl);
        let ln_add_layout = make_pipeline_layout(&dev.device, "t2s.ln_add", &ln_add_bgl);
        // W8A8 bindings: [uniform, act_quads, act_scales, codes, scales, bias,
        // out] for GEMV/GEMM; A32 keeps FP32 activations and binds
        // [uniform, x, codes, scales, bias, out]; preparation binds
        // [uniform, x, act_scales, act_quads].
        let w8_bgl = make_layout(
            &dev.device,
            "t2s.w8a8_lin",
            &[Uniform, Read, Read, Read, Read, Read, Write],
        );
        let w8a32_bgl = make_layout(
            &dev.device,
            "t2s.w8a32_lin",
            &[Uniform, Read, Read, Read, Read, Write],
        );
        let prep_bgl = make_layout(
            &dev.device,
            "t2s.w8a8_prep",
            &[Uniform, Read, Write, Write],
        );
        let w8_layout = make_pipeline_layout(&dev.device, "t2s.w8a8_lin", &w8_bgl);
        let w8a32_layout = make_pipeline_layout(&dev.device, "t2s.w8a32_lin", &w8a32_bgl);
        let prep_layout = make_pipeline_layout(&dev.device, "t2s.w8a8_prep", &prep_bgl);

        let pipes = Pipelines {
            ln: make_pipeline(&dev.device, "t2s.ln", LN_SHADER, &lin_ln_layout),
            ln_add: make_pipeline(&dev.device, "t2s.ln_add", LN_ADD_SHADER, &ln_add_layout),
            gemv: make_pipeline(&dev.device, "t2s.gemv", GEMV_SHADER, &lin_ln_layout),
            // A pipeline constant removes the per-weight beam-count branches.
            gemv_beam: {
                let module = dev
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("t2s.gemv_beam"),
                        source: wgpu::ShaderSource::Wgsl(GEMV_BEAM_SHADER.into()),
                    });
                [2, 3, 4].map(|rows| {
                    dev.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("t2s.gemv_beam"),
                            layout: Some(&lin_ln_layout),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[("beam_rows", f64::from(rows))],
                                ..Default::default()
                            },
                            cache: None,
                        })
                })
            },
            gemv_beam4: {
                let module = dev
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("t2s.gemv_beam4"),
                        source: wgpu::ShaderSource::Wgsl(GEMV_BEAM4_SHADER.into()),
                    });
                [2, 3, 4].map(|rows| {
                    dev.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("t2s.gemv_beam4"),
                            layout: Some(&lin_ln_layout),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[
                                    ("beam_rows", f64::from(rows)),
                                    ("out_mode", 0.0),
                                ],
                                ..Default::default()
                            },
                            cache: None,
                        })
                })
            },
            gemv_beam4_fc: {
                let module = dev
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("t2s.gemv_beam4_fc"),
                        source: wgpu::ShaderSource::Wgsl(GEMV_BEAM4_SHADER.into()),
                    });
                [2, 3, 4].map(|rows| {
                    dev.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("t2s.gemv_beam4_fc"),
                            layout: Some(&lin_ln_layout),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[
                                    ("beam_rows", f64::from(rows)),
                                    ("out_mode", 1.0),
                                ],
                                ..Default::default()
                            },
                            cache: None,
                        })
                })
            },
            gemv_beam_x4: {
                let module = dev
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("t2s.gemv_beam_x4"),
                        source: wgpu::ShaderSource::Wgsl(GEMV_BEAM_X4_SHADER.into()),
                    });
                [2, 3, 4].map(|rows| {
                    dev.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("t2s.gemv_beam_x4"),
                            layout: Some(&lin_ln_layout),
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[("beam_rows", f64::from(rows))],
                                ..Default::default()
                            },
                            cache: None,
                        })
                })
            },
            gemm: make_pipeline(&dev.device, "t2s.gemm", GEMM_SHADER, &lin_ln_layout),
            tiled_gemm: make_pipeline(
                &dev.device,
                "t2s.tiled_gemm",
                crate::gpu::shaders::TILED_GEMM_SHADER,
                &lin_ln_layout,
            ),
            kv_write: make_pipeline(&dev.device, "t2s.kv_write", KV_WRITE_SHADER, &kv_layout),
            attention: make_pipeline(&dev.device, "t2s.attention", ATTENTION_SHADER, &attn_layout),
            attention_beam: attn_beam_layout.as_ref().map(|layout| {
                make_pipeline(
                    &dev.device,
                    "t2s.attention_beam",
                    ATTENTION_BEAM_SHADER,
                    layout,
                )
            }),
            gelu: make_pipeline(&dev.device, "t2s.gelu", GELU_SHADER, &gelu_layout),
            add: make_pipeline(&dev.device, "t2s.add", ADD_SHADER, &add_layout),
        };

        let bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            make_bind_group(&dev.device, layout, label, bufs)
        };

        let add_bg = bg(
            "t2s.bg.add",
            &add_bgl,
            &[&uniforms.add, &scratch.x, &scratch.proj],
        );
        let gelu_bg = bg("t2s.bg.gelu", &gelu_bgl, &[&uniforms.gelu, &scratch.fc]);
        let lnf_bg = bg(
            "t2s.bg.lnf",
            &lin_ln_bgl,
            &[
                &uniforms.ln_layer,
                &scratch.x,
                &weights.lnf_w,
                &weights.lnf_b,
                &scratch.hidden,
            ],
        );
        let final_norm_bg = bg(
            "t2s.bg.final_norm",
            &lin_ln_bgl,
            &[
                &uniforms.ln_final,
                &scratch.hidden,
                &weights.final_norm_w,
                &weights.final_norm_b,
                &scratch.norm,
            ],
        );
        let head_bg = bg(
            "t2s.bg.head",
            &lin_ln_bgl,
            &[
                &uniforms.lin_head,
                &scratch.norm,
                &weights.head_w,
                &weights.head_b,
                &logits_buf,
            ],
        );

        let lnf_add_bg = bg(
            "t2s.bg.lnf_add",
            &ln_add_bgl,
            &[
                &uniforms.ln_layer,
                &scratch.x,
                &weights.lnf_w,
                &weights.lnf_b,
                &scratch.hidden,
                &scratch.proj,
            ],
        );
        let mut bgs = BindGroups {
            ln1: Vec::with_capacity(T2S_LAYERS),
            ln2: Vec::with_capacity(T2S_LAYERS),
            ln1_add: Vec::with_capacity(T2S_LAYERS - 1),
            ln2_add: Vec::with_capacity(T2S_LAYERS),
            lnf_add: lnf_add_bg,
            qkv: Vec::with_capacity(T2S_LAYERS),
            kv: Vec::with_capacity(T2S_LAYERS),
            attn: Vec::with_capacity(T2S_LAYERS),
            proj: Vec::with_capacity(T2S_LAYERS),
            fc: Vec::with_capacity(T2S_LAYERS),
            mlp: Vec::with_capacity(T2S_LAYERS),
            lnf: lnf_bg,
            final_norm: final_norm_bg,
            gelu: gelu_bg,
            add: add_bg,
        };
        let gpt = weights.gpt.as_deref();
        for (i, (lw, kvl)) in weights.layers.iter().zip(kv.iter()).enumerate() {
            let gw = gpt.map(|layers| &layers[i]);
            bgs.ln1.push(bg(
                &format!("t2s.bg.ln1.{i}"),
                &lin_ln_bgl,
                &[
                    &uniforms.ln_layer,
                    &scratch.x,
                    &lw.ln1_w,
                    &lw.ln1_b,
                    &scratch.norm,
                ],
            ));
            bgs.ln2.push(bg(
                &format!("t2s.bg.ln2.{i}"),
                &lin_ln_bgl,
                &[
                    &uniforms.ln_layer,
                    &scratch.x,
                    &lw.ln2_w,
                    &lw.ln2_b,
                    &scratch.norm,
                ],
            ));
            if i > 0 {
                bgs.ln1_add.push(bg(
                    &format!("t2s.bg.ln1_add.{i}"),
                    &ln_add_bgl,
                    &[
                        &uniforms.ln_layer,
                        &scratch.x,
                        &lw.ln1_w,
                        &lw.ln1_b,
                        &scratch.norm,
                        &scratch.proj,
                    ],
                ));
            }
            bgs.ln2_add.push(bg(
                &format!("t2s.bg.ln2_add.{i}"),
                &ln_add_bgl,
                &[
                    &uniforms.ln_layer,
                    &scratch.x,
                    &lw.ln2_w,
                    &lw.ln2_b,
                    &scratch.norm,
                    &scratch.proj,
                ],
            ));
            if let Some(gw) = gw {
                bgs.qkv.push(bg(
                    &format!("t2s.bg.qkv.{i}"),
                    &lin_ln_bgl,
                    &[
                        &uniforms.lin_qkv,
                        &scratch.norm,
                        &gw.qkv_w,
                        &lw.qkv_b,
                        &scratch.qkv,
                    ],
                ));
            }
            bgs.kv.push(bg(
                &format!("t2s.bg.kv.{i}"),
                &kv_bgl,
                &[&uniforms.kv_attn, &scratch.qkv, &kvl.k, &kvl.v],
            ));
            bgs.attn.push(bg(
                &format!("t2s.bg.attn.{i}"),
                &attn_bgl,
                &[
                    &uniforms.kv_attn,
                    &scratch.qkv,
                    &kvl.k,
                    &kvl.v,
                    &scratch.attn,
                ],
            ));
            if let Some(gw) = gw {
                bgs.proj.push(bg(
                    &format!("t2s.bg.proj.{i}"),
                    &lin_ln_bgl,
                    &[
                        &uniforms.lin_proj,
                        &scratch.attn,
                        &gw.proj_w,
                        &lw.proj_b,
                        &scratch.proj,
                    ],
                ));
            }
            if let Some(gw) = gw {
                bgs.fc.push(bg(
                    &format!("t2s.bg.fc.{i}"),
                    &lin_ln_bgl,
                    &[
                        &uniforms.lin_fc,
                        &scratch.norm,
                        &gw.fc_w,
                        &lw.fc_b,
                        &scratch.fc,
                    ],
                ));
            }
            if let Some(gw) = gw {
                bgs.mlp.push(bg(
                    &format!("t2s.bg.mlp.{i}"),
                    &lin_ln_bgl,
                    &[
                        &uniforms.lin_mlp,
                        &scratch.fc,
                        &gw.mlp_w,
                        &lw.mlp_b,
                        &scratch.proj,
                    ],
                ));
            }
        }

        // W8 state for grouped-int8 checkpoints: one packed weight copy with two
        // activation-precision paths. A8 quantizes activations on the fly and
        // uses dp4a (sampled decoding); A32 keeps FP32 activations and
        // dequantizes weights in-register (greedy / teacher-forced forwards).
        let w8 = if let Some(w8_layers) = w8_weights {
            let pipe = |label: &str,
                        layout: &wgpu::PipelineLayout,
                        wgsl: &str,
                        constants: &[(&str, f64)]|
             -> wgpu::ComputePipeline {
                let module = dev.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                });
                dev.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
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
            };
            // ---- A8 path ----
            let prep_row = pipe(
                "t2s.w8a8_prep_row",
                &prep_layout,
                W8A8_PREPARE_SHADER,
                &[("interleaved", 0.0)],
            );
            let prep_inter = pipe(
                "t2s.w8a8_prep_inter",
                &prep_layout,
                W8A8_PREPARE_SHADER,
                &[("interleaved", 1.0)],
            );
            let gemv_a8 = std::array::from_fn(|ri| {
                let rows = ri + 1;
                std::array::from_fn(|oi| {
                    pipe(
                        &format!("t2s.w8a8_gemv.r{rows}.o{oi}"),
                        &w8_layout,
                        W8A8_GEMV_SHADER,
                        &[("beam_rows", rows as f64), ("out_mode", oi as f64)],
                    )
                })
            });
            let gemm_a8 = pipe("t2s.w8a8_gemm", &w8_layout, W8A8_GEMM_SHADER, &[]);
            let gemm_a8_64 = pipe("t2s.w8a8_gemm64", &w8_layout, W8A8_GEMM64_SHADER, &[]);
            // ---- A32 path ----
            let gemv_a32 = std::array::from_fn(|ii| {
                let inter = ii != 0;
                std::array::from_fn(|ri| {
                    let rows = ri + 1;
                    std::array::from_fn(|oi| {
                        pipe(
                            &format!("t2s.w8a32_gemv.i{ii}.r{rows}.o{oi}"),
                            &w8a32_layout,
                            W8A32_GEMV_SHADER,
                            &[
                                ("beam_rows", rows as f64),
                                ("out_mode", oi as f64),
                                ("x_interleaved", f64::from(inter)),
                            ],
                        )
                    })
                })
            });
            let gemm_a32 = pipe("t2s.w8a32_gemm", &w8a32_layout, W8A32_GEMM_SHADER, &[]);
            let a8_scales = storage_buffer(
                &dev.device,
                MAX_SEQ * W8A8_NG_5120 as usize,
                "t2s.w8.a8_scales",
            );
            let a8_quads = storage_buffer(
                &dev.device,
                MAX_SEQ * W8A8_NG_5120 as usize * 16,
                "t2s.w8.a8_quads",
            );
            let u_1280 = uniform_buffer(&dev.device, "t2s.w8a8.prep1280");
            dev.queue.write_buffer(
                &u_1280,
                0,
                bytemuck::cast_slice(&[DIM as u32, W8A8_NG_1280, 0u32, 0u32]),
            );
            let u_5120 = uniform_buffer(&dev.device, "t2s.w8a8.prep5120");
            dev.queue.write_buffer(
                &u_5120,
                0,
                bytemuck::cast_slice(&[FF_DIM as u32, W8A8_NG_5120, 0u32, 0u32]),
            );
            let prep_bg = |label: &str, u: &wgpu::Buffer, x: &wgpu::Buffer| {
                make_bind_group(
                    &dev.device,
                    &prep_bgl,
                    label,
                    &[u, x, &a8_scales, &a8_quads],
                )
            };
            let prep_norm = prep_bg("t2s.w8a8.prep_norm", &u_1280, &scratch.norm);
            let prep_proj = prep_bg("t2s.w8a8.prep_proj", &u_1280, &scratch.attn);
            let prep_mlp = prep_bg("t2s.w8a8.prep_mlp", &u_5120, &scratch.fc);
            let mut a8_qkv = Vec::with_capacity(T2S_LAYERS);
            let mut a8_proj = Vec::with_capacity(T2S_LAYERS);
            let mut a8_fc = Vec::with_capacity(T2S_LAYERS);
            let mut a8_mlp = Vec::with_capacity(T2S_LAYERS);
            let mut a32_qkv = Vec::with_capacity(T2S_LAYERS);
            let mut a32_proj = Vec::with_capacity(T2S_LAYERS);
            let mut a32_fc = Vec::with_capacity(T2S_LAYERS);
            let mut a32_mlp = Vec::with_capacity(T2S_LAYERS);
            for (i, lw) in w8_layers.iter().enumerate() {
                let bias = &weights.layers[i];
                let a8_bg = |label: &str, u: &wgpu::Buffer, w: &wgpu::Buffer, sw: &wgpu::Buffer, b: &wgpu::Buffer, y: &wgpu::Buffer| {
                    make_bind_group(
                        &dev.device,
                        &w8_bgl,
                        label,
                        &[u, &a8_quads, &a8_scales, w, sw, b, y],
                    )
                };
                let a32_bg = |label: &str, u: &wgpu::Buffer, x: &wgpu::Buffer, w: &wgpu::Buffer, sw: &wgpu::Buffer, b: &wgpu::Buffer, y: &wgpu::Buffer| {
                    make_bind_group(&dev.device, &w8a32_bgl, label, &[u, x, w, sw, b, y])
                };
                // A8 bindings read the prepared activation buffers.
                a8_qkv.push(a8_bg(
                    &format!("t2s.bg.w8a8.qkv.{i}"),
                    &uniforms.lin_qkv,
                    &lw.qkv_w8,
                    &lw.qkv_sw,
                    &bias.qkv_b,
                    &scratch.qkv,
                ));
                a8_proj.push(a8_bg(
                    &format!("t2s.bg.w8a8.proj.{i}"),
                    &uniforms.lin_proj,
                    &lw.proj_w8,
                    &lw.proj_sw,
                    &bias.proj_b,
                    &scratch.proj,
                ));
                a8_fc.push(a8_bg(
                    &format!("t2s.bg.w8a8.fc.{i}"),
                    &uniforms.lin_fc,
                    &lw.fc_w8,
                    &lw.fc_sw,
                    &bias.fc_b,
                    &scratch.fc,
                ));
                a8_mlp.push(a8_bg(
                    &format!("t2s.bg.w8a8.mlp.{i}"),
                    &uniforms.lin_mlp,
                    &lw.mlp_w8,
                    &lw.mlp_sw,
                    &bias.mlp_b,
                    &scratch.proj,
                ));
                // A32 bindings read the FP32 activation buffer directly.
                a32_qkv.push(a32_bg(
                    &format!("t2s.bg.w8a32.qkv.{i}"),
                    &uniforms.lin_qkv,
                    &scratch.norm,
                    &lw.qkv_w8,
                    &lw.qkv_sw,
                    &bias.qkv_b,
                    &scratch.qkv,
                ));
                a32_proj.push(a32_bg(
                    &format!("t2s.bg.w8a32.proj.{i}"),
                    &uniforms.lin_proj,
                    &scratch.attn,
                    &lw.proj_w8,
                    &lw.proj_sw,
                    &bias.proj_b,
                    &scratch.proj,
                ));
                a32_fc.push(a32_bg(
                    &format!("t2s.bg.w8a32.fc.{i}"),
                    &uniforms.lin_fc,
                    &scratch.norm,
                    &lw.fc_w8,
                    &lw.fc_sw,
                    &bias.fc_b,
                    &scratch.fc,
                ));
                a32_mlp.push(a32_bg(
                    &format!("t2s.bg.w8a32.mlp.{i}"),
                    &uniforms.lin_mlp,
                    &scratch.fc,
                    &lw.mlp_w8,
                    &lw.mlp_sw,
                    &bias.mlp_b,
                    &scratch.proj,
                ));
            }
            Some(W8State {
                a8: W8a8Path {
                    prep_row,
                    prep_inter,
                    gemv: gemv_a8,
                    gemm: gemm_a8,
                    gemm64: gemm_a8_64,
                    prep_norm,
                    prep_proj,
                    prep_mlp,
                    qkv: a8_qkv,
                    proj: a8_proj,
                    fc: a8_fc,
                    mlp: a8_mlp,
                },
                a32: W8a32Path {
                    gemv: gemv_a32,
                    gemm: gemm_a32,
                    qkv: a32_qkv,
                    proj: a32_proj,
                    fc: a32_fc,
                    mlp: a32_mlp,
                },
                _a8_scales: a8_scales,
                _a8_quads: a8_quads,
                _prep_uniforms: [u_1280, u_5120],
                _weights: w8_layers,
            })
        } else {
            None
        };

        Ok(Self {
            t2s,
            device: dev.device,
            queue: dev.queue,
            adapter: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            _weights: weights,
            scratch,
            _kv: kv,
            kv_bgl,
            attn_bgl,
            attn_beam_bgl,
            uniforms,
            beam_params,
            logits_staging,
            logits_buf: RefCell::new(logits_buf),
            logits_cap_rows: Cell::new(initial_logits_rows),
            head_bg: RefCell::new(head_bg),
            lin_ln_bgl,
            _pipes: pipes,
            w8,
            bgs,
            primed: Cell::new(false),
        })
    }
}
