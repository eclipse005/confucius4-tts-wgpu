//! GPU-resident BigVGAN v2 vocoder (wgpu 30, f32, Vulkan).
//!
//! Mirrors [`crate::bigvgan::BigVgan`] end to end on the GPU:
//!
//! ```text
//! conv_pre -> 6 x (ConvTranspose1d -> mean of 3 AMPBlock1) -> SnakeBeta -> conv_post -> clamp
//! ```
//!
//! Every neural operation runs on the GPU: the dilated/residual convolutions,
//! transposed convolutions, alias-free upsample2 -> SnakeBeta -> downsample2,
//! block averaging and the final activation. Weight-norm folding and the
//! one-time checkpoint layout transposes happen at load; all folded weights
//! stay resident on the device. Activations use a time-major `[time, channels]`
//! layout internally, and a cached scratch/uniform pool grows to the largest
//! input seen so far, so longer/dynamic inputs work without a fixed sample
//! ceiling.
//!
//! There is no CPU fallback: the adapter is selected through the same
//! shared GPU device helper as the T2S/S2A stages.

use anyhow::{anyhow, bail, Context, Result};
use std::cell::{Cell, RefCell};
use std::path::Path;

use crate::bigvgan::{Activation1d, BigVgan, Conv, TransposedConv};
use crate::config::BigVganCfg;
use crate::gpu::bindings::{
    make_bind_group, make_layout, make_pipeline, make_pipeline_layout, BindingKind,
};
use crate::gpu::buffers::storage_buffer;
use crate::gpu::device::{open_device, AdapterReport};
use crate::gpu::layout::conv_weight_tap_in_out;
use crate::gpu::dispatch::Batch;
use crate::gpu::readback::{download_f32, ReadbackLabel};
use crate::gpu::shaders::{validate_shader, TILED_CONV_SHADER};
use crate::gpu::upload::BulkUploader;

const READBACK: ReadbackLabel = ReadbackLabel {
    resource: "bigvgan",
    error_prefix: "bigvgan ",
    callback_with_source: false,
};

// ---------------------------------------------------------------------------
// WGSL shaders
// ---------------------------------------------------------------------------

const CONV_SHADER: &str = include_str!("shaders/bigvgan/conv.wgsl");

const TRANSPOSE_CONV_SHADER: &str = include_str!("shaders/bigvgan/transpose_conv.wgsl");

const TRANSPOSE_CONV_VEC_SHADER: &str =
    include_str!("shaders/bigvgan/transpose_conv_vec.wgsl");

const ACTIVATION_SHADER: &str = include_str!("shaders/bigvgan/activation.wgsl");

const ADD_SHADER: &str = include_str!("shaders/bigvgan/add.wgsl");

const SCALE_SHADER: &str = include_str!("shaders/bigvgan/scale.wgsl");

const FINAL_SHADER: &str = include_str!("shaders/bigvgan/final.wgsl");

/// Output tile of the fused activation kernel (must match activation.wgsl).
const ACT_TILE_W: u32 = 16;
const ACT_TILE_C: u32 = 16;

/// Every WGSL source compiled by this module, for static Naga validation.
pub const SHADERS: &[(&str, &str)] = &[
    ("bigvgan_conv", CONV_SHADER),
    ("bigvgan_tiled_conv", TILED_CONV_SHADER),
    ("bigvgan_transpose_conv_vec", TRANSPOSE_CONV_VEC_SHADER),
    ("bigvgan_transpose_conv", TRANSPOSE_CONV_SHADER),
    ("bigvgan_activation", ACTIVATION_SHADER),
    ("bigvgan_add", ADD_SHADER),
    ("bigvgan_scale", SCALE_SHADER),
    ("bigvgan_final", FINAL_SHADER),
];

/// Parse and Naga-validate one BigVGAN WGSL source, enforcing the 16 KiB
/// workgroup-storage ceiling. Returns total workgroup bytes used.
pub fn validate_bigvgan_shader(name: &str, wgsl: &str) -> Result<u32> {
    validate_shader(name, wgsl)
}

// ---------------------------------------------------------------------------
// Device-side weights
// ---------------------------------------------------------------------------

struct GpuConv {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
}

struct GpuTransposedConv {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    pad: usize,
}

struct GpuActivation {
    /// `logscale ? exp(alpha[c]) : alpha[c]`, precomputed at upload.
    a: wgpu::Buffer,
    /// `1.0 / ((logscale ? exp(beta[c]) : beta[c]) + 1e-9)`, or the alpha
    /// variant when the checkpoint has no beta, precomputed at upload.
    inv_b: wgpu::Buffer,
    up_filter: wgpu::Buffer,
    down_filter: wgpu::Buffer,
    channels: usize,
}

struct GpuAmpBlock {
    convs1: Vec<GpuConv>,
    convs2: Vec<GpuConv>,
    acts: Vec<GpuActivation>,
}

struct GpuWeights {
    conv_pre: GpuConv,
    ups: Vec<GpuTransposedConv>,
    resblocks: Vec<GpuAmpBlock>,
    activation_post: GpuActivation,
    conv_post: GpuConv,
}

fn upload_conv(up: &mut BulkUploader<'_>, conv: &Conv, label: &str) -> Result<GpuConv> {
    let (cout, cin, ks) = (conv.cout, conv.cin, conv.ks);
    if conv.w.len() != cout * cin * ks {
        bail!(
            "bigvgan-gpu: {label} has {} weight values, expected {cout}x{cin}x{ks}",
            conv.w.len()
        );
    }
    if conv.b.len() != cout {
        bail!(
            "bigvgan-gpu: {label}.bias has {} values, expected {cout}",
            conv.b.len()
        );
    }
    // PyTorch Conv1d is [cout, cin, ks]; the shader wants [ks, cin, cout].
    let t = conv_weight_tap_in_out(&conv.w, cout, cin, ks);
    let w = up.push(&format!("{label}.w"), &t);
    let b = up.push(&format!("{label}.b"), &conv.b);
    Ok(GpuConv {
        w,
        b,
        cin,
        cout,
        ks,
        dilation: conv.dilation,
    })
}

fn upload_transposed_conv(
    up: &mut BulkUploader<'_>,
    conv: &TransposedConv,
    label: &str,
) -> Result<GpuTransposedConv> {
    if conv.ks < conv.stride {
        bail!(
            "bigvgan-gpu: {label} kernel {} is smaller than stride {}",
            conv.ks,
            conv.stride
        );
    }
    let pad = (conv.ks - conv.stride) / 2;
    let (cin, cout, ks) = (conv.cin, conv.cout, conv.ks);
    if conv.w.len() != cin * cout * ks {
        bail!(
            "bigvgan-gpu: {label} has {} weight values, expected {cin}x{cout}x{ks}",
            conv.w.len()
        );
    }
    if conv.b.len() != cout {
        bail!(
            "bigvgan-gpu: {label}.bias has {} values, expected {cout}",
            conv.b.len()
        );
    }
    // PyTorch ConvTranspose1d is [cin, cout, ks]; the shader wants [ks, cin, cout].
    let mut t = vec![0.0f32; ks * cin * cout];
    for i in 0..cin {
        for o in 0..cout {
            let src_base = (i * cout + o) * ks;
            for k in 0..ks {
                t[(k * cin + i) * cout + o] = conv.w[src_base + k];
            }
        }
    }
    let w = up.push(&format!("{label}.w"), &t);
    let b = up.push(&format!("{label}.b"), &conv.b);
    Ok(GpuTransposedConv {
        w,
        b,
        cin,
        cout,
        ks,
        stride: conv.stride,
        pad,
    })
}

fn upload_activation(
    up: &mut BulkUploader<'_>,
    act: &Activation1d,
    logscale: bool,
    label: &str,
) -> Result<GpuActivation> {
    let channels = act.alpha.len();
    if channels == 0 {
        bail!("bigvgan-gpu: {label} has no channels");
    }
    if act.up_filter.len() != 12 || act.down_filter.len() != 12 {
        bail!(
            "bigvgan-gpu: {label} alias-free filters are {} / {} taps, expected 12",
            act.up_filter.len(),
            act.down_filter.len()
        );
    }
    if let Some(b) = &act.beta {
        if b.len() != channels {
            bail!(
                "bigvgan-gpu: {label}.beta has {} values, expected {channels}",
                b.len()
            );
        }
    }
    // Fold the per-channel Snake/SnakeBeta constants once so the kernel does
    // no exp() or division on every sample.
    let mut a = vec![0.0f32; channels];
    let mut inv_b = vec![0.0f32; channels];
    for c in 0..channels {
        let av = if logscale {
            act.alpha[c].exp()
        } else {
            act.alpha[c]
        };
        let bv = match &act.beta {
            Some(b) => {
                if logscale {
                    b[c].exp()
                } else {
                    b[c]
                }
            }
            None => av,
        };
        a[c] = av;
        inv_b[c] = 1.0 / (bv + 1.0e-9);
    }
    let a = up.push(&format!("{label}.a"), &a);
    let inv_b = up.push(&format!("{label}.inv_b"), &inv_b);
    let up_filter = up.push(&format!("{label}.up_filter"), &act.up_filter);
    let down_filter = up.push(&format!("{label}.down_filter"), &act.down_filter);
    Ok(GpuActivation {
        a,
        inv_b,
        up_filter,
        down_filter,
        channels,
    })
}

fn upload_weights(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    model: &BigVgan,
) -> Result<GpuWeights> {
    let mut up = BulkUploader::new(device, queue);
    let conv_pre = upload_conv(&mut up, &model.conv_pre, "conv_pre")?;
    let mut ups = Vec::with_capacity(model.ups.len());
    for (i, u) in model.ups.iter().enumerate() {
        ups.push(upload_transposed_conv(&mut up, u, &format!("ups.{i}.0"))?);
    }
    let logscale = model.cfg.snake_logscale;
    let mut resblocks = Vec::with_capacity(model.resblocks.len());
    for (i, b) in model.resblocks.iter().enumerate() {
        let mut convs1 = Vec::with_capacity(b.convs1.len());
        let mut convs2 = Vec::with_capacity(b.convs2.len());
        let mut acts = Vec::with_capacity(b.acts.len());
        for (d, c) in b.convs1.iter().enumerate() {
            convs1.push(upload_conv(&mut up, c, &format!("resblocks.{i}.convs1.{d}"))?);
        }
        for (d, c) in b.convs2.iter().enumerate() {
            convs2.push(upload_conv(&mut up, c, &format!("resblocks.{i}.convs2.{d}"))?);
        }
        for (a, c) in b.acts.iter().enumerate() {
            acts.push(upload_activation(
                &mut up,
                c,
                logscale,
                &format!("resblocks.{i}.activations.{a}"),
            )?);
        }
        resblocks.push(GpuAmpBlock {
            convs1,
            convs2,
            acts,
        });
    }
    let activation_post =
        upload_activation(&mut up, &model.activation_post, logscale, "activation_post")?;
    let conv_post = upload_conv(&mut up, &model.conv_post, "conv_post")?;
    if conv_post.cout != 1 {
        bail!(
            "bigvgan-gpu: conv_post produces {} channels, expected 1",
            conv_post.cout
        );
    }
    up.flush();
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("poll after bigvgan weight upload: {e:?}"))?;
    Ok(GpuWeights {
        conv_pre,
        ups,
        resblocks,
        activation_post,
        conv_post,
    })
}

// ---------------------------------------------------------------------------
// Pipelines, dispatch planning, readback
// ---------------------------------------------------------------------------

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

struct Pipelines {
    conv: wgpu::ComputePipeline,
    tiled_conv: wgpu::ComputePipeline,
    tiled_conv_add: wgpu::ComputePipeline,
    transpose_conv: wgpu::ComputePipeline,
    transpose_conv_vec: wgpu::ComputePipeline,
    activation: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    scale: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
}

struct Layouts {
    conv: wgpu::BindGroupLayout,
    act: wgpu::BindGroupLayout,
    add: wgpu::BindGroupLayout,
    rw: wgpu::BindGroupLayout,
}

fn grid_split(total: u32, max_dim: u32) -> Result<(u32, u32, u32)> {
    if total == 0 {
        return Ok((0, 0, 1));
    }
    let max_dim = max_dim.max(1);
    let x = total.min(max_dim);
    let y = total.div_ceil(x);
    if y > max_dim {
        bail!(
            "bigvgan-gpu: {total} workgroups exceed the per-dimension limit {max_dim} squared"
        );
    }
    Ok((x, y, 1))
}

fn as_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| anyhow!("bigvgan-gpu: {what} {v} exceeds u32"))
}

type Trace<'a> = &'a mut dyn FnMut(&str, &[f32], usize, usize);

fn reborrow_trace<'a, 'b>(trace: &'a mut Option<Trace<'b>>) -> Option<Trace<'a>>
where
    'b: 'a,
{
    match trace {
        Some(t) => Some(&mut **t),
        None => None,
    }
}

struct Plan<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    batch: Batch<'a>,
    uniforms: &'a mut Vec<wgpu::Buffer>,
    uniform_used: usize,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl<'a> Plan<'a> {
    fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        primed: &'a Cell<bool>,
        uniforms: &'a mut Vec<wgpu::Buffer>,
    ) -> Self {
        Self {
            device,
            queue,
            batch: Batch::new(device, queue, primed, "bigvgan-forward"),
            uniforms,
            uniform_used: 0,
            bind_groups: Vec::new(),
        }
    }

    fn uniform(&mut self, words: &[u32]) -> wgpu::Buffer {
        let idx = self.uniform_used;
        if idx == self.uniforms.len() {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bigvgan.uniform"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.uniforms.push(buf);
        }
        self.uniform_used += 1;
        let buf = self.uniforms[idx].clone();
        let mut full = [0u32; 16];
        for (slot, w) in full.iter_mut().zip(words.iter()) {
            *slot = *w;
        }
        self.queue
            .write_buffer(&buf, 0, bytemuck::cast_slice(&full));
        buf
    }

    fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: wgpu::BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        if workgroups.0 == 0 || workgroups.1 == 0 || workgroups.2 == 0 {
            return;
        }
        self.batch.dispatch(pipeline, &bind_group, workgroups);
        self.bind_groups.push(bind_group);
    }
}

// ---------------------------------------------------------------------------
// Public GPU vocoder
// ---------------------------------------------------------------------------

/// Reusable per-device scratch, sized up on demand. Bind groups are never
/// cached here, so growing the pool cannot leave stale bindings behind.
struct ScratchCache {
    pool: Vec<wgpu::Buffer>,
    pool_elems: usize,
    mel: Option<wgpu::Buffer>,
    mel_elems: usize,
    uniforms: Vec<wgpu::Buffer>,
}

impl ScratchCache {
    fn new() -> Self {
        Self {
            pool: Vec::new(),
            pool_elems: 0,
            mel: None,
            mel_elems: 0,
            uniforms: Vec::new(),
        }
    }
}

pub struct BigVganGpu {
    cfg: BigVganCfg,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterReport,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    weights: GpuWeights,
    pipes: Pipelines,
    layouts: Layouts,
    max_wg: u32,
    primed: Cell<bool>,
    cache: RefCell<ScratchCache>,
}

impl BigVganGpu {
    /// Open the Vulkan adapter (`None` selects the first discrete Vulkan GPU;
    /// an explicit spec follows the shared GPU device helper) and upload
    /// the folded BigVGAN weights once. No CPU fallback exists.
    pub fn load(weights_path: &Path, cfg: BigVganCfg, device_spec: Option<&str>) -> Result<Self> {
        let dev = open_device(device_spec)?;
        let model = BigVgan::load(weights_path, cfg.clone())?;
        let weights = upload_weights(&dev.device, &dev.queue, &model)?;
        drop(model);

        use BindingKind::{Read as R, Uniform as U, Write as W};
        let layouts = Layouts {
            conv: make_layout(&dev.device, "bigvgan.conv", &[U, R, R, R, W]),
            act: make_layout(&dev.device, "bigvgan.act", &[U, R, R, R, R, R, W]),
            add: make_layout(&dev.device, "bigvgan.add", &[U, W, R]),
            rw: make_layout(&dev.device, "bigvgan.rw", &[U, W]),
        };
        let pl_conv = make_pipeline_layout(&dev.device, "bigvgan.pl.conv", &layouts.conv);
        let pl_act = make_pipeline_layout(&dev.device, "bigvgan.pl.act", &layouts.act);
        let pl_add = make_pipeline_layout(&dev.device, "bigvgan.pl.add", &layouts.add);
        let pl_rw = make_pipeline_layout(&dev.device, "bigvgan.pl.rw", &layouts.rw);
        let pipes = Pipelines {
            conv: make_pipeline(&dev.device, "bigvgan.conv", CONV_SHADER, &pl_conv),
            tiled_conv: make_pipeline(&dev.device, "bigvgan.tiled_conv", TILED_CONV_SHADER, &pl_conv),
            tiled_conv_add: make_pipeline_const(
                &dev.device,
                "bigvgan.tiled_conv_add",
                TILED_CONV_SHADER,
                &pl_conv,
                &[("add_residual", 1.0)],
            ),
            transpose_conv: make_pipeline(
                &dev.device,
                "bigvgan.transpose_conv",
                TRANSPOSE_CONV_SHADER,
                &pl_conv,
            ),
            transpose_conv_vec: make_pipeline(
                &dev.device,
                "bigvgan.transpose_conv_vec",
                TRANSPOSE_CONV_VEC_SHADER,
                &pl_conv,
            ),
            activation: make_pipeline(
                &dev.device,
                "bigvgan.activation",
                ACTIVATION_SHADER,
                &pl_act,
            ),
            add: make_pipeline(&dev.device, "bigvgan.add", ADD_SHADER, &pl_add),
            scale: make_pipeline(&dev.device, "bigvgan.scale", SCALE_SHADER, &pl_rw),
            finalize: make_pipeline(&dev.device, "bigvgan.final", FINAL_SHADER, &pl_rw),
        };
        let max_wg = dev.device.limits().max_compute_workgroups_per_dimension.max(1);
        Ok(Self {
            cfg,
            device: dev.device,
            queue: dev.queue,
            adapter: dev.report,
            _instance: dev._instance,
            _adapter: dev._adapter,
            weights,
            pipes,
            layouts,
            max_wg,
            primed: Cell::new(false),
            cache: RefCell::new(ScratchCache::new()),
        })
    }

    /// The adapter actually opened.
    pub fn adapter(&self) -> &AdapterReport {
        &self.adapter
    }

    pub fn describe(&self) -> String {
        self.adapter.summary()
    }

    pub fn cfg(&self) -> &BigVganCfg {
        &self.cfg
    }

    fn can_tile_conv(&self, op: &GpuConv, rows: usize) -> Result<bool> {
        if rows == 0 {
            bail!("bigvgan-gpu: conv with zero rows");
        }
        let rows_u = as_u32(rows, "conv rows")?;
        let cin = as_u32(op.cin, "conv cin")?;
        let cout = as_u32(op.cout, "conv cout")?;
        let ntiles_x = cout.div_ceil(64);
        let tiles_y = rows_u.div_ceil(64);
        // The shared conv tile keeps the full left/right context in shared
        // memory (128 rows), so pads above 32 use the scalar path.
        let pad = (op.ks.saturating_sub(1) * op.dilation) / 2;
        // The final mono convolution and oversized grids need the scalar path.
        Ok(cin.is_multiple_of(4)
            && cout.is_multiple_of(4)
            && pad <= 32
            && ntiles_x <= self.max_wg
            && tiles_y <= self.max_wg)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_conv_with_residual(
        &self,
        plan: &mut Plan,
        op: &GpuConv,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
        add_residual: bool,
    ) -> Result<()> {
        if rows == 0 {
            bail!("bigvgan-gpu: conv with zero rows");
        }
        let rows_u = as_u32(rows, "conv rows")?;
        let cin = as_u32(op.cin, "conv cin")?;
        let cout = as_u32(op.cout, "conv cout")?;
        let ntiles_x = cout.div_ceil(64);
        let ks = as_u32(op.ks, "conv ks")?;
        let dilation = as_u32(op.dilation, "conv dilation")?;
        let tiles_y = rows_u.div_ceil(64);
        let use_tiled = self.can_tile_conv(op, rows)?;
        if add_residual && !use_tiled {
            bail!("bigvgan-gpu: residual conv requires the tiled path");
        }
        let (pipe, grid, uniform) = if use_tiled {
            let uniform = plan.uniform(&[rows_u, cout, cin, ks, dilation]);
            let pipe = if add_residual {
                &self.pipes.tiled_conv_add
            } else {
                &self.pipes.tiled_conv
            };
            (pipe, (ntiles_x, tiles_y, 1), uniform)
        } else {
            let total = ntiles_x
                .checked_mul(rows_u.div_ceil(16))
                .context("bigvgan-gpu: conv workgroup count overflow")?;
            let grid = grid_split(total, self.max_wg)?;
            let uniform = plan.uniform(&[rows_u, cin, cout, ks, dilation, ntiles_x, grid.0, 0]);
            (&self.pipes.conv, grid, uniform)
        };
        let bg = make_bind_group(
            plan.device,
            &self.layouts.conv,
            "bigvgan.conv",
            &[&uniform, x, &op.w, &op.b, y],
        );
        plan.dispatch(pipe, bg, grid);
        Ok(())
    }

    fn launch_conv(
        &self,
        plan: &mut Plan,
        op: &GpuConv,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
    ) -> Result<()> {
        self.launch_conv_with_residual(plan, op, x, y, rows, false)
    }

    fn launch_conv_add(
        &self,
        plan: &mut Plan,
        op: &GpuConv,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
    ) -> Result<()> {
        self.launch_conv_with_residual(plan, op, x, y, rows, true)
    }

    fn launch_transposed_conv(
        &self,
        plan: &mut Plan,
        op: &GpuTransposedConv,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        in_rows: usize,
        out_rows: usize,
    ) -> Result<()> {
        if in_rows == 0 || out_rows == 0 {
            bail!("bigvgan-gpu: transposed conv with zero rows ({in_rows} -> {out_rows})");
        }
        let in_u = as_u32(in_rows, "transposed conv in_rows")?;
        let out_u = as_u32(out_rows, "transposed conv out_rows")?;
        let cin = as_u32(op.cin, "transposed conv cin")?;
        let cout = as_u32(op.cout, "transposed conv cout")?;
        let stride = as_u32(op.stride, "transposed conv stride")?;
        let ntiles_x = cout.div_ceil(64);
        let row_tiles = out_u.div_ceil(16);
        if cin.is_multiple_of(4) && cout.is_multiple_of(4) && stride > 0 {
            let max_phase_rows = out_u.div_ceil(stride);
            let phase_tiles = max_phase_rows.div_ceil(64);
            if ntiles_x <= self.max_wg && phase_tiles <= self.max_wg && stride <= self.max_wg {
                let uniform = plan.uniform(&[
                    in_u,
                    out_u,
                    cin,
                    cout,
                    as_u32(op.ks, "transposed conv ks")?,
                    stride,
                    as_u32(op.pad, "transposed conv pad")?,
                    0,
                ]);
                let bg = make_bind_group(
                    plan.device,
                    &self.layouts.conv,
                    "bigvgan.transpose_conv_vec",
                    &[&uniform, x, &op.w, &op.b, y],
                );
                plan.dispatch(&self.pipes.transpose_conv_vec, bg, (ntiles_x, phase_tiles, stride));
                return Ok(());
            }
        }
        let total = ntiles_x
            .checked_mul(row_tiles)
            .context("bigvgan-gpu: transposed conv workgroup count overflow")?;
        let grid = grid_split(total, self.max_wg)?;
        let uniform = plan.uniform(&[
            in_u,
            out_u,
            cin,
            cout,
            as_u32(op.ks, "transposed conv ks")?,
            stride,
            as_u32(op.pad, "transposed conv pad")?,
            ntiles_x,
            grid.0,
            0,
            0,
            0,
        ]);
        let bg = make_bind_group(
            plan.device,
            &self.layouts.conv,
            "bigvgan.transpose_conv",
            &[&uniform, x, &op.w, &op.b, y],
        );
        plan.dispatch(&self.pipes.transpose_conv, bg, grid);
        Ok(())
    }

    /// Fused alias-free upsample + Snake/SnakeBeta + downsample.
    fn launch_activation(
        &self,
        plan: &mut Plan,
        act: &GpuActivation,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        t: usize,
        channels: usize,
    ) -> Result<()> {
        if act.channels != channels {
            bail!(
                "bigvgan-gpu: activation has {} channels, expected {channels}",
                act.channels
            );
        }
        let t_u = as_u32(t, "activation t_in")?;
        let channels_u = as_u32(act.channels, "activation channels")?;
        let ntiles_c = channels_u.div_ceil(ACT_TILE_C);
        let t_tiles = t_u.div_ceil(ACT_TILE_W);
        let total = t_tiles
            .checked_mul(ntiles_c)
            .context("bigvgan-gpu: activation workgroup count overflow")?;
        let grid = grid_split(total, self.max_wg)?;
        let uniform = plan.uniform(&[t_u, channels_u, grid.0, ntiles_c, 0, 0, 0, 0]);
        let bg = make_bind_group(
            plan.device,
            &self.layouts.act,
            "bigvgan.activation",
            &[
                &uniform,
                x,
                &act.up_filter,
                &act.down_filter,
                &act.a,
                &act.inv_b,
                y,
            ],
        );
        plan.dispatch(&self.pipes.activation, bg, grid);
        Ok(())
    }

    fn launch_add(
        &self,
        plan: &mut Plan,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let len_u = as_u32(len, "add len")?;
        let grid = grid_split(len_u.div_ceil(256), self.max_wg)?;
        let uniform = plan.uniform(&[len_u, grid.0, 0, 0]);
        let bg = make_bind_group(
            plan.device,
            &self.layouts.add,
            "bigvgan.add",
            &[&uniform, a, b],
        );
        plan.dispatch(&self.pipes.add, bg, grid);
        Ok(())
    }

    fn launch_scale(
        &self,
        plan: &mut Plan,
        x: &wgpu::Buffer,
        len: usize,
        scale: f32,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let len_u = as_u32(len, "scale len")?;
        let grid = grid_split(len_u.div_ceil(256), self.max_wg)?;
        let uniform = plan.uniform(&[len_u, grid.0, scale.to_bits(), 0]);
        let bg = make_bind_group(
            plan.device,
            &self.layouts.rw,
            "bigvgan.scale",
            &[&uniform, x],
        );
        plan.dispatch(&self.pipes.scale, bg, grid);
        Ok(())
    }

    fn launch_final(
        &self,
        plan: &mut Plan,
        x: &wgpu::Buffer,
        len: usize,
        mode: u32,
        lo: f32,
        hi: f32,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let len_u = as_u32(len, "final len")?;
        let grid = grid_split(len_u.div_ceil(256), self.max_wg)?;
        let uniform = plan.uniform(&[
            len_u,
            grid.0,
            mode,
            0,
            lo.to_bits(),
            hi.to_bits(),
            0,
            0,
        ]);
        let bg = make_bind_group(
            plan.device,
            &self.layouts.rw,
            "bigvgan.final",
            &[&uniform, x],
        );
        plan.dispatch(&self.pipes.finalize, bg, grid);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_amp_block(
        &self,
        plan: &mut Plan,
        block: &GpuAmpBlock,
        pool: &[wgpu::Buffer],
        cur_idx: usize,
        sc0: usize,
        sc1: usize,
        act_idx: usize,
        conv1_idx: usize,
        channels: usize,
        t: usize,
        len: usize,
    ) -> Result<usize> {
        let n = block.convs1.len();
        if block.convs2.len() != n || block.acts.len() != 2 * n {
            bail!(
                "bigvgan-gpu: AMP block shape mismatch (convs1={}, convs2={}, acts={})",
                n,
                block.convs2.len(),
                block.acts.len()
            );
        }
        if n == 0 {
            bail!("bigvgan-gpu: AMP block has no convolutions");
        }
        let mut current: Option<usize> = None;
        let mut target = sc0;
        let mut other = sc1;
        for d in 0..n {
            let cur_buf = match current {
                Some(idx) => &pool[idx],
                None => &pool[cur_idx],
            };
            self.launch_activation(plan, &block.acts[2 * d], cur_buf, &pool[act_idx], t, channels)?;
            self.launch_conv(plan, &block.convs1[d], &pool[act_idx], &pool[conv1_idx], t)?;
            self.launch_activation(
                plan,
                &block.acts[2 * d + 1],
                &pool[conv1_idx],
                &pool[act_idx],
                t,
                channels,
            )?;
            if d >= 1 && self.can_tile_conv(&block.convs2[d], t)? {
                // cur_buf is dead after this dilation and distinct from every
                // other scratch buffer, so fuse conv2 + bias + residual in place.
                self.launch_conv_add(plan, &block.convs2[d], &pool[act_idx], cur_buf, t)?;
            } else {
                self.launch_conv(plan, &block.convs2[d], &pool[act_idx], &pool[target], t)?;
                self.launch_add(plan, &pool[target], cur_buf, len)?;
                current = Some(target);
                if d + 1 < n {
                    std::mem::swap(&mut target, &mut other);
                }
            }
        }
        Ok(current.expect("AMP block has at least one convolution"))
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_stage(
        &self,
        plan: &mut Plan,
        trace: &mut Option<Trace<'_>>,
        name: &str,
        buf: &wgpu::Buffer,
        channels: usize,
        frames: usize,
    ) -> Result<()> {
        if let Some(cb) = reborrow_trace(trace) {
            plan.batch.finish();
            let total = channels
                .checked_mul(frames)
                .context("bigvgan-gpu: trace shape overflow")?;
            let tm = download_f32(&self.device, &self.queue, buf, 0, total, READBACK)?;
            // Internal layout is [frames, channels]; the host trace contract
            // (matching the CPU port and .npy fixtures) is [channels, frames].
            let mut cm = vec![0.0f32; total];
            for t in 0..frames {
                let src = &tm[t * channels..(t + 1) * channels];
                for c in 0..channels {
                    cm[c * frames + t] = src[c];
                }
            }
            cb(name, &cm, channels, frames);
        }
        Ok(())
    }

    fn forward_impl(
        &self,
        mel: &[f32],
        frames: usize,
        mut trace: Option<Trace<'_>>,
    ) -> Result<Vec<f32>> {
        let bands = self.cfg.num_mels;
        if frames == 0 {
            bail!("bigvgan-gpu: frames must be positive");
        }
        if frames > i32::MAX as usize {
            bail!("bigvgan-gpu: {frames} frames exceed shader index range");
        }
        let mel_len = bands
            .checked_mul(frames)
            .context("bigvgan-gpu: mel element count overflow")?;
        if mel.len() != mel_len {
            bail!(
                "BigVGAN GPU: {} mel values for {bands} x {frames}",
                mel.len()
            );
        }
        if let Some(&rate) = self.cfg.upsample_rates.iter().find(|&&r| r == 0) {
            bail!("bigvgan-gpu: upsample rate is zero ({rate})");
        }

        // Output time after each upsample stage, computed exactly like the CPU
        // ConvTranspose1d geometry.
        let mut times = Vec::with_capacity(self.weights.ups.len() + 1);
        let mut t = frames;
        times.push(t);
        for u in &self.weights.ups {
            let t_next = t
                .checked_sub(1)
                .and_then(|v| v.checked_mul(u.stride))
                .and_then(|v| v.checked_add(u.ks))
                .and_then(|v| v.checked_sub(2 * u.pad))
                .context("bigvgan-gpu: output time overflow")?;
            if t_next == 0 {
                bail!("bigvgan-gpu: upsample produced zero frames");
            }
            if t_next > i32::MAX as usize {
                bail!("bigvgan-gpu: {t_next} output frames exceed shader index range");
            }
            times.push(t_next);
            t = t_next;
        }

        let mut max_tc = frames
            .checked_mul(self.weights.conv_pre.cout)
            .context("bigvgan-gpu: conv_pre scratch overflow")?;
        for i in 0..self.weights.ups.len() {
            let tc = times[i + 1]
                .checked_mul(self.weights.ups[i].cout)
                .context("bigvgan-gpu: stage scratch overflow")?;
            max_tc = max_tc.max(tc);
        }
        let post_t = *times.last().context("bigvgan-gpu: no output time")?;
        let post_c = self.weights.activation_post.channels;
        let post_tc = post_t
            .checked_mul(post_c)
            .context("bigvgan-gpu: activation_post scratch overflow")?;
        max_tc = max_tc.max(post_tc);
        max_tc = max_tc.max(post_t);

        let max_buffer = self.device.limits().max_buffer_size;
        let check_elems = |elems: usize, what: &str| -> Result<()> {
            if elems > u32::MAX as usize {
                bail!("bigvgan-gpu: {what} has {elems} elements, exceeding u32");
            }
            let bytes = elems
                .checked_mul(4)
                .context("bigvgan-gpu: buffer byte size overflow")? as u64;
            if bytes > max_buffer {
                bail!(
                    "bigvgan-gpu: {what} needs {bytes} bytes, exceeding device buffer limit {max_buffer}"
                );
            }
            Ok(())
        };
        check_elems(mel_len, "mel input")?;
        check_elems(max_tc, "scratch buffer")?;

        let mut cache = self.cache.borrow_mut();
        if cache.pool.len() != 6 || cache.pool_elems < max_tc {
            let mut pool = Vec::with_capacity(6);
            for i in 0..6 {
                pool.push(storage_buffer(
                    &self.device,
                    max_tc,
                    &format!("bigvgan.pool{i}"),
                ));
            }
            cache.pool = pool;
            cache.pool_elems = max_tc;
        }
        if cache.mel.is_none() || cache.mel_elems < mel_len {
            cache.mel = Some(storage_buffer(&self.device, mel_len, "bigvgan.mel"));
            cache.mel_elems = mel_len;
        }
        let ScratchCache {
            pool,
            mel: mel_slot,
            uniforms,
            ..
        } = &mut *cache;
        let mel_buf = mel_slot.as_ref().expect("mel buffer allocated above");

        // Host input layout is (bands, frames), same as the CPU port and the
        // raw f32 CLI file; upload transposed to the GPU time-major layout.
        let mut mel_t = vec![0.0f32; mel_len];
        for c in 0..bands {
            let row = &mel[c * frames..(c + 1) * frames];
            for ti in 0..frames {
                mel_t[ti * bands + c] = row[ti];
            }
        }
        self.queue
            .write_buffer(mel_buf, 0, bytemuck::cast_slice(&mel_t));
        drop(mel_t);

        let mut plan = Plan::new(&self.device, &self.queue, &self.primed, uniforms);
        let mut cur_idx = 0usize;
        self.launch_conv(
            &mut plan,
            &self.weights.conv_pre,
            &mel_buf,
            &pool[cur_idx],
            frames,
        )?;
        self.trace_stage(
            &mut plan,
            &mut trace,
            "bg_conv_pre",
            &pool[cur_idx],
            self.weights.conv_pre.cout,
            frames,
        )?;

        let kernels = self.cfg.resblock_kernel_sizes.len();
        for i in 0..self.weights.ups.len() {
            let in_t = times[i];
            let out_t = times[i + 1];
            let out_c = self.weights.ups[i].cout;
            let next_idx = (cur_idx + 1) % pool.len();
            self.launch_transposed_conv(
                &mut plan,
                &self.weights.ups[i],
                &pool[cur_idx],
                &pool[next_idx],
                in_t,
                out_t,
            )?;
            self.trace_stage(
                &mut plan,
                &mut trace,
                &format!("bg_up{i}"),
                &pool[next_idx],
                out_c,
                out_t,
            )?;
            cur_idx = next_idx;

            let free: Vec<usize> = (0..pool.len()).filter(|j| *j != cur_idx).collect();
            if free.len() < 5 {
                bail!("bigvgan-gpu: scratch pool too small");
            }
            let mut acc_idx = free[0];
            let mut sc0 = free[1];
            let mut sc1 = free[2];
            let act_idx = free[3];
            let conv1_idx = free[4];
            let len = out_t
                .checked_mul(out_c)
                .context("bigvgan-gpu: stage element overflow")?;
            for j in 0..kernels {
                let index = i
                    .checked_mul(kernels)
                    .and_then(|v| v.checked_add(j))
                    .context("bigvgan-gpu: resblock index overflow")?;
                let block = self
                    .weights
                    .resblocks
                    .get(index)
                    .with_context(|| format!("bigvgan-gpu: missing resblock {index}"))?;
                let res_idx = self.run_amp_block(
                    &mut plan,
                    block,
                    pool.as_slice(),
                    cur_idx,
                    sc0,
                    sc1,
                    act_idx,
                    conv1_idx,
                    out_c,
                    out_t,
                    len,
                )?;
                if j == 0 {
                    let old_acc = acc_idx;
                    acc_idx = res_idx;
                    let other = if res_idx == sc0 { sc1 } else { sc0 };
                    sc0 = other;
                    sc1 = old_acc;
                } else {
                    self.launch_add(&mut plan, &pool[acc_idx], &pool[res_idx], len)?;
                }
            }
            if kernels == 0 {
                bail!("BigVGAN: no resblocks");
            }
            if kernels > 1 {
                self.launch_scale(&mut plan, &pool[acc_idx], len, 1.0 / kernels as f32)?;
            }
            self.trace_stage(
                &mut plan,
                &mut trace,
                &format!("bg_res{i}"),
                &pool[acc_idx],
                out_c,
                out_t,
            )?;
            cur_idx = acc_idx;
        }

        let post_in_idx = cur_idx;
        let post_out_idx = (cur_idx + 1) % pool.len();
        let trace_post_c = self
            .weights
            .ups
            .last()
            .map(|u| u.cout)
            .unwrap_or(self.weights.activation_post.channels);
        self.launch_activation(
            &mut plan,
            &self.weights.activation_post,
            &pool[post_in_idx],
            &pool[post_out_idx],
            post_t,
            post_c,
        )?;
        self.trace_stage(
            &mut plan,
            &mut trace,
            "bg_post_act",
            &pool[post_out_idx],
            trace_post_c,
            post_t,
        )?;

        let conv_post_out_idx = post_in_idx;
        self.launch_conv(
            &mut plan,
            &self.weights.conv_post,
            &pool[post_out_idx],
            &pool[conv_post_out_idx],
            post_t,
        )?;
        self.trace_stage(
            &mut plan,
            &mut trace,
            "bg_conv_post",
            &pool[conv_post_out_idx],
            self.weights.conv_post.cout,
            post_t,
        )?;
        let out_len = post_t
            .checked_mul(self.weights.conv_post.cout)
            .context("bigvgan-gpu: output element overflow")?;
        let mode = if self.cfg.use_tanh_at_final { 1 } else { 0 };
        self.launch_final(&mut plan, &pool[conv_post_out_idx], out_len, mode, -1.0, 1.0)?;
        self.trace_stage(
            &mut plan,
            &mut trace,
            "bg_wav",
            &pool[conv_post_out_idx],
            self.weights.conv_post.cout,
            post_t,
        )?;
        plan.batch.finish();
        let out = download_f32(
            &self.device,
            &self.queue,
            &pool[conv_post_out_idx],
            0,
            out_len,
            READBACK,
        )?;
        Ok(out)
    }

    /// `forward`: `(num_mels, frames)` mel -> waveform samples. The mel buffer
    /// is channel-major (`mel[c * frames + t]`), matching the CPU port.
    pub fn forward(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        self.forward_impl(mel, frames, None)
    }

    /// Same graph, calling `trace(name, data, channels, frames)` after each
    /// stage (channel-major `[channels, frames]` data) for parity bisection.
    pub fn forward_traced<F>(&self, mel: &[f32], frames: usize, trace: F) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], usize, usize),
    {
        let mut trace = trace;
        self.forward_impl(mel, frames, Some(&mut trace))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bigvgan_shaders_validate_with_naga() {
        for (name, source) in SHADERS {
            let bytes = validate_bigvgan_shader(name, source)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert!(bytes <= 16_384, "{name}: {bytes} workgroup bytes");
        }
    }
}
