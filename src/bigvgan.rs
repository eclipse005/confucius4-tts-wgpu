//! BigVGAN v2 22 kHz 80-band 256x, the vocoder stage.
//!
//! The graph is the reference's `BigVGAN` with `use_cuda_kernel=False`, i.e.
//! the torch alias-free path:
//!
//! ```text
//! conv_pre -> 6 x (ConvTranspose1d -> mean of 3 AMPBlock1) -> SnakeBeta -> conv_post
//! ```
//!
//! and every AMP block is `x -> act -> conv1(dil) -> act -> conv2(1) -> +x`,
//! where `act` is upsample2 -> SnakeBeta -> downsample2.
//!
//! Two load-time transformations are exact, not approximations:
//! * `weight_norm` is folded to a plain weight (`remove_weight_norm`, which the
//!   reference calls before inference);
//! * the `(1, 1, 12)` alias-free kernels are shared across channels, exactly as
//!   the reference's `filter.expand(C, -1, -1)` does.

mod reference;

use anyhow::{bail, Context, Result};

use crate::config::BigVganCfg;
use crate::weights::{self, View, Weights};

/// A plain `nn.Conv1d` with the weight-norm already folded.
pub struct Conv {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub cin: usize,
    pub cout: usize,
    pub ks: usize,
    pub dilation: usize,
}

/// `nn.ConvTranspose1d` with `padding = (k - stride) / 2`, weight-norm folded.
pub struct TransposedConv {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub cin: usize,
    pub cout: usize,
    pub ks: usize,
    pub stride: usize,
}

/// `alias_free_activation.torch.Activation1d` around a Snake/SnakeBeta.
pub struct Activation1d {
    pub alpha: Vec<f32>,
    pub beta: Option<Vec<f32>>,
    pub up_filter: Vec<f32>,
    pub down_filter: Vec<f32>,
}

/// `AMPBlock1`: three dilated conv pairs, each wrapped in two activations.
pub struct AmpBlock {
    pub convs1: Vec<Conv>,
    pub convs2: Vec<Conv>,
    pub acts: Vec<Activation1d>,
}

pub struct BigVgan {
    pub cfg: BigVganCfg,
    pub(crate) conv_pre: Conv,
    pub(crate) ups: Vec<TransposedConv>,
    pub(crate) resblocks: Vec<AmpBlock>,
    pub(crate) activation_post: Activation1d,
    pub(crate) conv_post: Conv,
}

fn fold_conv(w: &Weights, prefix: &str, bias: bool) -> Result<(Vec<f32>, Vec<f32>, usize, usize, usize)> {
    let v = w.require(&format!("{prefix}.weight_v"))?;
    let g = w.require(&format!("{prefix}.weight_g"))?;
    if v.shape.len() != 3 {
        bail!("{prefix}.weight_v has shape {:?}, expected 3-D", v.shape);
    }
    let (cout, cin, ks) = (v.shape[0], v.shape[1], v.shape[2]);
    let folded = weights::fold_weight_norm(g.data, v, prefix)?;
    let b = if bias {
        w.require(&format!("{prefix}.bias"))?.data.to_vec()
    } else {
        vec![0.0f32; cout]
    };
    Ok((folded, b, cin, cout, ks))
}

fn load_activation(w: &Weights, prefix: &str, channels: usize, beta: bool) -> Result<Activation1d> {
    let alpha = w.require(&format!("{prefix}.act.alpha"))?.data.to_vec();
    if alpha.len() != channels {
        bail!("{prefix}.act.alpha has {} values, expected {channels}", alpha.len());
    }
    let beta = if beta {
        let b = w.require(&format!("{prefix}.act.beta"))?.data.to_vec();
        if b.len() != channels {
            bail!("{prefix}.act.beta has {} values, expected {channels}", b.len());
        }
        Some(b)
    } else {
        None
    };
    let up = w.require(&format!("{prefix}.upsample.filter"))?.data.to_vec();
    let down = w
        .require(&format!("{prefix}.downsample.lowpass.filter"))?
        .data
        .to_vec();
    if up.len() != 12 || down.len() != 12 {
        bail!("{prefix}: alias-free filters are not 12 taps");
    }
    Ok(Activation1d {
        alpha,
        beta,
        up_filter: up,
        down_filter: down,
    })
}

impl BigVgan {
    /// Build the vocoder from its checkpoint, folding weight norm on the way.
    pub fn load(weights_path: &std::path::Path, cfg: BigVganCfg) -> Result<Self> {
        let w = Weights::open(weights_path)?;
        let snakebeta = cfg.activation == "snakebeta";

        let (pw, pb, pcin, pcout, pks) = fold_conv(&w, "conv_pre", true)?;
        let conv_pre = Conv {
            w: pw,
            b: pb,
            cin: pcin,
            cout: pcout,
            ks: pks,
            dilation: 1,
        };
        if conv_pre.cin != cfg.num_mels {
            bail!("conv_pre takes {} bands, config says {}", conv_pre.cin, cfg.num_mels);
        }

        let mut ups = Vec::with_capacity(cfg.upsample_rates.len());
        for (i, (&rate, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(&cfg.upsample_kernel_sizes)
            .enumerate()
        {
            let prefix = format!("ups.{i}.0");
            let v = w.require(&format!("{prefix}.weight_v"))?;
            let g = w.require(&format!("{prefix}.weight_g"))?;
            let (cin, cout) = (v.shape[0], v.shape[1]);
            let folded = weights::fold_weight_norm(g.data, v, &prefix)?;
            let b = w.require(&format!("{prefix}.bias"))?.data.to_vec();
            ups.push(TransposedConv {
                w: folded,
                b,
                cin,
                cout,
                ks: k,
                stride: rate,
            });
        }

        let mut resblocks = Vec::with_capacity(cfg.upsample_rates.len() * cfg.resblock_kernel_sizes.len());
        for i in 0..cfg.upsample_rates.len() {
            let channels = cfg.upsample_initial_channel >> (i + 1);
            for (j, (&k, dils)) in cfg
                .resblock_kernel_sizes
                .iter()
                .zip(&cfg.resblock_dilation_sizes)
                .enumerate()
            {
                let index = i * cfg.resblock_kernel_sizes.len() + j;
                let prefix = format!("resblocks.{index}");
                let mut convs1 = Vec::with_capacity(dils.len());
                let mut convs2 = Vec::with_capacity(dils.len());
                for (d, &dilation) in dils.iter().enumerate() {
                    let p1 = format!("{prefix}.convs1.{d}");
                    let (cw, cb, cin, cout, cks) = fold_conv(&w, &p1, true)?;
                    if cin != channels || cout != channels || cks != k {
                        bail!("{p1}: folded shape {cout}x{cin}x{cks}, expected {channels}x{channels}x{k}");
                    }
                    convs1.push(Conv {
                        w: cw,
                        b: cb,
                        cin,
                        cout,
                        ks: cks,
                        dilation,
                    });
                    let p2 = format!("{prefix}.convs2.{d}");
                    let (cw, cb, cin, cout, cks) = fold_conv(&w, &p2, true)?;
                    convs2.push(Conv {
                        w: cw,
                        b: cb,
                        cin,
                        cout,
                        ks: cks,
                        dilation: 1,
                    });
                }
                let n_acts = convs1.len() + convs2.len();
                let mut acts = Vec::with_capacity(n_acts);
                for a in 0..n_acts {
                    acts.push(load_activation(
                        &w,
                        &format!("{prefix}.activations.{a}"),
                        channels,
                        snakebeta,
                    )?);
                }
                resblocks.push(AmpBlock {
                    convs1,
                    convs2,
                    acts,
                });
            }
        }

        let last_channels = cfg.upsample_initial_channel >> cfg.upsample_rates.len();
        let activation_post = load_activation(&w, "activation_post", last_channels, snakebeta)?;

        // conv_post is Conv1d(last_channels, 1, 7, padding=3), optionally biased.
        let (cw, cb, cin, cout, cks) = fold_conv(&w, "conv_post", cfg.use_bias_at_final)?;
        let conv_post = Conv {
            w: cw,
            b: cb,
            cin,
            cout,
            ks: cks,
            dilation: 1,
        };

        Ok(Self {
            cfg,
            conv_pre,
            ups,
            resblocks,
            activation_post,
            conv_post,
        })
    }

    pub fn logscale(&self) -> bool {
        self.cfg.snake_logscale
    }

    fn snakebeta(&self) -> bool {
        self.cfg.activation == "snakebeta"
    }
}

/// The `(channels, time)` pair a traced stage reports.
pub type Stage = (usize, usize);

/// Compare one traced stage against an oracle dump, when both exist.
pub fn check_stage(name: &str, got: &[f32], shape: Stage, oracle: &[f32], tolerance: (f32, f32)) -> Result<()> {
    let (channels, frames) = shape;
    if got.len() != oracle.len() {
        bail!(
            "{name}: port has {} values, oracle {} ({channels} x {frames})",
            got.len(),
            oracle.len()
        );
    }
    let (max_abs, max_rel) = crate::golden::diff(got, oracle);
    if max_abs > tolerance.0 && max_rel > tolerance.1 {
        bail!("{name}: max abs {max_abs:e}, max rel {max_rel:e} exceed {tolerance:?}");
    }
    Ok(())
}

/// Unused-import guard: `View` is part of the loader surface this module names.
#[allow(dead_code)]
fn _view_marker(_v: View<'_>) {}
