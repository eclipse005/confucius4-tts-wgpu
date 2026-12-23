//! CAMPPlus speaker/style encoder: the reference's `_extract_style`.
//!
//! The input is the mean-centred Kaldi fbank `(frames, 80)` produced by
//! [`crate::audio::kaldi_fbank_16k`]; the output is the raw 192-dimensional
//! style vector (no L2 normalisation). The graph follows
//! `external/campplus/{DTDNN,layers}.py`:
//!
//! ```text
//! FCM: Conv2d(1,32,3)+BN+ReLU -> 2 BasicResBlock(stride 2) ->
//!      2 BasicResBlock(stride 2) -> Conv2d(32,32,3,stride=(2,1))+BN+ReLU
//!      reshape (32,10,T) -> (320,T)
//! TDNN(320->128,k5,s2,pad2)+BN+ReLU
//! 3 x CAMDenseTDNNBlock(12/24/16 layers, growth 32, kernel 3,
//!      dilation 1/2/2) + TransitLayer(1x1 to half channels)
//! BN+ReLU -> StatsPool(mean,std unbiased) -> Dense(1024->192)+BN(affine=False)
//! ```

mod reference;

use anyhow::{bail, Result};
use std::path::Path;

use crate::weights::{Handle, Weights};

pub const SPK_FEAT_DIM: usize = 80;
pub const SPK_EMBED_DIM: usize = 192;
const BN_EPS: f32 = 1e-5;
const GROWTH_RATE: usize = 32;
const BN_CHANNELS: usize = 4 * GROWTH_RATE; // bn_size=4, growth_rate=32 -> 128
const INIT_CHANNELS: usize = 128;

/// Eval-mode BatchNorm1d/2d stored as its per-channel affine transform.
struct Bn {
    mean: Vec<f32>,
    inv_std: Vec<f32>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl Bn {
    fn load(weights: &Weights, prefix: &str, channels: usize, affine: bool) -> Result<Self> {
        let read = |suffix: &str| -> Result<Vec<f32>> {
            let view = weights.require(&format!("{prefix}.{suffix}"))?;
            if view.shape != [channels] {
                bail!(
                    "{prefix}.{suffix} is {:?}, expected [{channels}]",
                    view.shape
                );
            }
            Ok(view.data.to_vec())
        };
        let mean = read("running_mean")?;
        let var = read("running_var")?;
        let inv_std = var
            .iter()
            .map(|v| 1.0 / (v + BN_EPS).sqrt())
            .collect();
        let gamma = if affine {
            read("weight")?
        } else {
            vec![1.0; channels]
        };
        let beta = if affine {
            read("bias")?
        } else {
            vec![0.0; channels]
        };
        Ok(Self {
            mean,
            inv_std,
            gamma,
            beta,
        })
    }
}

struct Conv1 {
    w: Handle,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
}

impl Conv1 {
    fn load(
        weights: &Weights,
        prefix: &str,
        cin: usize,
        cout: usize,
        ks: usize,
        stride: usize,
        dilation: usize,
        pad: usize,
        bias: bool,
    ) -> Result<Self> {
        let w = weights.handle(&format!("{prefix}.weight"))?;
        if w.shape() != [cout, cin, ks] {
            bail!(
                "{prefix}.weight is {:?}, expected [{cout}, {cin}, {ks}]",
                w.shape()
            );
        }
        let b = if bias {
            let view = weights.require(&format!("{prefix}.bias"))?;
            if view.shape != [cout] {
                bail!("{prefix}.bias is {:?}, expected [{cout}]", view.shape);
            }
            view.data.to_vec()
        } else {
            vec![0.0; cout]
        };
        Ok(Self {
            w,
            b,
            cin,
            cout,
            ks,
            stride,
            dilation,
            pad,
        })
    }
}

struct Conv2 {
    w: Handle,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    pad: usize,
}

impl Conv2 {
    fn load(
        weights: &Weights,
        prefix: &str,
        cin: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        pad: usize,
        bias: bool,
    ) -> Result<Self> {
        let w = weights.handle(&format!("{prefix}.weight"))?;
        if w.shape() != [cout, cin, kh, kw] {
            bail!(
                "{prefix}.weight is {:?}, expected [{cout}, {cin}, {kh}, {kw}]",
                w.shape()
            );
        }
        let b = if bias {
            let view = weights.require(&format!("{prefix}.bias"))?;
            if view.shape != [cout] {
                bail!("{prefix}.bias is {:?}, expected [{cout}]", view.shape);
            }
            view.data.to_vec()
        } else {
            vec![0.0; cout]
        };
        Ok(Self {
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
}

struct BasicResBlock {
    conv1: Conv2,
    bn1: Bn,
    conv2: Conv2,
    bn2: Bn,
    shortcut: Option<(Conv2, Bn)>,
    planes: usize,
    stride: usize,
}

impl BasicResBlock {
    fn load(
        weights: &Weights,
        prefix: &str,
        in_planes: usize,
        planes: usize,
        stride: usize,
    ) -> Result<Self> {
        let conv1 = Conv2::load(
            weights,
            &format!("{prefix}.conv1"),
            in_planes,
            planes,
            3,
            3,
            stride,
            1,
            false,
        )?;
        let bn1 = Bn::load(weights, &format!("{prefix}.bn1"), planes, true)?;
        let conv2 = Conv2::load(
            weights,
            &format!("{prefix}.conv2"),
            planes,
            planes,
            3,
            3,
            1,
            1,
            false,
        )?;
        let bn2 = Bn::load(weights, &format!("{prefix}.bn2"), planes, true)?;
        let shortcut = if stride != 1 || in_planes != planes {
            let conv = Conv2::load(
                weights,
                &format!("{prefix}.shortcut.0"),
                in_planes,
                planes,
                1,
                1,
                stride,
                0,
                false,
            )?;
            let bn = Bn::load(weights, &format!("{prefix}.shortcut.1"), planes, true)?;
            Some((conv, bn))
        } else {
            None
        };
        Ok(Self {
            conv1,
            bn1,
            conv2,
            bn2,
            shortcut,
            planes,
            stride,
        })
    }
}

struct Fcm {
    conv1: Conv2,
    bn1: Bn,
    layer1: Vec<BasicResBlock>,
    layer2: Vec<BasicResBlock>,
    conv2: Conv2,
    bn2: Bn,
}

impl Fcm {
    fn load(weights: &Weights) -> Result<Self> {
        let conv1 = Conv2::load(weights, "head.conv1", 1, 32, 3, 3, 1, 1, false)?;
        let bn1 = Bn::load(weights, "head.bn1", 32, true)?;
        let make_layer = |prefix: &str, stride: usize| -> Result<Vec<BasicResBlock>> {
            Ok(vec![
                BasicResBlock::load(weights, &format!("{prefix}.0"), 32, 32, stride)?,
                BasicResBlock::load(weights, &format!("{prefix}.1"), 32, 32, 1)?,
            ])
        };
        let layer1 = make_layer("head.layer1", 2)?;
        let layer2 = make_layer("head.layer2", 2)?;
        let conv2 = Conv2::load(weights, "head.conv2", 32, 32, 3, 3, 2, 1, false)?;
        let bn2 = Bn::load(weights, "head.bn2", 32, true)?;
        Ok(Self {
            conv1,
            bn1,
            layer1,
            layer2,
            conv2,
            bn2,
        })
    }
}

struct CamDenseLayer {
    in_channels: usize,
    out_channels: usize,
    bn1: Bn,
    linear1: Conv1,
    bn2: Bn,
    linear_local: Conv1,
    cam1: Conv1,
    cam2: Conv1,
}

impl CamDenseLayer {
    fn load(
        weights: &Weights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        dilation: usize,
    ) -> Result<Self> {
        let bn1 = Bn::load(weights, &format!("{prefix}.nonlinear1.batchnorm"), in_channels, true)?;
        let linear1 = Conv1::load(
            weights,
            &format!("{prefix}.linear1"),
            in_channels,
            BN_CHANNELS,
            1,
            1,
            1,
            0,
            false,
        )?;
        let bn2 = Bn::load(
            weights,
            &format!("{prefix}.nonlinear2.batchnorm"),
            BN_CHANNELS,
            true,
        )?;
        let pad = dilation;
        let linear_local = Conv1::load(
            weights,
            &format!("{prefix}.cam_layer.linear_local"),
            BN_CHANNELS,
            out_channels,
            3,
            1,
            dilation,
            pad,
            false,
        )?;
        let cam1 = Conv1::load(
            weights,
            &format!("{prefix}.cam_layer.linear1"),
            BN_CHANNELS,
            BN_CHANNELS / 2,
            1,
            1,
            1,
            0,
            true,
        )?;
        let cam2 = Conv1::load(
            weights,
            &format!("{prefix}.cam_layer.linear2"),
            BN_CHANNELS / 2,
            out_channels,
            1,
            1,
            1,
            0,
            true,
        )?;
        Ok(Self {
            in_channels,
            out_channels,
            bn1,
            linear1,
            bn2,
            linear_local,
            cam1,
            cam2,
        })
    }
}

struct CamDenseBlock {
    layers: Vec<CamDenseLayer>,
}

impl CamDenseBlock {
    fn load(
        weights: &Weights,
        prefix: &str,
        in_channels: usize,
        num_layers: usize,
        dilation: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(CamDenseLayer::load(
                weights,
                &format!("{prefix}.tdnnd{}", i + 1),
                in_channels + i * GROWTH_RATE,
                GROWTH_RATE,
                dilation,
            )?);
        }
        Ok(Self { layers })
    }
}

struct TransitLayer {
    bn: Bn,
    linear: Conv1,
    in_channels: usize,
}

impl TransitLayer {
    fn load(weights: &Weights, prefix: &str, in_channels: usize, out_channels: usize) -> Result<Self> {
        let bn = Bn::load(weights, &format!("{prefix}.nonlinear.batchnorm"), in_channels, true)?;
        let linear = Conv1::load(
            weights,
            &format!("{prefix}.linear"),
            in_channels,
            out_channels,
            1,
            1,
            1,
            0,
            false,
        )?;
        Ok(Self {
            bn,
            linear,
            in_channels,
        })
    }
}

/// CAMPPlus style encoder (`embedding_size=192`, `feat_dim=80`).
pub struct CAMPPlus {
    weights: Weights,
    fcm: Fcm,
    tdnn: Conv1,
    tdnn_bn: Bn,
    blocks: Vec<CamDenseBlock>,
    transits: Vec<TransitLayer>,
    out_bn: Bn,
    dense: Conv1,
    dense_bn: Bn,
}

/// Rust-style alias for callers that avoid the all-caps acronym.
pub type CampPlus = CAMPPlus;

impl CAMPPlus {
    pub fn load(path: &Path) -> Result<Self> {
        let weights = Weights::open(path)?;
        let fcm = Fcm::load(&weights)?;
        let head_channels = 32 * 10; // FCM out_channels = m_channels * (feat_dim // 8)
        let tdnn = Conv1::load(
            &weights,
            "xvector.tdnn.linear",
            head_channels,
            INIT_CHANNELS,
            5,
            2,
            1,
            2,
            false,
        )?;
        let tdnn_bn = Bn::load(&weights, "xvector.tdnn.nonlinear.batchnorm", INIT_CHANNELS, true)?;

        let mut blocks = Vec::with_capacity(3);
        let mut transits = Vec::with_capacity(3);
        let mut channels = INIT_CHANNELS;
        let configs = [(12usize, 1usize), (24, 2), (16, 2)];
        for (idx, (num_layers, dilation)) in configs.into_iter().enumerate() {
            let block_idx = idx + 1;
            blocks.push(CamDenseBlock::load(
                &weights,
                &format!("xvector.block{block_idx}"),
                channels,
                num_layers,
                dilation,
            )?);
            channels += num_layers * GROWTH_RATE;
            transits.push(TransitLayer::load(
                &weights,
                &format!("xvector.transit{block_idx}"),
                channels,
                channels / 2,
            )?);
            channels /= 2;
        }
        let out_bn = Bn::load(&weights, "xvector.out_nonlinear.batchnorm", channels, true)?;
        let dense = Conv1::load(
            &weights,
            "xvector.dense.linear",
            channels * 2,
            SPK_EMBED_DIM,
            1,
            1,
            1,
            0,
            false,
        )?;
        let dense_bn = Bn::load(
            &weights,
            "xvector.dense.nonlinear.batchnorm",
            SPK_EMBED_DIM,
            false,
        )?;
        Ok(Self {
            weights,
            fcm,
            tdnn,
            tdnn_bn,
            blocks,
            transits,
            out_bn,
            dense,
            dense_bn,
        })
    }

    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }
}
