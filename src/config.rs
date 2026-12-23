//! Checkpoint discovery, model hyper-parameters and the audio configuration.
//!
//! The reference keeps its numbers in `config/inference_config.yaml`; this port
//! carries the same constants as typed defaults, and reads only the one file
//! whose values are genuinely per-checkpoint: BigVGAN's `config.json`.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------ audio

/// `audio:` of inference_config.yaml, for the 22 kHz vocoder.
#[derive(Debug, Clone)]
pub struct AudioCfg {
    pub sample_rate: u32,
    pub prompt_sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: Option<f32>,
}

impl Default for AudioCfg {
    fn default() -> Self {
        Self {
            sample_rate: 22050,
            prompt_sample_rate: 16000,
            n_fft: 1024,
            hop_length: 256,
            win_length: 1024,
            n_mels: 80,
            fmin: 0.0,
            fmax: None,
        }
    }
}

// ------------------------------------------------------------------- T2S

/// `t2s_model:` of inference_config.yaml.
pub const T2S_LAYERS: usize = 24;
pub const T2S_DIM: usize = 1280;
pub const T2S_HEADS: usize = 20;
pub const T2S_TEXT_VOCAB: usize = 32000;
pub const T2S_SEM_VOCAB: usize = 8194;
pub const T2S_TEXT_EMB: usize = 4096;
pub const T2S_SPK_EMB: usize = 1024;
pub const T2S_BOS: u32 = 8192;
pub const T2S_EOS: u32 = 8193;
pub const T2S_MAX_TEXT: usize = 520;
pub const T2S_MAX_SEM: usize = 1520;

// ------------------------------------------------------------------- S2A

/// `s2a_model:` of inference_config.yaml plus the defaults `MaskedDiffWithXvec`
/// fills in for the fields the YAML leaves out.
pub const S2A_SPK_DIM: usize = 192;
pub const S2A_SEM_EMBED: usize = 1024;
pub const S2A_LM_LATENT: usize = 1280;
pub const S2A_CODEBOOK: usize = 8192;
pub const S2A_CODEBOOK_DIM: usize = 8;
pub const S2A_SEM_OUT: usize = 1024;
pub const S2A_LR_CHANNELS: usize = 512;
pub const S2A_LR_OUT: usize = 512;
pub const S2A_LR_IN: usize = 1024;
pub const S2A_SIGMA_MIN: f32 = 1.0e-6;
pub const S2A_DIT_HIDDEN: usize = 512;
pub const S2A_DIT_HEADS: usize = 8;
pub const S2A_DIT_DEPTH: usize = 13;
pub const S2A_DIT_FF: usize = 1536; // hidden 512 x mlp_ratio 3.0
pub const S2A_WN_HIDDEN: usize = 512;
pub const S2A_WN_KERNEL: usize = 5;
pub const S2A_WN_LAYERS: usize = 8;
/// The reference's mel-length heuristic: `int(semantic_len * 1.72)`.
pub const S2A_MEL_RATIO: f32 = 1.72;

// --------------------------------------------------------------- BigVGAN

/// The subset of `nvidia/bigvgan_v2_22khz_80band_256x/config.json` the graph
/// reads. Unknown keys (training, discriminators) are ignored on purpose.
#[derive(Debug, Clone, Deserialize)]
pub struct BigVganCfg {
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub resblock: String,
    pub activation: String,
    #[serde(default)]
    pub snake_logscale: bool,
    #[serde(default = "default_true")]
    pub use_tanh_at_final: bool,
    #[serde(default = "default_true")]
    pub use_bias_at_final: bool,
    pub num_mels: usize,
    pub sampling_rate: u32,
}

fn default_true() -> bool {
    true
}

impl BigVganCfg {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read BigVGAN config {}", path.display()))?;
        let cfg: BigVganCfg = serde_json::from_str(&text)
            .with_context(|| format!("parse BigVGAN config {}", path.display()))?;
        if cfg.activation != "snake" && cfg.activation != "snakebeta" {
            bail!("BigVGAN activation {:?} is not supported", cfg.activation);
        }
        if cfg.resblock != "1" && cfg.resblock != "2" {
            bail!("BigVGAN resblock {:?} is not supported", cfg.resblock);
        }
        Ok(cfg)
    }
}

// ------------------------------------------------------------------ paths

/// Every checkpoint file the pipeline opens, resolved from one root.
#[derive(Debug, Clone)]
pub struct Paths {
    pub t2s: PathBuf,
    pub s2a: PathBuf,
    pub bigvgan_weights: PathBuf,
    pub bigvgan_config: PathBuf,
    pub w2v_weights: PathBuf,
    pub w2v_config: PathBuf,
    pub campplus: PathBuf,
    pub tokenizer: PathBuf,
    pub w2v_stats: PathBuf,
}

fn walk(root: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<()> {
    if depth == 0 {
        return Ok(());
    }
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return Ok(()),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, depth - 1, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// First file in `files` whose name equals `name`, preferring the shallowest
/// path so a flat model directory beats a nested cache copy.
fn pick(files: &[PathBuf], name: &str, what: &str) -> Result<PathBuf> {
    let mut hits: Vec<&PathBuf> = files
        .iter()
        .filter(|p| p.file_name().map(|f| f == name).unwrap_or(false))
        .collect();
    hits.sort_by_key(|p| p.components().count());
    hits.first()
        .map(|p| (*p).clone())
        .with_context(|| format!("no {name} under the model root ({what}); pass --model_dir"))
}

/// BigVGAN and Wav2Vec2-BERT both ship a `config.json`, so a flat bundle uses
/// `bigvgan_config.json` / `w2v_config.json`. Nested official layouts keep the
/// two sibling `config.json` files as before.
fn pick_config(files: &[PathBuf], weights: &Path, named: &str, what: &str) -> Result<PathBuf> {
    let sibling = weights.with_file_name(named);
    if sibling.is_file() {
        return Ok(sibling);
    }
    let mut hits: Vec<&PathBuf> = files
        .iter()
        .filter(|p| p.file_name().map(|f| f == named).unwrap_or(false))
        .collect();
    hits.sort_by_key(|p| p.components().count());
    if let Some(p) = hits.first() {
        return Ok((*p).clone());
    }
    let legacy = weights.with_file_name("config.json");
    if legacy.is_file() {
        return Ok(legacy);
    }
    bail!(
        "no {named} or config.json next to {} ({what})",
        weights.display()
    )
}

impl Paths {
    /// Resolve the five checkpoints. `root` may be a flat bundle (all weights,
    /// configs, tokenizer and stats together under one directory) or an
    /// `HF_HOME`-style cache tree (`hub/models--repo/snapshots/<hash>/...`).
    pub fn discover(root: Option<&Path>) -> Result<Self> {
        match root {
            Some(p) => Self::discover_all(&[p.to_path_buf()]),
            None => Self::discover_all(&default_roots()),
        }
    }

    /// Search one or several roots; the first hit for each file wins. Nested
    /// `models--*/snapshots/*` cache trees and flat bundles are both accepted.
    pub fn discover_all(roots: &[PathBuf]) -> Result<Self> {
        if roots.is_empty() {
            bail!("no model root given (pass --model_dir or set C4_MODEL_DIR)");
        }
        for root in roots {
            if !root.is_dir() {
                bail!("model root {} is not a directory", root.display());
            }
        }
        let mut files = Vec::new();
        for root in roots {
            walk(root, 6, &mut files)?;
        }
        let bigvgan_weights = pick(&files, "bigvgan_generator.pt", "BigVGAN")?;
        let w2v_weights = pick(&files, "model.safetensors", "Wav2Vec2-BERT")?;
        let bigvgan_config =
            pick_config(&files, &bigvgan_weights, "bigvgan_config.json", "BigVGAN")?;
        let w2v_config =
            pick_config(&files, &w2v_weights, "w2v_config.json", "Wav2Vec2-BERT")?;
        let t2s = pick(&files, "t2s_model.safetensors", "T2S")?;
        // A packed W8 bundle ships `s2a_model.safetensors`; the FP32 bundle
        // keeps the torch `s2a_model.pt`. Whichever file is present selects the
        // FP32 or W8 execution path. Prefer the sibling of the chosen T2S
        // checkpoint so mixed directories or multiple roots cannot pair a W8
        // S2A model with an FP32 T2S model.
        let s2a = if let Some(dir) = t2s.parent() {
            ["s2a_model.safetensors", "s2a_model.pt"]
                .iter()
                .map(|name| dir.join(name))
                .find(|path| path.is_file())
                .map_or_else(
                    || {
                        pick(&files, "s2a_model.safetensors", "S2A")
                            .or_else(|_| pick(&files, "s2a_model.pt", "S2A"))
                    },
                    Ok,
                )?
        } else {
            pick(&files, "s2a_model.safetensors", "S2A")
                .or_else(|_| pick(&files, "s2a_model.pt", "S2A"))?
        };
        Ok(Self {
            t2s,
            s2a,
            bigvgan_weights,
            bigvgan_config,
            w2v_weights,
            w2v_config,
            campplus: pick(&files, "campplus_cn_common.bin", "CAMPPlus")?,
            tokenizer: pick(&files, "tokenizer.json", "tokenizer")?,
            w2v_stats: pick(&files, "wav2vec2bert_stats.pt", "Wav2Vec2-BERT stats")?,
        })
    }

    /// The BigVGAN hyper-parameters, next to its weights.
    pub fn bigvgan_cfg(&self) -> Result<BigVganCfg> {
        BigVganCfg::load(&self.bigvgan_config)
    }
}

/// The roots `--model_dir` defaults to (public so the CLI can resolve them).
pub fn roots_from_env() -> Vec<PathBuf> {
    default_roots()
}

/// `C4_MODEL_DIR` (one or more roots separated by `;`), else `HF_HOME`, else
/// `./models` (the repository's flat model + `tn/` directory).
fn default_roots() -> Vec<PathBuf> {
    if let Ok(value) = std::env::var("C4_MODEL_DIR") {
        let roots: Vec<PathBuf> = value
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        if !roots.is_empty() {
            return roots;
        }
    }
    if let Ok(home) = std::env::var("HF_HOME") {
        return vec![PathBuf::from(home)];
    }
    vec![PathBuf::from("models")]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_flat_bundle_with_named_configs() {
        let root = std::env::temp_dir().join(format!("c4-flat-bundle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for name in [
            "bigvgan_generator.pt",
            "bigvgan_config.json",
            "model.safetensors",
            "w2v_config.json",
            "t2s_model.safetensors",
            "s2a_model.pt",
            "campplus_cn_common.bin",
            "tokenizer.json",
            "wav2vec2bert_stats.pt",
        ] {
            std::fs::write(root.join(name), []).unwrap();
        }
        let paths = Paths::discover_all(&[root.clone()]).unwrap();
        assert_eq!(paths.bigvgan_config, root.join("bigvgan_config.json"));
        assert_eq!(paths.w2v_config, root.join("w2v_config.json"));
        assert_eq!(paths.t2s, root.join("t2s_model.safetensors"));
        assert_eq!(paths.s2a, root.join("s2a_model.pt"));
        assert_eq!(paths.w2v_stats, root.join("wav2vec2bert_stats.pt"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn selects_s2a_from_the_t2s_bundle_directory() {
        let base = std::env::temp_dir().join(format!("c4-bundle-pick-{}", std::process::id()));
        let fp32 = base.join("fp32");
        let w8 = base.join("w8a8");
        let _ = std::fs::remove_dir_all(&base);
        for (dir, s2a) in [(&fp32, "s2a_model.pt"), (&w8, "s2a_model.safetensors")] {
            std::fs::create_dir_all(dir).unwrap();
            for name in [
                "bigvgan_generator.pt",
                "bigvgan_config.json",
                "model.safetensors",
                "w2v_config.json",
                "t2s_model.safetensors",
                "campplus_cn_common.bin",
                "tokenizer.json",
                "wav2vec2bert_stats.pt",
            ] {
                std::fs::write(dir.join(name), []).unwrap();
            }
            std::fs::write(dir.join(s2a), []).unwrap();
        }
        // Each root resolves to its own S2A checkpoint.
        let fp32_paths = Paths::discover_all(&[fp32.clone()]).unwrap();
        assert_eq!(fp32_paths.s2a, fp32.join("s2a_model.pt"));
        let w8_paths = Paths::discover_all(&[w8.clone()]).unwrap();
        assert_eq!(w8_paths.s2a, w8.join("s2a_model.safetensors"));
        // A directory holding both formats prefers the packed safetensors.
        std::fs::write(fp32.join("s2a_model.safetensors"), []).unwrap();
        let both = Paths::discover_all(&[fp32.clone()]).unwrap();
        assert_eq!(both.s2a, fp32.join("s2a_model.safetensors"));
        // Multiple roots: the first root's T2S checkpoint wins, and S2A comes
        // from the same directory rather than a W8 sibling root.
        let _ = std::fs::remove_file(fp32.join("s2a_model.safetensors")).unwrap();
        let multi = Paths::discover_all(&[fp32.clone(), w8.clone()]).unwrap();
        assert_eq!(multi.t2s, fp32.join("t2s_model.safetensors"));
        assert_eq!(multi.s2a, fp32.join("s2a_model.pt"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
