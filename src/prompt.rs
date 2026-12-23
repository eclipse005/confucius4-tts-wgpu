//! Reference features shared by the prompt encoder and synthesis pipeline.
use crate::config::S2A_SPK_DIM;
use crate::s2a_gpu::MAX_ROWS;
use anyhow::{bail, Context, Result};

pub(crate) const MEL_BANDS: usize = 80;
const PROMPT_SEMANTIC_DIM: usize = 1024;

/// Precomputed conditioning from the reference audio.
///
/// `semantic` is row-major `[semantic_frames, 1024]`; `style` is `[192]`;
/// `reference_mel` is channel-major `[80, reference_frames]`, matching
/// `audio::mel_spectrogram` and `S2aGpu::inference`.
#[derive(Clone, Copy)]
pub struct PromptFeatures<'a> {
    pub semantic: &'a [f32],
    pub semantic_frames: usize,
    pub style: &'a [f32],
    pub reference_mel: &'a [f32],
    pub reference_frames: usize,
}

/// Owned mirror of [`PromptFeatures`] for features produced by the GPU prompt
/// encoders. Borrow it with [`OwnedPromptFeatures::as_features`] or `into` to
/// drive [`crate::pipeline::Pipeline::synthesize`] without changing its existing signature.
#[derive(Clone, Debug)]
pub struct OwnedPromptFeatures {
    pub semantic: Vec<f32>,
    pub semantic_frames: usize,
    pub style: Vec<f32>,
    pub reference_mel: Vec<f32>,
    pub reference_frames: usize,
}

impl OwnedPromptFeatures {
    pub fn as_features(&self) -> PromptFeatures<'_> {
        PromptFeatures {
            semantic: &self.semantic,
            semantic_frames: self.semantic_frames,
            style: &self.style,
            reference_mel: &self.reference_mel,
            reference_frames: self.reference_frames,
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_prompt(&self.as_features())
    }
}

impl<'a> From<&'a OwnedPromptFeatures> for PromptFeatures<'a> {
    fn from(owned: &'a OwnedPromptFeatures) -> Self {
        owned.as_features()
    }
}

pub(crate) fn validate_prompt(prompt: &PromptFeatures<'_>) -> Result<()> {
    if prompt.semantic_frames == 0 {
        bail!("pipeline: semantic_frames must be positive");
    }
    let expected_semantic = prompt
        .semantic_frames
        .checked_mul(PROMPT_SEMANTIC_DIM)
        .context("pipeline: semantic feature size overflow")?;
    if prompt.semantic.len() != expected_semantic {
        bail!(
            "pipeline: semantic has {} values, expected {expected_semantic} for {} frames",
            prompt.semantic.len(),
            prompt.semantic_frames
        );
    }
    ensure_finite("semantic", prompt.semantic)?;

    if prompt.style.len() != S2A_SPK_DIM {
        bail!(
            "pipeline: style has {} values, expected {S2A_SPK_DIM}",
            prompt.style.len()
        );
    }
    ensure_finite("style", prompt.style)?;

    if prompt.reference_frames == 0 {
        bail!("pipeline: reference_frames must be positive");
    }
    if prompt.reference_frames > MAX_ROWS {
        bail!(
            "pipeline: reference_frames {} exceeds S2A capacity {MAX_ROWS}",
            prompt.reference_frames
        );
    }
    let expected_mel = prompt
        .reference_frames
        .checked_mul(MEL_BANDS)
        .context("pipeline: reference mel size overflow")?;
    if prompt.reference_mel.len() != expected_mel {
        bail!(
            "pipeline: reference_mel has {} values, expected {expected_mel} for {} frames",
            prompt.reference_mel.len(),
            prompt.reference_frames
        );
    }
    ensure_finite("reference_mel", prompt.reference_mel)?;
    Ok(())
}

pub(crate) fn ensure_finite(name: &str, data: &[f32]) -> Result<()> {
    if let Some((index, value)) = data
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        bail!("pipeline: {name} contains non-finite value {value} at index {index}");
    }
    Ok(())
}
