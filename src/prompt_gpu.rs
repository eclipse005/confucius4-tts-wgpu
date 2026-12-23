//! The combined GPU prompt encoder.
//!
//! [`PromptGpu`] owns both GPU-resident prompt encoders — Wav2Vec2-BERT
//! semantic features ([`crate::w2v_gpu::W2vGpu`]) and CAMPPlus style features
//! ([`crate::spk_gpu::SpkGpu`]) — and performs the reference audio front end
//! from `src/audio.rs` on the host CPU. The audio resampling/mel/fbank code is
//! preprocessing only; both neural networks run entirely on the Vulkan GPU and
//! only their final feature tensors are read back.

use anyhow::{bail, Result};

use crate::audio;
use crate::config::{AudioCfg, Paths};
use crate::gpu::device::AdapterReport;
use crate::gpu::readback::ensure_finite;
use crate::prompt::OwnedPromptFeatures;
use crate::spk_gpu::{SpkGpu, CAMP_MAX_FRAMES};
use crate::w2v_gpu::{W2vGpu, W2V_MAX_PAIRS};

/// Maximum prompt WAV samples after 16 kHz resampling.
pub(crate) const MAX_WAV16K_SAMPLES: usize = 655_360;

/// Combined GPU prompt encoder: Wav2Vec2-BERT semantic + CAMPPlus style.
pub struct PromptGpu {
    w2v: W2vGpu,
    spk: SpkGpu,
}

impl PromptGpu {
    /// Load both prompt encoders from the resolved checkpoint paths.
    pub fn load(paths: &Paths, device: Option<&str>) -> Result<Self> {
        let w2v = W2vGpu::load(&paths.w2v_weights, &paths.w2v_stats, device)?;
        let spk = SpkGpu::load(&paths.campplus, device)?;
        Ok(Self { w2v, spk })
    }

    pub fn w2v(&self) -> &W2vGpu {
        &self.w2v
    }

    pub fn spk(&self) -> &SpkGpu {
        &self.spk
    }

    pub fn adapter(&self) -> &AdapterReport {
        self.w2v.adapter()
    }

    /// Encode a real reference WAV into owned prompt features using the
    /// default reference audio configuration (22.05 kHz / 16 kHz prompt).
    pub fn encode_wav(&self, wav_path: &str) -> Result<OwnedPromptFeatures> {
        self.encode_wav_with_cfg(wav_path, &AudioCfg::default())
    }

    /// Encode a WAV using an explicit [`AudioCfg`]. The original mono signal is
    /// resampled independently to `prompt_sample_rate` (for Wav2Vec2-BERT and
    /// CAMPPlus) and to `sample_rate` (for the reference mel).
    pub fn encode_wav_with_cfg(
        &self,
        wav_path: &str,
        cfg: &AudioCfg,
    ) -> Result<OwnedPromptFeatures> {
        if cfg.prompt_sample_rate != 16_000 {
            bail!(
                "prompt: Wav2Vec2-BERT/CAMPPlus require 16000 Hz prompt audio, got {}",
                cfg.prompt_sample_rate
            );
        }
        if cfg.n_mels != 80 {
            bail!("prompt: reference mel requires 80 bands, got {}", cfg.n_mels);
        }
        if cfg.sample_rate == 0 || cfg.n_fft == 0 || cfg.hop_length == 0 || cfg.win_length == 0 {
            bail!("prompt: invalid audio configuration");
        }

        let (mono, orig_rate) = audio::read_wav(wav_path)?;
        if mono.is_empty() {
            bail!("prompt: {wav_path} contains no audio samples");
        }
        if orig_rate == 0 {
            bail!("prompt: {wav_path} has zero sample rate");
        }
        ensure_finite("prompt wav", &mono)?;

        // Both rates use the shared f32 sinc kernel: `torchaudio.functional.resample`
        // builds its kernel in the waveform dtype (f32), unlike a default
        // `transforms.Resample` whose f64 kernel is cast once at the end.
        let wav16 = audio::resample(&mono, orig_rate, cfg.prompt_sample_rate);
        let wav_ref = audio::resample(&mono, orig_rate, cfg.sample_rate);
        if wav16.is_empty() {
            bail!("prompt: {wav_path} resampled to 16 kHz is empty");
        }
        if wav16.len() > MAX_WAV16K_SAMPLES {
            bail!(
                "prompt: {} 16 kHz samples exceed prompt capacity {MAX_WAV16K_SAMPLES}",
                wav16.len()
            );
        }
        if wav_ref.is_empty() {
            bail!("prompt: {wav_path} resampled to {} Hz is empty", cfg.sample_rate);
        }

        let (features, mask, pairs) = audio::w2v_bert_features_with_mask(&wav16);
        if pairs == 0 {
            bail!("prompt: {wav_path} is too short for Wav2Vec2-BERT feature pairs");
        }
        if pairs > W2V_MAX_PAIRS {
            bail!("prompt: {pairs} Wav2Vec2-BERT frames exceed capacity {W2V_MAX_PAIRS}");
        }
        let fbank = audio::kaldi_fbank_16k(&wav16);
        let frames = audio::num_frames(wav16.len());
        if frames == 0 {
            bail!("prompt: {wav_path} is too short for CAMPPlus fbank frames");
        }
        if frames > CAMP_MAX_FRAMES {
            bail!("prompt: {frames} CAMPPlus frames exceed capacity {CAMP_MAX_FRAMES}");
        }
        if fbank.len() != frames * crate::spk::SPK_FEAT_DIM {
            bail!(
                "prompt: kaldi fbank has {} values, expected {frames}x{}",
                fbank.len(),
                crate::spk::SPK_FEAT_DIM
            );
        }

        let (reference_mel, reference_frames) = audio::mel_spectrogram(
            &wav_ref,
            cfg.sample_rate,
            cfg.n_fft,
            cfg.hop_length,
            cfg.win_length,
            cfg.n_mels,
            cfg.fmin,
            cfg.fmax,
        )?;
        if reference_frames == 0 {
            bail!("prompt: reference mel has zero frames");
        }

        let semantic = self.w2v.forward_with_mask(&features, pairs, &mask)?;
        let style = self.spk.forward(&fbank, frames)?;

        let owned = OwnedPromptFeatures {
            semantic,
            semantic_frames: pairs,
            style,
            reference_mel,
            reference_frames,
        };
        owned.validate()?;
        Ok(owned)
    }
}
