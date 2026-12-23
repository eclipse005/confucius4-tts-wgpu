//! Load [`ConfuciusTts`] once for repeated synthesis from text and prompt audio.
//! The free `generate*` functions are one-shot compatibility entry points.
//! `generate_raw` stages models across all segments. `Pipeline` keeps them
//! resident for callers providing their own prompt features and noise.

use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::bigvgan_gpu::BigVganGpu;
use crate::config::{BigVganCfg, Paths, S2A_LM_LATENT, T2S_MAX_TEXT, T2S_TEXT_VOCAB};
use crate::decoding::{DecodeOptions, DecodeRng};
use crate::prompt::{ensure_finite, validate_prompt, MEL_BANDS};
pub use crate::prompt::{OwnedPromptFeatures, PromptFeatures};
use crate::prompt_gpu::PromptGpu;
use crate::s2a_gpu::{S2aGpu, MAX_ROWS};
use crate::t2s_gpu::T2sGpu;
use crate::tn::TextNormalizer;
use crate::tok::{self, TextTokenizer};

const MEL_RATIO: f64 = 1.72;
const MAX_LENGTH: usize = 1520;
const N_TIMESTEPS: usize = 25;
const CFG_RATE: f32 = 0.7;

/// Target mel length: `int(semantic_len * 1.72)` evaluated in f64.
pub fn target_mel_frames(semantic_len: usize) -> usize {
    ((semantic_len as f64) * MEL_RATIO).trunc() as usize
}

/// Full deterministic synthesis result. `latent` is `[codes.len(), 1280]`;
/// `mel` is channel-major `[80, target_frames]`; `wav` is mono samples.
pub struct SynthOutput {
    pub ids: Vec<u32>,
    pub codes: Vec<u32>,
    pub latent: Vec<f32>,
    pub mel: Vec<f32>,
    pub wav: Vec<f32>,
    pub target_frames: usize,
    pub sample_rate: u32,
}

/// The three GPU stages + tokenizer, loaded once from [`Paths`].
pub struct Pipeline {
    tokenizer: TextTokenizer,
    t2s: T2sGpu,
    s2a: S2aGpu,
    bigvgan: BigVganGpu,
    sample_rate: u32,
}

enum DecodeMode<'a> {
    Greedy { max_length: usize },
    Sampled(&'a DecodeOptions),
}

impl Pipeline {
    /// Load `Paths.tokenizer`, BigVGAN config, T2S, S2A and BigVGAN once.
    /// `device` follows the stage loaders (`None` = first discrete Vulkan GPU).
    pub fn load(paths: &Paths, device: Option<&str>) -> Result<Self> {
        let (tokenizer, cfg, sample_rate) = load_metadata(paths)?;
        let t2s = T2sGpu::load(&paths.t2s, device).context("load T2S GPU")?;
        let s2a = S2aGpu::load(&paths.s2a, device).context("load S2A GPU")?;
        let bigvgan =
            BigVganGpu::load(&paths.bigvgan_weights, cfg, device).context("load BigVGAN GPU")?;
        Ok(Self {
            tokenizer,
            t2s,
            s2a,
            bigvgan,
            sample_rate,
        })
    }

    pub fn t2s(&self) -> &T2sGpu {
        &self.t2s
    }

    pub fn s2a(&self) -> &S2aGpu {
        &self.s2a
    }

    pub fn bigvgan(&self) -> &BigVganGpu {
        &self.bigvgan
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Synthesize one already-normalized raw segment with deterministic greedy
    /// T2S decoding (the CUDA-oracle-compatible path).
    ///
    /// `noise(noise_samples)` is called after greedy decoding and target-length
    /// calculation; it must return exactly `80 * (reference_frames +
    /// target_frames)` f32 values in channel-major `[80, rows]` layout.
    pub fn synthesize<F>(
        &self,
        text: &str,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        noise: F,
    ) -> Result<SynthOutput>
    where
        F: FnOnce(usize) -> Result<Vec<f32>>,
    {
        self.synthesize_impl(
            text,
            lang,
            prompt,
            DecodeMode::Greedy {
                max_length: MAX_LENGTH,
            },
            noise,
        )
    }

    /// Synthesize one already-normalized raw segment with reference-compatible
    /// sampled T2S decoding. The defaults in [`DecodeOptions`] mirror the
    /// native inference call (`num_beams=3`, `temperature=0.8`, `top_k=30`,
    /// `top_p=0.8`, `repetition_penalty=10`, `early_stopping=true`,
    /// `max_length=1520`); `options.seed` makes this crate's RNG stream
    /// reproducible (not bit-identical to PyTorch). S2A noise is still supplied
    /// by `noise` with the same contract as [`Self::synthesize`].
    pub fn synthesize_sampled<F>(
        &self,
        text: &str,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        options: &DecodeOptions,
        noise: F,
    ) -> Result<SynthOutput>
    where
        F: FnOnce(usize) -> Result<Vec<f32>>,
    {
        options
            .validate()
            .context("pipeline: invalid decode options")?;
        self.synthesize_impl(text, lang, prompt, DecodeMode::Sampled(options), noise)
    }

    fn synthesize_impl<F>(
        &self,
        text: &str,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        mode: DecodeMode<'_>,
        noise: F,
    ) -> Result<SynthOutput>
    where
        F: FnOnce(usize) -> Result<Vec<f32>>,
    {
        let ids = prepare_ids(&self.tokenizer, text, lang, prompt)?;
        let (codes, latent) = decode_t2s(&self.t2s, &ids, prompt, mode)?;
        let target_frames = layout_target_frames(prompt, codes.len())?;
        let z = draw_noise(prompt.reference_frames, target_frames, noise)?;
        let mel = run_s2a(
            &self.s2a,
            &codes,
            &latent,
            prompt,
            target_frames,
            &z,
            N_TIMESTEPS,
            CFG_RATE,
        )?;
        let wav = run_bigvgan(&self.bigvgan, &mel, target_frames)?;
        Ok(SynthOutput {
            ids,
            codes,
            latent,
            mel,
            wav,
            target_frames,
            sample_rate: self.sample_rate,
        })
    }
}

/// Reusable full synthesis stack: the resident synthesis [`Pipeline`], the
/// prompt encoder and an optional text normalizer. Load all models once with
/// [`Self::load`]; generation performs no model loading.
pub struct ConfuciusTts<P = PromptGpu> {
    pipeline: Pipeline,
    prompt: P,
    normalizer: RefCell<Option<TextNormalizer>>,
}

impl ConfuciusTts {
    /// Load all five models. Language-specific normalization tables are cached
    /// on first use. `tn_dir = None` keeps input raw; `Some(dir)` loads
    /// the normalizer data from `dir`.
    pub fn load(paths: &Paths, device: Option<&str>, tn_dir: Option<&Path>) -> Result<Self> {
        let normalizer = RefCell::new(tn_dir.map(TextNormalizer::load).transpose()?);
        let pipeline = Pipeline::load(paths, device)?;
        let prompt = PromptGpu::load(paths, device)?;
        Ok(Self {
            pipeline,
            prompt,
            normalizer,
        })
    }

    /// Normalize when configured, encode `prompt_wav` and synthesize `text`.
    pub fn generate(
        &self,
        text: &str,
        lang: &str,
        prompt_wav: &str,
        options: &GenerateOptions,
    ) -> Result<GeneratedAudio> {
        Ok(self.generate_with_stats(text, lang, prompt_wav, options)?.0)
    }

    /// [`Self::generate`] with stage timings; resident model loading is zero.
    pub fn generate_with_stats(
        &self,
        text: &str,
        lang: &str,
        prompt_wav: &str,
        options: &GenerateOptions,
    ) -> Result<(GeneratedAudio, GenerationStats)> {
        let start = Instant::now();
        let mut stats = GenerationStats::default();
        options.validate()?;
        let normalized = self.normalize_input(text, lang)?;
        let segments = build_segments(&normalized, lang, &self.pipeline.tokenizer, options)?;
        let run = Instant::now();
        let owned = self.encode_prompt(prompt_wav)?;
        stats.prompt = run.elapsed();
        let prompt = owned.as_features();
        self.run_segments(segments, lang, &prompt, options, start, stats)
    }

    /// Encode a reference WAV once for multiple calls to generate_with_prompt.
    pub fn encode_prompt(&self, prompt_wav: &str) -> Result<OwnedPromptFeatures> {
        self.prompt.encode_wav(prompt_wav)
    }

    /// Encode the selected voice before allocating the synthesis pipeline.
    /// The prompt networks are dropped before the three synthesis models load.
    pub fn load_voice(
        paths: &Paths,
        device: Option<&str>,
        tn_dir: Option<&Path>,
        prompt_wav: &str,
    ) -> Result<FixedVoice> {
        let prompt = PromptGpu::load(paths, device)?.encode_wav(prompt_wav)?;
        FixedVoice::from_features(paths, device, tn_dir, prompt)
    }
}

/// Synthesis with a caller-selected voice and no GPU prompt encoder.
pub type FixedVoice = ConfuciusTts<OwnedPromptFeatures>;

impl FixedVoice {
    /// Use already encoded features without loading either prompt network.
    pub fn from_features(
        paths: &Paths,
        device: Option<&str>,
        tn_dir: Option<&Path>,
        prompt: OwnedPromptFeatures,
    ) -> Result<Self> {
        prompt.validate()?;
        let normalizer = RefCell::new(tn_dir.map(TextNormalizer::load).transpose()?);
        Ok(Self {
            pipeline: Pipeline::load(paths, device)?,
            prompt,
            normalizer,
        })
    }

    pub fn generate(
        &self,
        text: &str,
        lang: &str,
        options: &GenerateOptions,
    ) -> Result<GeneratedAudio> {
        Ok(self.generate_with_stats(text, lang, options)?.0)
    }

    pub fn generate_with_stats(
        &self,
        text: &str,
        lang: &str,
        options: &GenerateOptions,
    ) -> Result<(GeneratedAudio, GenerationStats)> {
        self.generate_with_prompt_and_stats(text, lang, &self.prompt.as_features(), options)
    }
}

impl<P> ConfuciusTts<P> {
    /// Synthesize using borrowed precomputed [`PromptFeatures`].
    pub fn generate_with_prompt(
        &self,
        text: &str,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        options: &GenerateOptions,
    ) -> Result<GeneratedAudio> {
        Ok(self
            .generate_with_prompt_and_stats(text, lang, prompt, options)?
            .0)
    }

    /// [`Self::generate_with_prompt`] with stage timings.
    pub fn generate_with_prompt_and_stats(
        &self,
        text: &str,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        options: &GenerateOptions,
    ) -> Result<(GeneratedAudio, GenerationStats)> {
        let start = Instant::now();
        let stats = GenerationStats::default();
        options.validate()?;
        let normalized = self.normalize_input(text, lang)?;
        let segments = build_segments(&normalized, lang, &self.pipeline.tokenizer, options)?;
        self.run_segments(segments, lang, prompt, options, start, stats)
    }

    fn normalize_input(&self, text: &str, lang: &str) -> Result<String> {
        normalize_and_check(self.normalizer.borrow_mut().as_mut(), text, lang)
    }

    fn run_segments(
        &self,
        segments: Vec<String>,
        lang: &str,
        prompt: &PromptFeatures<'_>,
        options: &GenerateOptions,
        start: Instant,
        mut stats: GenerationStats,
    ) -> Result<(GeneratedAudio, GenerationStats)> {
        let decoded = decode_stage(
            &self.pipeline.t2s,
            &self.pipeline.tokenizer,
            &segments,
            lang,
            prompt,
            options,
            &mut stats,
        )?;
        let mels = s2a_stage(&self.pipeline.s2a, decoded, prompt, options, &mut stats)?;
        let chunks = vocoder_stage(&self.pipeline.bigvgan, mels, &mut stats)?;
        let sample_rate = self.pipeline.sample_rate;
        let wav =
            crate::segments::cross_fade_concat(chunks, sample_rate, options.cross_fade_duration)?;
        stats.total = start.elapsed();
        Ok((
            GeneratedAudio {
                wav,
                sample_rate,
                segments,
            },
            stats,
        ))
    }
}

/// Synthesize one already-normalized raw segment with deterministic greedy T2S
/// decoding in a single shot, loading only one GPU stage at a time: T2S is
/// dropped before S2A loads, and S2A is dropped before BigVGAN loads.
pub fn synthesize_staged<F>(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt: &PromptFeatures<'_>,
    noise: F,
) -> Result<SynthOutput>
where
    F: FnOnce(usize) -> Result<Vec<f32>>,
{
    synthesize_staged_impl(
        paths,
        device,
        text,
        lang,
        prompt,
        DecodeMode::Greedy {
            max_length: MAX_LENGTH,
        },
        noise,
    )
}

/// Sample-decoding counterpart of [`synthesize_staged`]. `options` uses the
/// same [`DecodeOptions`] validation and RNG semantics as
/// [`Pipeline::synthesize_sampled`].
pub fn synthesize_staged_sampled<F>(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt: &PromptFeatures<'_>,
    options: &DecodeOptions,
    noise: F,
) -> Result<SynthOutput>
where
    F: FnOnce(usize) -> Result<Vec<f32>>,
{
    options
        .validate()
        .context("pipeline: invalid decode options")?;
    synthesize_staged_impl(
        paths,
        device,
        text,
        lang,
        prompt,
        DecodeMode::Sampled(options),
        noise,
    )
}

fn synthesize_staged_impl<F>(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt: &PromptFeatures<'_>,
    mode: DecodeMode<'_>,
    noise: F,
) -> Result<SynthOutput>
where
    F: FnOnce(usize) -> Result<Vec<f32>>,
{
    let (tokenizer, cfg, sample_rate) = load_metadata(paths)?;
    let ids = prepare_ids(&tokenizer, text, lang, prompt)?;
    let (codes, latent) = {
        let t2s = T2sGpu::load(&paths.t2s, device).context("load T2S GPU")?;
        let decoded = decode_t2s(&t2s, &ids, prompt, mode)?;
        drop(t2s);
        decoded
    };
    let target_frames = layout_target_frames(prompt, codes.len())?;
    let z = draw_noise(prompt.reference_frames, target_frames, noise)?;
    let mel = {
        let s2a = S2aGpu::load(&paths.s2a, device).context("load S2A GPU")?;
        let mel = run_s2a(
            &s2a,
            &codes,
            &latent,
            prompt,
            target_frames,
            &z,
            N_TIMESTEPS,
            CFG_RATE,
        )?;
        drop(s2a);
        mel
    };
    let wav = {
        let bigvgan =
            BigVganGpu::load(&paths.bigvgan_weights, cfg, device).context("load BigVGAN GPU")?;
        let wav = run_bigvgan(&bigvgan, &mel, target_frames)?;
        drop(bigvgan);
        wav
    };
    Ok(SynthOutput {
        ids,
        codes,
        latent,
        mel,
        wav,
        target_frames,
        sample_rate,
    })
}

/// Inference settings shared by raw and normalized generation.
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub decode: DecodeOptions,
    pub greedy: bool,
    pub single_segment: bool,
    pub max_text_tokens_per_segment: usize,
    pub cross_fade_duration: f64,
    pub n_timesteps: usize,
    pub inference_cfg_rate: f32,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            decode: DecodeOptions::default(),
            greedy: false,
            single_segment: false,
            max_text_tokens_per_segment: 80,
            cross_fade_duration: 0.3,
            n_timesteps: N_TIMESTEPS,
            inference_cfg_rate: CFG_RATE,
        }
    }
}

impl GenerateOptions {
    pub fn validate(&self) -> Result<()> {
        self.decode.validate()?;
        if self.max_text_tokens_per_segment == 0 {
            bail!("max_text_tokens_per_segment must be positive");
        }
        if !self.cross_fade_duration.is_finite() || self.cross_fade_duration < 0.0 {
            bail!("cross_fade_duration must be finite and nonnegative");
        }
        if self.n_timesteps == 0 || !self.inference_cfg_rate.is_finite() {
            bail!("diffusion steps must be positive and CFG strength must be finite");
        }
        Ok(())
    }
}

pub struct GeneratedAudio {
    pub wav: Vec<f32>,
    pub sample_rate: u32,
    pub segments: Vec<String>,
}

/// Wall-clock times at stage boundaries. GPU work is asynchronous, so an
/// outstanding weight upload can contribute to the first forward pass.
#[derive(Default, Debug)]
pub struct GenerationStats {
    pub load: Duration,
    pub prompt: Duration,
    pub t2s: Duration,
    pub s2a: Duration,
    pub vocoder: Duration,
    pub total: Duration,
    pub codes: usize,
}

impl GenerationStats {
    /// Model execution across all segments, excluding loading and text processing.
    pub fn inference(&self) -> Duration {
        self.prompt + self.t2s + self.s2a + self.vocoder
    }
}

/// Normalize the complete utterance before segmentation, matching generate(raw=False).
pub fn generate(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt_wav: &str,
    options: &GenerateOptions,
) -> Result<GeneratedAudio> {
    let tn_dir = crate::tn::default_dir();
    generate_with_tn_dir(paths, device, text, lang, prompt_wav, options, &tn_dir)
}

/// Like [`generate`], but resolves normalization data from `tn_dir` (the CLI
/// passes the `--model-dir` root's `tn` directory so deployment bundles do not
/// depend on the working directory or environment).
pub fn generate_with_tn_dir(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt_wav: &str,
    options: &GenerateOptions,
    tn_dir: &Path,
) -> Result<GeneratedAudio> {
    Ok(generate_with_stats(paths, device, text, lang, prompt_wav, options, Some(tn_dir))?.0)
}

/// Encode the prompt once. Process all segments through each GPU model before
/// releasing it, so only one synthesis model occupies VRAM at a time.
pub fn generate_raw(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt_wav: &str,
    options: &GenerateOptions,
) -> Result<GeneratedAudio> {
    Ok(generate_with_stats(paths, device, text, lang, prompt_wav, options, None)?.0)
}

/// Generate audio and report wall times for this call. Pass None for raw
/// input or a normalization data directory for the full text frontend.
pub fn generate_with_stats(
    paths: &Paths,
    device: Option<&str>,
    text: &str,
    lang: &str,
    prompt_wav: &str,
    options: &GenerateOptions,
    tn_dir: Option<&Path>,
) -> Result<(GeneratedAudio, GenerationStats)> {
    let start = Instant::now();
    let mut stats = GenerationStats::default();
    options.validate()?;
    let mut normalizer = match tn_dir {
        Some(dir) => Some(TextNormalizer::load(dir)?),
        None => None,
    };
    let normalized = normalize_and_check(normalizer.as_mut(), text, lang)?;
    let (tokenizer, cfg, sample_rate) = load_metadata(paths)?;
    let segments = build_segments(&normalized, lang, &tokenizer, options)?;
    let owned = {
        let load = Instant::now();
        let encoder = PromptGpu::load(paths, device)?;
        stats.load += load.elapsed();
        let run = Instant::now();
        let features = encoder.encode_wav(prompt_wav)?;
        stats.prompt = run.elapsed();
        features
    };
    let prompt = owned.as_features();
    let decoded = {
        let load = Instant::now();
        let t2s = T2sGpu::load(&paths.t2s, device)?;
        stats.load += load.elapsed();
        decode_stage(
            &t2s, &tokenizer, &segments, lang, &prompt, options, &mut stats,
        )?
    };
    let mels = {
        let load = Instant::now();
        let s2a = S2aGpu::load(&paths.s2a, device)?;
        stats.load += load.elapsed();
        s2a_stage(&s2a, decoded, &prompt, options, &mut stats)?
    };
    let chunks = {
        let load = Instant::now();
        let vocoder = BigVganGpu::load(&paths.bigvgan_weights, cfg, device)?;
        stats.load += load.elapsed();
        vocoder_stage(&vocoder, mels, &mut stats)?
    };
    let wav = crate::segments::cross_fade_concat(chunks, sample_rate, options.cross_fade_duration)?;
    stats.total = start.elapsed();
    Ok((
        GeneratedAudio {
            wav,
            sample_rate,
            segments,
        },
        stats,
    ))
}

fn normalize_and_check(
    normalizer: Option<&mut TextNormalizer>,
    text: &str,
    lang: &str,
) -> Result<String> {
    let normalized = match normalizer {
        Some(normalizer) => normalizer.normalize(text, lang)?,
        None => text.to_owned(),
    };
    if normalized.is_empty() || lang.is_empty() {
        bail!("text and language must be nonempty");
    }
    Ok(normalized)
}

fn build_segments(
    text: &str,
    lang: &str,
    tokenizer: &TextTokenizer,
    options: &GenerateOptions,
) -> Result<Vec<String>> {
    let mut segments = if options.single_segment {
        Vec::new()
    } else {
        crate::segments::segment_text(text, lang, tokenizer, options.max_text_tokens_per_segment)?
    };
    if segments.is_empty() {
        segments.push(text.to_owned());
    }
    Ok(segments)
}

fn decode_stage(
    t2s: &T2sGpu,
    tokenizer: &TextTokenizer,
    segments: &[String],
    lang: &str,
    prompt: &PromptFeatures<'_>,
    options: &GenerateOptions,
    stats: &mut GenerationStats,
) -> Result<Vec<(Vec<u32>, Vec<f32>, usize)>> {
    let mut decoded = Vec::with_capacity(segments.len());
    let mut decode = options.decode.clone();
    let mut seeds = DecodeRng::new(decode.seed);
    for (i, segment) in segments.iter().enumerate() {
        let ids = prepare_ids(tokenizer, segment, lang, prompt)
            .with_context(|| format!("tokenize segment {}", i + 1))?;
        // Preserve single-segment output and give later segments distinct streams.
        if i > 0 {
            decode.seed = seeds.next_u64();
        }
        let mode = raw_decode_mode(options, &decode);
        let run = Instant::now();
        let (codes, latent) = decode_t2s(t2s, &ids, prompt, mode)
            .with_context(|| format!("decode segment {}", i + 1))?;
        stats.t2s += run.elapsed();
        stats.codes += codes.len();
        let frames = layout_target_frames(prompt, codes.len())?;
        decoded.push((codes, latent, frames));
    }
    Ok(decoded)
}

fn s2a_stage(
    s2a: &S2aGpu,
    decoded: Vec<(Vec<u32>, Vec<f32>, usize)>,
    prompt: &PromptFeatures<'_>,
    options: &GenerateOptions,
    stats: &mut GenerationStats,
) -> Result<Vec<(Vec<f32>, usize)>> {
    let run = Instant::now();
    let mut noise = GaussianNoise::new(options.decode.seed);
    let mut mels = Vec::with_capacity(decoded.len());
    for (i, (codes, latent, frames)) in decoded.into_iter().enumerate() {
        let z = draw_noise(prompt.reference_frames, frames, |n| {
            Ok((0..n).map(|_| noise.next_gaussian()).collect())
        })?;
        let mel = run_s2a(
            s2a,
            &codes,
            &latent,
            prompt,
            frames,
            &z,
            options.n_timesteps,
            options.inference_cfg_rate,
        )
        .with_context(|| format!("generate mel for segment {}", i + 1))?;
        mels.push((mel, frames));
    }
    stats.s2a = run.elapsed();
    Ok(mels)
}

fn vocoder_stage(
    vocoder: &BigVganGpu,
    mels: Vec<(Vec<f32>, usize)>,
    stats: &mut GenerationStats,
) -> Result<Vec<Vec<f32>>> {
    let run = Instant::now();
    let mut chunks = Vec::with_capacity(mels.len());
    for (i, (mel, frames)) in mels.into_iter().enumerate() {
        chunks.push(
            run_bigvgan(vocoder, &mel, frames)
                .with_context(|| format!("vocode segment {}", i + 1))?,
        );
    }
    stats.vocoder = run.elapsed();
    Ok(chunks)
}

/// Deterministic Gaussian noise for S2A: SplitMix64 uniforms through
/// Box-Muller. Reproducible for a given seed on this machine, but deliberately
/// not PyTorch's RNG stream.
struct GaussianNoise {
    rng: DecodeRng,
    spare: Option<f32>,
}

impl GaussianNoise {
    fn new(seed: u64) -> Self {
        Self {
            rng: DecodeRng::new(seed),
            spare: None,
        }
    }

    fn next_uniform_open(&mut self) -> f32 {
        // 53-bit uniform in (0, 1), kept away from 0 so `ln` stays finite.
        let u = ((self.rng.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9007199254740992.0);
        u as f32
    }

    fn next_gaussian(&mut self) -> f32 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let u1 = self.next_uniform_open() as f64;
        let u2 = self.next_uniform_open() as f64;
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some((radius * angle.sin()) as f32);
        (radius * angle.cos()) as f32
    }
}

fn load_metadata(paths: &Paths) -> Result<(TextTokenizer, BigVganCfg, u32)> {
    let tokenizer = TextTokenizer::load(&paths.tokenizer)
        .with_context(|| format!("load tokenizer {}", paths.tokenizer.display()))?;
    let cfg = paths.bigvgan_cfg()?;
    if cfg.num_mels != MEL_BANDS {
        bail!(
            "pipeline: BigVGAN config has {} mel bands, expected {MEL_BANDS}",
            cfg.num_mels
        );
    }
    let sample_rate = cfg.sampling_rate;
    Ok((tokenizer, cfg, sample_rate))
}

fn prepare_ids(
    tokenizer: &TextTokenizer,
    text: &str,
    lang: &str,
    prompt: &PromptFeatures<'_>,
) -> Result<Vec<u32>> {
    if text.is_empty() {
        bail!("pipeline: text segment is empty");
    }
    if lang.is_empty() {
        bail!("pipeline: language code is empty");
    }
    validate_prompt(prompt)?;

    let formatted = tok::format_prompt(text, lang);
    let ids = tokenizer.encode(&formatted)?;
    if ids.is_empty() {
        bail!("pipeline: tokenizer produced no ids");
    }
    if ids.len() > T2S_MAX_TEXT {
        bail!(
            "pipeline: {} text tokens exceed the {T2S_MAX_TEXT}-token limit",
            ids.len()
        );
    }
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= T2S_TEXT_VOCAB) {
        bail!("pipeline: text token id {id} outside the {T2S_TEXT_VOCAB}-row table");
    }
    Ok(ids)
}

fn raw_decode_mode<'a>(options: &'a GenerateOptions, decode: &'a DecodeOptions) -> DecodeMode<'a> {
    if options.greedy {
        DecodeMode::Greedy {
            max_length: options.decode.max_length,
        }
    } else {
        DecodeMode::Sampled(decode)
    }
}

fn decode_t2s(
    t2s: &T2sGpu,
    ids: &[u32],
    prompt: &PromptFeatures<'_>,
    mode: DecodeMode<'_>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let (generated, mode_name) = match mode {
        DecodeMode::Greedy { max_length } => (
            t2s.generate_greedy(
                ids,
                prompt.semantic,
                prompt.semantic_frames,
                max_length,
                true,
            )
            .context("pipeline: greedy T2S decode")?,
            "greedy",
        ),
        DecodeMode::Sampled(options) => (
            t2s.generate_sampled(ids, prompt.semantic, prompt.semantic_frames, options, true)
                .context("pipeline: sampled T2S decode")?,
            "sampled",
        ),
    };
    if generated.codes.is_empty() {
        bail!("pipeline: {mode_name} decode produced no semantic codes");
    }
    let latent = generated
        .latent
        .with_context(|| format!("pipeline: {mode_name} decode did not return the latent"))?;
    let expected_latent = generated
        .codes
        .len()
        .checked_mul(S2A_LM_LATENT)
        .context("pipeline: latent size overflow")?;
    if latent.len() != expected_latent {
        bail!(
            "pipeline: latent has {} values, expected {expected_latent}",
            latent.len()
        );
    }
    ensure_finite("latent", &latent)?;
    Ok((generated.codes, latent))
}

fn layout_target_frames(prompt: &PromptFeatures<'_>, semantic_len: usize) -> Result<usize> {
    let target_frames = target_mel_frames(semantic_len);
    if target_frames == 0 {
        bail!("pipeline: target mel length is zero");
    }
    let total_rows = prompt
        .reference_frames
        .checked_add(target_frames)
        .context("pipeline: prompt + target frame count overflow")?;
    if prompt.reference_frames > MAX_ROWS || total_rows > MAX_ROWS {
        bail!("pipeline: prompt+target {total_rows} rows exceed S2A capacity {MAX_ROWS}");
    }
    Ok(target_frames)
}

fn draw_noise<F>(prompt_frames: usize, target_frames: usize, noise: F) -> Result<Vec<f32>>
where
    F: FnOnce(usize) -> Result<Vec<f32>>,
{
    let noise_samples = S2aGpu::noise_samples(prompt_frames, target_frames);
    let z = noise(noise_samples).context("pipeline: noise source failed")?;
    if z.len() != noise_samples {
        bail!(
            "pipeline: noise source returned {} values, expected {noise_samples}",
            z.len()
        );
    }
    ensure_finite("noise", &z)?;
    Ok(z)
}

fn run_s2a(
    s2a: &S2aGpu,
    codes: &[u32],
    latent: &[f32],
    prompt: &PromptFeatures<'_>,
    target_frames: usize,
    z: &[f32],
    n_timesteps: usize,
    cfg_rate: f32,
) -> Result<Vec<f32>> {
    let mel = s2a.inference(
        codes,
        latent,
        prompt.reference_mel,
        prompt.reference_frames,
        prompt.style,
        target_frames,
        z,
        n_timesteps,
        cfg_rate,
    )?;
    let expected_mel = MEL_BANDS
        .checked_mul(target_frames)
        .context("pipeline: mel size overflow")?;
    if mel.len() != expected_mel {
        bail!(
            "pipeline: S2A returned {} mel values, expected {expected_mel}",
            mel.len()
        );
    }
    ensure_finite("S2A mel", &mel)?;
    Ok(mel)
}

fn run_bigvgan(bigvgan: &BigVganGpu, mel: &[f32], target_frames: usize) -> Result<Vec<f32>> {
    let wav = bigvgan.forward(mel, target_frames)?;
    if wav.is_empty() {
        bail!("pipeline: BigVGAN returned no samples");
    }
    ensure_finite("waveform", &wav)?;
    Ok(wav)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_greedy_mode_uses_options_max_length_while_legacy_stays_1520() {
        let mut options = GenerateOptions::default();
        options.greedy = true;
        options.decode.max_length = 37;
        let decode = options.decode.clone();
        match raw_decode_mode(&options, &decode) {
            DecodeMode::Greedy { max_length } => assert_eq!(max_length, 37),
            DecodeMode::Sampled(_) => panic!("greedy options must route to greedy decode"),
        }
        // Legacy greedy APIs (`Pipeline::synthesize`, `synthesize_staged`) keep
        // the CUDA-oracle constant 1520.
        assert_eq!(MAX_LENGTH, 1520);
        assert_eq!(DecodeOptions::default().max_length, MAX_LENGTH);

        options.greedy = false;
        match raw_decode_mode(&options, &decode) {
            DecodeMode::Sampled(sampled) => assert_eq!(sampled.max_length, 37),
            DecodeMode::Greedy { .. } => panic!("non-greedy options must route to sampled decode"),
        }
    }

    #[test]
    fn target_length_uses_f64_reference_ratio() {
        assert_eq!(target_mel_frames(129), 221);
        assert_eq!(target_mel_frames(1), 1);
        assert_eq!(target_mel_frames(0), 0);
        // 25 * 1.72 = 43.0 exactly in f64.
        assert_eq!(target_mel_frames(25), 43);
        assert_eq!(target_mel_frames(100), 172);
    }
}
