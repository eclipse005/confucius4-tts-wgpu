//! confucius4-tts: pure-Rust wgpu port of Confucius4-TTS.
//!
//! The CLI mirrors `confuciustts/cli/run_inference.py`; `vocode` exists so the
//! vocoder can be checked on its own against a dumped mel before the whole
//! pipeline is wired up, and `synthesize` runs the full GPU pipeline.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use confucius4_tts_wgpu::bigvgan::BigVgan;
use confucius4_tts_wgpu::bigvgan_gpu::BigVganGpu;
use confucius4_tts_wgpu::config::Paths;
use confucius4_tts_wgpu::golden;
use confucius4_tts_wgpu::pipeline::{generate_with_stats, GenerateOptions};
use confucius4_tts_wgpu::tn::{dir_for_roots, TextNormalizer};

#[derive(Parser)]
#[command(name = "confucius4-tts", version, about = "Confucius4-TTS on wgpu")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the GPU adapters wgpu can see.
    Devices,
    /// Show the text passed to segmentation without loading GPU models.
    Normalize {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Checkpoint root(s), repeatable or `;`-separated; defaults to
        /// C4_MODEL_DIR / HF_HOME.
        #[arg(long)]
        model_dir: Vec<String>,
    },
    /// Mel -> waveform with BigVGAN only (raw f32 mel, `(n_mels, frames)`).
    Vocode {
        /// Raw little-endian f32 mel file.
        #[arg(long)]
        mel: String,
        /// Mel frames in the file.
        #[arg(long)]
        frames: usize,
        /// Mel bands (must match the checkpoint).
        #[arg(long, default_value_t = 80)]
        bins: usize,
        #[arg(long)]
        output: String,
        /// `vulkan` (default discrete Vulkan GPU), an adapter name substring
        /// such as `NVIDIA` or `AMD`, or explicit `cpu`.
        #[arg(long, default_value = "vulkan")]
        device: String,
        /// Checkpoint root(s), repeatable or `;`-separated; defaults to
        /// C4_MODEL_DIR / HF_HOME.
        #[arg(long)]
        model_dir: Vec<String>,
    },
    /// Synthesize text to WAV with normalization and automatic segmentation.
    ///
    /// Use --raw for reference segmentation with no text normalization. By default T2S uses the native
    /// reference's sampled beam search (3 beams, temperature 0.8, top-k 30,
    /// top-p 0.8, repetition penalty 10, early stopping, max length 1520);
    /// `--greedy` selects the deterministic greedy CUDA-oracle path. `--seed`
    /// makes sampled T2S decoding and the S2A Gaussian noise reproducible in
    /// this crate, but it is not PyTorch's RNG and will not match Python
    /// output sample for sample.
    Synthesize {
        /// Input text.
        #[arg(long)]
        text: String,
        /// Skip text normalization while keeping reference segmentation.
        #[arg(long)]
        raw: bool,
        /// Print segment text, model loading time, stage timings and RTF.
        #[arg(long)]
        verbose: bool,
        /// Bypass segmentation and punctuation changes for one literal segment.
        #[arg(long, conflicts_with = "max_text_tokens_per_segment")]
        single_segment: bool,
        /// Reference segmentation threshold (characters for zh, tokens otherwise).
        #[arg(long, default_value_t = 80)]
        max_text_tokens_per_segment: usize,
        /// Combined fade-out, silence and fade-in duration in seconds.
        #[arg(long, default_value_t = 0.3)]
        cross_fade_duration: f64,
        /// Number of flow matching steps.
        #[arg(long, default_value_t = 25)]
        diffusion_steps: usize,
        /// Classifier-free guidance strength.
        #[arg(long, default_value_t = 0.7)]
        cfg_strength: f32,
        /// Language code, e.g. `en`.
        #[arg(long)]
        lang: String,
        /// Reference WAV used for the prompt features.
        #[arg(long)]
        prompt_wav: String,
        /// Output WAV path.
        #[arg(long)]
        output: String,
        /// `vulkan` (default discrete Vulkan GPU) or an adapter name substring
        /// such as `NVIDIA` or `AMD`.
        #[arg(long, default_value = "vulkan")]
        device: String,
        /// Checkpoint root(s), repeatable or `;`-separated; defaults to
        /// C4_MODEL_DIR / HF_HOME.
        #[arg(long)]
        model_dir: Vec<String>,
        /// Use deterministic greedy decoding (CUDA-oracle path) instead of the
        /// default sampled beam search.
        #[arg(long)]
        greedy: bool,
        /// Seed for sampled T2S decoding and S2A Gaussian noise (reproducible
        /// here; not PyTorch RNG).
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Sampled beam width (reference default 3; 1 selects single-beam sample).
        #[arg(long, default_value_t = 3)]
        num_beams: usize,
        /// Sampling temperature > 0 (reference default 0.8).
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        /// Top-k logits filter >= 1 (reference default 30).
        #[arg(long, default_value_t = 30)]
        top_k: usize,
        /// Nucleus top-p in (0, 1] (reference default 0.8).
        #[arg(long, default_value_t = 0.8)]
        top_p: f32,
        /// Repetition penalty > 0 (reference default 10.0).
        #[arg(long, default_value_t = 10.0)]
        repetition_penalty: f32,
        /// Maximum total sequence length including prompt+BOS rows (reference default 1520).
        #[arg(long, default_value_t = 1520)]
        max_length: usize,
        /// Beam length penalty (reference default 1.0).
        #[arg(long, default_value_t = 1.0)]
        length_penalty: f32,
        /// Disable early stopping in sampled beam search (reference default enabled).
        #[arg(long)]
        no_early_stopping: bool,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Normalize {
            text,
            lang,
            model_dir,
        } => {
            let roots: Vec<std::path::PathBuf> = if model_dir.is_empty() {
                confucius4_tts_wgpu::config::roots_from_env()
            } else {
                model_dir
                    .iter()
                    .flat_map(|s| s.split(';'))
                    .map(std::path::PathBuf::from)
                    .collect()
            };
            println!(
                "{}",
                TextNormalizer::load(&dir_for_roots(&roots))?.normalize(&text, &lang)?
            );
            Ok(())
        }
        Cmd::Devices => {
            for line in adapters() {
                println!("{line}");
            }
            Ok(())
        }
        Cmd::Vocode {
            mel,
            frames,
            bins,
            output,
            device,
            model_dir,
        } => {
            let roots: Vec<std::path::PathBuf> = if model_dir.is_empty() {
                confucius4_tts_wgpu::config::roots_from_env()
            } else {
                model_dir
                    .iter()
                    .flat_map(|s| s.split(';'))
                    .map(std::path::PathBuf::from)
                    .collect()
            };
            let paths = Paths::discover_all(&roots)?;
            let cfg = paths.bigvgan_cfg()?;
            let bytes = std::fs::read(&mel).with_context(|| format!("read {mel}"))?;
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            anyhow::ensure!(
                values.len() == bins * frames,
                "{mel} holds {} values, expected {bins} x {frames}",
                values.len()
            );
            let wav = if device.eq_ignore_ascii_case("cpu") {
                let vocoder = BigVgan::load(&paths.bigvgan_weights, cfg)?;
                vocoder.forward(&values, frames)?
            } else {
                let vocoder = BigVganGpu::load(&paths.bigvgan_weights, cfg, Some(&device))?;
                vocoder.forward(&values, frames)?
            };
            let rate = paths.bigvgan_cfg()?.sampling_rate;
            confucius4_tts_wgpu::audio::write_wav(&output, &wav, rate)?;
            println!(
                "wrote {output} ({:.2}s @ {rate})",
                wav.len() as f64 / rate as f64
            );
            let _ = golden::dir();
            Ok(())
        }
        Cmd::Synthesize {
            text,
            raw,
            verbose,
            single_segment,
            max_text_tokens_per_segment,
            cross_fade_duration,
            diffusion_steps,
            cfg_strength,
            lang,
            prompt_wav,
            output,
            device,
            model_dir,
            greedy,
            seed,
            num_beams,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            max_length,
            length_penalty,
            no_early_stopping,
        } => {
            anyhow::ensure!(
                !device.eq_ignore_ascii_case("cpu"),
                "synthesize requires a Vulkan GPU; the CPU pipeline is not wired into this command \
                 (pass --device vulkan or an adapter name substring such as NVIDIA)"
            );
            let decode_options = confucius4_tts_wgpu::decoding::DecodeOptions {
                max_length,
                num_beams,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                length_penalty,
                early_stopping: !no_early_stopping,
                seed,
            };
            let options = GenerateOptions {
                decode: decode_options,
                greedy,
                single_segment,
                max_text_tokens_per_segment,
                cross_fade_duration,
                n_timesteps: diffusion_steps,
                inference_cfg_rate: cfg_strength,
            };
            options.validate()?;
            let roots: Vec<std::path::PathBuf> = if model_dir.is_empty() {
                confucius4_tts_wgpu::config::roots_from_env()
            } else {
                model_dir
                    .iter()
                    .flat_map(|s| s.split(';'))
                    .map(std::path::PathBuf::from)
                    .collect()
            };
            let paths = Paths::discover_all(&roots)?;
            let tn_dir = dir_for_roots(&roots);
            let (out, stats) = generate_with_stats(
                &paths,
                Some(&device),
                &text,
                &lang,
                &prompt_wav,
                &options,
                (!(raw || single_segment)).then_some(tn_dir.as_path()),
            )?;
            if verbose {
                for (i, segment) in out.segments.iter().enumerate() {
                    eprintln!("segment {}/{} {segment:?}", i + 1, out.segments.len());
                }
                let seconds = out.wav.len() as f64 / f64::from(out.sample_rate);
                eprintln!(
                    "load={:.3}s prompt={:.3}s t2s={:.3}s codes={} s2a={:.3}s vocoder={:.3}s",
                    stats.load.as_secs_f64(),
                    stats.prompt.as_secs_f64(),
                    stats.t2s.as_secs_f64(),
                    stats.codes,
                    stats.s2a.as_secs_f64(),
                    stats.vocoder.as_secs_f64(),
                );
                eprintln!(
                    "inference={:.3}s inference_rtf={:.3} pipeline={:.3}s pipeline_rtf={:.3}",
                    stats.inference().as_secs_f64(),
                    stats.inference().as_secs_f64() / seconds,
                    stats.total.as_secs_f64(),
                    stats.total.as_secs_f64() / seconds,
                );
            }
            println!("synthesized {} segment(s)", out.segments.len());
            confucius4_tts_wgpu::audio::write_wav(&output, &out.wav, out.sample_rate)?;
            println!(
                "wrote {output} ({:.2}s @ {})",
                out.wav.len() as f64 / out.sample_rate as f64,
                out.sample_rate
            );
            Ok(())
        }
    }
}

fn adapters() -> Vec<String> {
    use wgpu::Backends;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = Backends::VULKAN | Backends::GL | Backends::METAL;
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    adapters
        .iter()
        .map(|adapter| {
            let info = adapter.get_info();
            format!(
                "{} ({:?}, {:?}, driver {})",
                info.name, info.backend, info.device_type, info.driver
            )
        })
        .collect()
}
