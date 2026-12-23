//! Full upstream lifecycle, including text normalization and prompt encoding.
//! Run serially on a GPU that fits all five models.
use anyhow::{Context, Result};
use confucius4_tts_wgpu::{
    config::Paths,
    pipeline::{self, ConfuciusTts, GenerateOptions},
    tn,
};
use std::time::Instant;

#[test]
#[ignore = "requires Vulkan, all checkpoints, TN data and C4_PROMPT_WAV"]
fn load_once_and_repeat_full_synthesis() -> Result<()> {
    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let device = device.as_deref();
    let wav = std::env::var("C4_PROMPT_WAV").context("missing C4_PROMPT_WAV")?;
    let tn_dir = tn::default_dir();
    let mut opts = GenerateOptions::default();
    opts.decode.seed = 42;
    let text = "Hello, this is a test.";
    // Finish the low-memory call before allocating the reusable models.
    let expected =
        pipeline::generate_with_tn_dir(&paths, device, text, "en", &wav, &opts, &tn_dir)?;
    let start = Instant::now();
    let tts = ConfuciusTts::load(&paths, device, Some(&tn_dir))?;
    println!("initialization {:?}", start.elapsed());
    for request in 1..=2 {
        let (out, stats) = tts.generate_with_stats(text, "en", &wav, &opts)?;
        println!("request {request} {stats:?}");
        assert!(stats.load.is_zero());
        assert_eq!(out.sample_rate, expected.sample_rate);
        assert_eq!(out.segments, expected.segments);
        assert_eq!(out.wav.len(), expected.wav.len());
        assert!(out
            .wav
            .iter()
            .zip(&expected.wav)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let features = tts.encode_prompt(&wav)?;
    let (out, stats) =
        tts.generate_with_prompt_and_stats(text, "en", &features.as_features(), &opts)?;
    assert!(stats.load.is_zero() && stats.prompt.is_zero());
    assert_eq!(out.wav.len(), expected.wav.len());
    assert!(out
        .wav
        .iter()
        .zip(&expected.wav)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    Ok(())
}

#[test]
#[ignore = "requires Vulkan, all checkpoints, TN data and C4_PROMPT_WAV"]
fn fixed_voice_reuses_features_without_prompt_models() -> Result<()> {
    let paths = Paths::discover(None)?;
    let device = std::env::var("C4_DEVICE").ok();
    let device = device.as_deref();
    let wav = std::env::var("C4_PROMPT_WAV").context("missing C4_PROMPT_WAV")?;
    let tn_dir = tn::default_dir();
    let mut opts = GenerateOptions::default();
    opts.decode.seed = 42;
    let text = "Hello, this is a test.";
    let expected =
        pipeline::generate_with_tn_dir(&paths, device, text, "en", &wav, &opts, &tn_dir)?;
    let start = Instant::now();
    let voice = ConfuciusTts::load_voice(&paths, device, Some(&tn_dir), &wav)?;
    println!("voice initialization {:?}", start.elapsed());
    for request in 1..=2 {
        let (out, stats) = voice.generate_with_stats(text, "en", &opts)?;
        println!("voice request {request} {stats:?}");
        assert!(stats.load.is_zero() && stats.prompt.is_zero());
        assert_eq!(out.segments, expected.segments);
        assert_eq!(out.sample_rate, expected.sample_rate);
        assert_eq!(out.wav.len(), expected.wav.len());
        assert!(out
            .wav
            .iter()
            .zip(&expected.wav)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    Ok(())
}
