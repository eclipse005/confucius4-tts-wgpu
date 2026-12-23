//! Confucius4-TTS in Rust: wgpu GPU inference and a hand-written CPU twin.
//!
//! The reference is `netease-youdao/Confucius4-TTS`, a two-stage zero-shot TTS
//! system: a Wav2Vec2-BERT + CAMPPlus prompt encoder feeds a GPT2-style
//! text-to-semantic model (T2S), whose semantic tokens and hidden states drive a
//! flow-matching semantic-to-acoustic model (S2A) that emits an 80-band mel for
//! the BigVGAN v2 22 kHz vocoder.
//!
//! Layout
//! * [`pipeline`]  — staged synthesis and the resident model API
//! * [`config`]    — checkpoint discovery and the audio hyper-parameters
//! * [`weights`]   — safetensors (f32) and torch `.pt` state dicts, as stored
//! * [`pt`]        — the torch ZIP/pickle reader behind [`weights`]
//! * [`audio`]     — WAV I/O, torchaudio resampling, librosa mel, kaldi fbank
//! * [`cpu_ops`]   — the hand-written CPU kernels (the oracle-comparable path)
//! * [`t2s`], [`w2v`], [`spk`], [`s2a`], [`bigvgan`] — the five networks
//! * [`tok`], [`segments`] — tokenizer, raw-text segmentation and audio joins
//! * [`decoding`], [`tn`] — semantic-token sampling/beam search and text normalization
//! * [`t2s_gpu`], [`s2a_gpu`], [`bigvgan_gpu`], [`w2v_gpu`], [`spk_gpu`],
//!   [`prompt_gpu`] — the wgpu backends
//! * private `gpu` module — shared adapter, buffer/upload/readback, binding and dispatch helpers
//! * [`golden`]    — the `.npy`/raw reader the parity tests use

// Kernel launchers take one argument per tensor and scalar, mirroring their
// WGSL bindings; a params struct would only be rebuilt at every call site.
#![allow(clippy::too_many_arguments)]
// Float literals keep the precision they were measured or compared at.
#![allow(clippy::excessive_precision)]

pub mod audio;
pub mod bigvgan;
pub mod bigvgan_gpu;
pub mod config;
pub mod cpu_ops;
pub mod decoding;
pub mod golden;
mod gpu;
pub mod pipeline;
mod prompt;
pub mod prompt_gpu;
pub mod pt;
pub mod s2a;
pub mod s2a_gpu;
pub mod segments;
pub mod spk;
pub mod spk_gpu;
pub mod t2s;
pub mod t2s_gpu;
pub mod tn;
pub mod tok;
pub mod w2v;
pub mod w2v_gpu;
pub mod weights;
