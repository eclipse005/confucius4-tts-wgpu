# Confucius4-TTS wgpu

**Confucius4-TTS zero-shot speech synthesis in Rust with wgpu — 14 languages, packed W8A8/W8A32 inference, embedded text normalization, hand-written CPU reference.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/confucius4-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/confucius4-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/confucius4-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/confucius4-tts-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/confucius4-tts-wgpu/build.yml?branch=main&style=flat-square&label=build)](https://github.com/eclipse005/confucius4-tts-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/confucius4-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install)

**English** · [简体中文](README.zh-CN.md)

A native Rust implementation of
[Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) — a
two-stage zero-shot TTS system combining Wav2Vec2-BERT + CAMPPlus prompt
encoding, a GPT-2-style text-to-semantic (T2S) model, a flow-matching
semantic-to-acoustic (S2A) DiT + WaveNet model, and a BigVGAN v2 22 kHz
vocoder — using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run Confucius4-TTS **locally and natively** — no Python,
no PyTorch, no ONNX Runtime, and no CUDA toolkit at runtime.

### Features

* 🦀 Pure Rust — one binary, nothing else to install
* 🎮 GPU acceleration through wgpu (Vulkan / Metal / GL), one code path for every vendor
* 🖥️ Windows / macOS / Linux
* ⚡ Hand-written CPU kernels (no NN framework, just `rayon`) for reference/parity and `vocode --device cpu`
* 🎙️ Zero-shot voice cloning from any reference WAV via Wav2Vec2-BERT + CAMPPlus prompt encoding
* 🌏 14 languages supported by the checkpoint: Chinese, English, Japanese, Korean, German, French, Spanish, Indonesian, Italian, Thai, Portuguese, Russian, Malay, Vietnamese
* 🔤 Embedded gzip-compressed text normalization data (`assets/tn/` for `zh`, `en`, and `ja`) — no external FST directory required; `C4_TN_DIR` or `--model-dir/tn` can override it
* 📦 FP32 and packed W8A8/W8A32 checkpoint support (generated offline with `tools/pack_w8a8.py`) — auto-selected from the checkpoint bundle with no runtime flag
* 🔁 Resident library API (`ConfuciusTts::load_voice` / `FixedVoice` / `ConfuciusTts::load`), plus staged low-VRAM execution for one-shot CLI runs
* 🎚️ Reproducible sampled beam search via `--seed`, plus deterministic `--greedy` decoding (CUDA-oracle path)
* 🧪 Headless unit tests, static WGSL validation (`naga`), and optional CUDA oracle / GPU parity suites

### Install

```bash
git clone https://github.com/eclipse005/confucius4-tts-wgpu.git
cd confucius4-tts-wgpu
cargo build --release        # target/release/confucius4-tts
```

Requires a recent stable Rust (edition 2021) and a GPU driver exposing Vulkan,
Metal or GL. Building does **not** need a CUDA toolkit, a Python environment,
ONNX Runtime, or the model weights.

| Dependency | When |
|---|---|
| `onnxruntime` | Not required. All five networks (Wav2Vec2-BERT, CAMPPlus, T2S, S2A, BigVGAN) run natively in pure Rust + wgpu. |
| `assets/tn/` | Embedded in the binary (gzip-compressed FSTs/tables for `zh`, `en`, `ja`). Set `C4_TN_DIR` or place `tn/digits.json` under `--model-dir` to override. |

### Model download

Weights are **not** included in this repository. Download the official
checkpoints (rights remain with the original authors) from
[netease-youdao/Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS)
on Hugging Face (also mirrored at
[GitHub](https://github.com/netease-youdao/Confucius4-TTS)).

Pass a flat bundle directory or an `HF_HOME`-style cache tree via `--model-dir`
(repeatable or `;`-separated), `C4_MODEL_DIR`, `HF_HOME`, or `./models`. The
directory must contain:

* `t2s_model.safetensors`
* `s2a_model.pt` (FP32) or `s2a_model.safetensors` (packed W8 bundle, preferred if both exist)
* `bigvgan_generator.pt` and `bigvgan_config.json` (or sibling `config.json` in nested layouts)
* `model.safetensors` and `w2v_config.json` (or sibling `config.json` in nested layouts)
* `wav2vec2bert_stats.pt`
* `campplus_cn_common.bin`
* `tokenizer.json`

To create a smaller, faster packed W8 checkpoint bundle (T2S + S2A dense
linears and WaveNet convolutions in grouped int8; BigVGAN and embeddings stay
FP32), run the offline helper once in Python:

```bash
python tools/pack_w8a8.py models/fp32 models/w8a8
```

Loading a packed bundle automatically selects the W8A8/W8A32 GPU kernels — no
extra CLI flag is needed.

### Quick Start

List visible GPU adapters:

```bash
confucius4-tts devices
```

Synthesize speech from a reference WAV:

```bash
confucius4-tts synthesize \
  --model-dir ./models/fp32 \
  --lang en \
  --prompt-wav ./reference.wav \
  --text "Hello, this is a test." \
  --output ./out.wav \
  --verbose
```

Preview text normalization without loading GPU models, or run the BigVGAN
vocoder standalone on a raw little-endian f32 mel dump (`(n_mels, frames)`):

```bash
confucius4-tts normalize --lang en --text "In 2026, it costs $12.50."
confucius4-tts vocode --model-dir ./models/fp32 --mel ./mel.bin --frames 200 --bins 80 --device cpu --output ./voc.wav
```

With `--verbose`, `synthesize` prints each segment, model load time, per-stage
timings (`prompt`, `t2s`, `s2a`, `vocoder`, semantic code count), and RTF to
**stderr**.

### Options

`synthesize` subcommand:

| Option | Description |
|---|---|
| `--text <str>` | Input text (required) |
| `--lang <code>` | Language code, e.g. `en`, `zh`, `ja` (required) |
| `--prompt-wav <wav>` | Reference WAV used for prompt features (required) |
| `--output <file>` | Output WAV path (required) |
| `--model-dir <dir>` | Checkpoint root(s), repeatable or `;`-separated; defaults to `C4_MODEL_DIR` / `HF_HOME` / `./models` |
| `--device <name>` | `vulkan` (default discrete Vulkan GPU) or an adapter name substring (e.g. `NVIDIA`, `AMD`). GPU required |
| `--raw` | Skip text normalization while keeping reference segmentation |
| `--single-segment` | Bypass segmentation and punctuation changes for one literal segment |
| `--max-text-tokens-per-segment <n>` | Segmentation threshold (chars for `zh`, tokens otherwise), default `80` |
| `--cross-fade-duration <f>` | Combined fade-out, silence and fade-in duration in seconds, default `0.3` |
| `--diffusion-steps <n>` | Number of flow-matching Euler steps, default `25` |
| `--cfg-strength <f>` | Classifier-free guidance strength, default `0.7` |
| `--greedy` | Use deterministic greedy decoding (CUDA-oracle path) instead of sampled beam search |
| `--seed <n>` | Seed for sampled T2S decoding and S2A Gaussian noise, default `0` (not PyTorch's RNG) |
| `--num-beams <n>` | Sampled beam width (`1` selects single-beam sampling), default `3` |
| `--temperature <f>` | Sampling temperature (`> 0`), default `0.8` |
| `--top-k <n>` | Top-k logits filter (`>= 1`), default `30` |
| `--top-p <f>` | Nucleus top-p in `(0, 1]`, default `0.8` |
| `--repetition-penalty <f>` | Repetition penalty (`> 0`), default `10.0` |
| `--max-length <n>` | Max total sequence length including prompt+BOS rows, default `1520` |
| `--length-penalty <f>` | Beam length penalty, default `1.0` |
| `--no-early-stopping` | Disable early stopping in sampled beam search |
| `--verbose` | Print segment text, load time, stage timings and RTF |

### Library

The binary is a thin shell over the crate. For a fixed voice,
`ConfuciusTts::load_voice` encodes the prompt WAV once and drops the two prompt
networks before loading T2S, S2A and BigVGAN:

```rust
use confucius4_tts_wgpu::{
    config::Paths,
    pipeline::{ConfuciusTts, GenerateOptions},
    tn,
};

fn speak(prompt_wav: &str, texts: &[String]) -> anyhow::Result<()> {
    let paths = Paths::discover(None)?;
    let voice = ConfuciusTts::load_voice(&paths, None, Some(&tn::default_dir()), prompt_wav)?;
    let options = GenerateOptions::default();
    for text in texts {
        let audio = voice.generate(text, "en", &options)?;
        println!("{} samples at {} Hz", audio.wav.len(), audio.sample_rate);
    }
    Ok(())
}
```

Pass `None` for `tn_dir` to skip text normalization. When requests can supply
different prompt WAVs, use `ConfuciusTts::load` (keeps all five networks
resident; higher VRAM usage) or pre-encode a known set of voices with
`PromptGpu` and share one synthesis stack via `FixedVoice::from_features`. See
[ARCHITECTURE.md](ARCHITECTURE.md) for ownership, kernel layout and W8 details.

### Why wgpu?

Instead of depending on CUDA or another vendor-specific runtime, this port uses
**wgpu** as the GPU abstraction, so one Rust binary runs on NVIDIA, AMD, Intel,
Apple and software adapters. On packed W8 checkpoints, T2S sampled decoding and
S2A run A8 dp4a-style kernels while greedy and teacher-forced T2S passes use
A32 (in-register dequantization) to avoid repetition loops.

DX12 is compiled out on purpose, as in the sibling
[ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) and
[m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) ports: wgpu 30's
default `dx12` backend pulls `windows = 0.62`, which does not build next to
`gpu-allocator` in a host that pins `windows = 0.61`. Add the feature back if
your host needs it; inference is identical.

### Project Status

The CLI covers device listing, text normalization, standalone vocoding, and
end-to-end zero-shot synthesis (with both FP32 and packed W8 bundles).

* `synthesize` **requires a GPU** (`vulkan` or an adapter substring); the CPU
  reference modules remain available for oracle comparisons and `vocode --device cpu`,
  but are not wired into the full `synthesize` CLI command.
* **Streaming is not implemented.**
* Model checkpoints are loaded from local disk only (no built-in Hugging Face
  download).
* `--seed` is reproducible within this crate, but uses a different RNG than
  PyTorch and will not match Python output sample for sample.

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries, shader contracts,
and verification commands (including CUDA oracle and GPU parity tests).

### Related

* [Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) — the official model and reference implementation
* [Confucius4-TTS weights](https://huggingface.co/netease-youdao/Confucius4-TTS) — official checkpoints on Hugging Face
* [wgpu](https://github.com/gfx-rs/wgpu)
* [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) — sibling speech port sharing the same wgpu and build conventions
* [m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) — sibling speech port sharing the same wgpu and build conventions

### License

Apache-2.0; see [LICENSE](LICENSE).

This repository is an **independent Rust inference implementation** for loading
and running the officially released Confucius4-TTS checkpoints — not an
official NetEase Youdao release, and not affiliated with the original authors.
Model weights and the text-normalization assets remain under the terms of their
respective owners.
