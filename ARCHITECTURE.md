# Confucius4-TTS inference

Start at `src/main.rs` for CLI options and `src/pipeline.rs` for synthesis.

## Application ownership

The application owns the model lifetime. For a fixed voice, initialize with
`ConfuciusTts::load_voice`. It encodes the WAV and drops the two prompt
networks before loading T2S, S2A and BigVGAN. Use the returned `FixedVoice`
for successive requests. Language-specific normalization tables are loaded
on first use. Pass `None` as the third argument to skip normalization.

```rust
use confucius4_tts_wgpu::{config::Paths, pipeline::{ConfuciusTts, GenerateOptions}, tn};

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

If every request can supply a new WAV, use `ConfuciusTts::load` and call
`tts.generate(text, lang, prompt_wav, &options)`. This keeps all five networks
allocated even when idle. On an 8 GiB card this can leave little space for
longer sequences and beam caches. Calling `tts.encode_prompt` once saves
repeated encoding but retains the two encoders for future WAVs.
For a known set of voices, encode them with one `PromptGpu`, drop it, then use
`FixedVoice::from_features` and `generate_with_prompt` to share a single set
of synthesis weights across those voices.
The lower-level `Pipeline` takes precomputed features and explicit noise.
For one-shot CLI runs, the free `generate*` functions still stage one model
group at a time to limit peak VRAM. Repeated application calls should use
the instance methods. No global registry or background service is involved.

## Where to make a change

| Concern | Owner | Check |
| --- | --- | --- |
| Normalization and FST rules | `tn.rs`, `tn/` | `tests/tn.rs` |
| Segment boundaries, joins and token IDs | `segments.rs`, `tok.rs` | Module tests and `tests/pipeline_gpu.rs` |
| Prompt feature shapes and validation | `prompt.rs` | `tests/prompt_gpu.rs` |
| Reference audio and prompt encoding | `audio.rs`, `prompt_gpu.rs`, `w2v_gpu.rs`, `spk_gpu.rs` | `tests/prompt_gpu.rs` |
| Sampling policy, beam scoring and RNG | `decoding.rs` | `tests/decoding_gpu.rs` |
| Transformer execution and KV cache | `t2s_gpu/` | `tests/t2s_gpu.rs` and beam tests in the module |
| Acoustic model and flow steps | `s2a_gpu/` | `tests/s2a_gpu.rs` |
| Mel to waveform | `bigvgan_gpu.rs` | `tests/bigvgan_gpu.rs` |
| Checkpoint discovery and loading | `config.rs`, `weights.rs`, `pt.rs` | `config.rs` unit tests |

Paths in the owner column are relative to `src/`. The public prompt types
remain available through `pipeline`.

## Model boundaries

The T2S and S2A module roots own shared types, constants and kernel registries.
Their private children implement the existing public methods.

* `t2s_gpu/load.rs` uploads weights and builds resources. `forward.rs` records
  transformer passes. `cache.rs` manages physical beam slots and KV copies.
  `decode.rs` drives generation using the policies in `decoding.rs`.
* `s2a_gpu/setup.rs` builds the weight, buffer and operation bindings.
  `exec.rs` records conditioning, DiT evaluations and Euler steps.
  Project the conditioning once per solve after initializing both guidance
  branches. A standalone velocity call must refresh the same projection.
* Each of `t2s`, `s2a`, `spk`, `w2v` and `bigvgan` keeps its CPU forward
  implementation in a private `reference.rs`. This is a source boundary.
  The methods remain compiled for oracle comparisons and API compatibility.
  Model loading and host work used by GPU synthesis, including T2S embedding
  preparation, stay in the parent. The GPU path still uses host preprocessing.

## GPU changes

* Keep device selection, buffer transfers, bindings and command submission in
  `src/gpu/`. This layer should have no dependencies on individual models.
* Keep tensor layouts, scratch lifetimes, dispatch dimensions and operation
  order in the owning model. New kernels belong under `src/shaders/<model>/`.
  Kernels used by multiple models live in `src/shaders/shared/`.
* Bind WGSL with `include_str!` and register it in the model's `SHADERS` list
  for Naga validation. A binding change needs a matching host layout.
* Keep the small first submission for Pascal GPUs. Changes to shared code
  need checks across all stages, including the prompt and vocoder.

### Weight layout during loading

The shared tiled GEMM/convolution source is specialized by `gpu/shaders.rs`.
All linear weights are stored as `[k, n]`. Wav2Vec2-BERT's checkpoint stores
`[n, k]`; `w2v_gpu.rs` transposes those matrices once during upload with
`gpu/layout.rs`. Rows above one use `tiled_gemm.wgsl`; a single row uses GEMV.
Verify both paths with the single-row and partial-tile prompt test.

For kernels that require a converted layout, `gpu/layout.rs` transposes
matrices or reorders ordinary Conv1d weights in blocks during upload. Rayon
workers write disjoint destination rows for large tensors. BigVGAN's
ConvTranspose1d has a different source layout and keeps its own converter.
Its GPU kernel splits output rows by phase (`t_out mod stride`) so each phase
only iterates the valid taps, falling back to the scalar kernel when channels
are not multiples of four.

### W8 checkpoints

`tools/pack_w8a8.py` turns an FP32 bundle into a packed W8 bundle: grouped
symmetric int8 codes plus one FP32 scale per (16-column tile, 64-k group),
layout `codes [tiles, ng, 16, 16, 4]` i8 and `scales [tiles, ng, 16]` f32,
with a `__c4_w8a8.manifest` tensor (format `confucius4-t2s-w8a8` or
`confucius4-s2a-w8a8`, version 1, layout `n16-k64-j16-c16-i8le`). Only the
dense bundle-level linear weights are packed:

* **T2S** (`t2s_model.safetensors`): the 96 GPT block matrices (`attn.c_attn`,
  `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj` per layer). Embeddings, the semantic
  head, norms and biases stay FP32.
* **S2A** (`s2a_model.safetensors`, preferred over the torch `s2a_model.pt` by
  `config::Paths::discover`): the 13 DiT block matrices (`attention.wqkv`,
  `attention.wo`, `feed_forward.w1/w3/w2`, `skip_in_linear`) and the global
  dense projections (`input_embed.mu_projection`, `input_embed.proj`,
  `skip_linear`, `conv1`, `res_projection`, `final_layer.linear`,
  `encoder_proj`, `length_regulator.content_in_proj`) plus the 16 WaveNet
  weight-normed convolutions (`in_layers.0..7` k=5 and `res_skip_layers.0..7`
  k=1, folded to `[ks, cin, cout]` in time-major tap layout). Embeddings,
  modulation and timestep linears, biases, norms, the WaveNet `cond_layer`
  (m=1), the length regulator and `conv2` stay FP32.

Loading the FP32 file selects the FP32 path; loading a packed file selects the
W8 path — there is no precision flag or per-device branch. The shared A8
kernels (`shaders/shared/w8a8_prepare.wgsl`, `w8a8_gemm.wgsl`,
`w8a8_gemm64.wgsl`) quantize activations to int8 per row and 64-k group into
split buffers — scales `[row][group]` f32 and quads `[row][group][jq]`
`vec4<u32>` — so each group stages whole rows with aligned vec4 loads and no
per-word index math. Both GEMM variants accumulate `dot4I8Packed` sums per
output and apply the group scales in ascending group order with bias last; the
32-row kernel is used for `m <= 32`, the 64-row (128-thread, 8x4 outputs per
thread) kernel for larger `m` so the weight tile is read once per 64 rows.
`shaders/shared/w8a8_conv.wgsl` is the time-major convolution counterpart
(64 rows x 64 columns, 128 threads): it stages a `64 + 2*pad` row activation
window per 64-channel group, then walks the taps staging each tap's weight
tile, and accumulates per `(group, tap)` with bias last; grid z selects the
batch slice of `m` rows.

T2S packed weights drive two activation-precision execution paths:

* **A8** (`w8a8_gemv.wgsl` + the shared GEMMs): sampled beam search, where
  stochastic sampling tolerates the small activation-quantization perturbation.
* **A32** (`t2s/w8a32_gemv.wgsl` + `w8a32_gemm.wgsl`): activations stay FP32
  and each int8 weight is dequantized in-register (`f32(q) * scale`). No
  activation quantization error, so logits match the weight-only quantized
  model. Used by deterministic greedy decoding and the teacher-forced forward:
  greedy argmax over activation-quantized logits can enter repetition loops and
  run to the length cap.

`generate_greedy` and `forward_embeds`/`logits` use A32; `generate_sampled`
(prefill, single-beam decode, batched beam search and the latent teacher pass)
uses A8. The semantic head is never packed and always runs the FP32 GEMV/GEMM.
Both paths are selected per call in `t2s_gpu/forward.rs`; keep them in sync when
adding a projection. S2A uses A8 for every packed linear (its Euler loop is
fixed-horizon; the host quantization scratch is shared across linears and sized
for `MAX_Q * 24` row-groups). Validate packed checkpoints by comparing A32
against the same codes dequantized to FP32 (greedy codes must match), against
the FP32 checkpoint (expect a small divergence but no runaway), and for S2A by
comparing `solve_euler` mel output against the FP32 model.

### S2A and BigVGAN kernel contracts

`shaders/shared/tiled_gemm.wgsl` is compiled twice. The Rust module supplies the
`CONVOLUTION` constant for dense and time-major convolution pipelines.
Both use 64 × 64 output tiles and a uniform ordered as rows, output channels,
input channels, kernel width and dilation. Dense sets width to zero and uses
one tap. S2A convolutions have unit dilation. BigVGAN passes the dilation of
each residual convolution and uses its scalar kernel for the mono output,
unaligned channels and grids beyond the per-dimension dispatch limit.
Keep input and output channels divisible by four for the vector bindings.
Preserve the reduction order across 16-channel blocks, taps, then channels
within a block. Accumulate bias last. Single-row dense operations use GEMV.

Attention shares keys and values across eight queries from the same head and
batch. Round up the query grid and guard the final writes. After changes,
run the S2A GPU tests for partial tiles, consecutive calls, guidance on/off
and the complete CUDA trace.

### Fused epilogues and layouts

Several kernels fuse a following elementwise pass into a GEMM to keep the
number of dispatches down; each keeps the original ordering of the separate
passes (bias last, then the elementwise step):

* `s2a/tiled_gemm_silu_mul.wgsl` runs the `w3` dense GEMM and writes
  `silu(gate) * up` with `gate` coming from the `w1` output buffer. The
  `silu_mul.wgsl` binding order matches (it writes `up` from `gate`).
* `s2a/tiled_gemm_add.wgsl` adds the residual (`y += x * w + bias`) for the
  `wo` and `w2` projections when the batch has more than one row; single-row
  calls keep the separate GEMV plus `add`.
* `t2s/attention_beam.wgsl` writes the current token's K/V rows into the
  selected physical slot before attending over `0..base`, replacing the
  separate `kv_write_beam` dispatch. It keeps the barriers and packing rules
  of the unbatched path.
* `bigvgan/upsample.wgsl` fuses the alias-free upsample filter with the
  Snake/SnakeBeta activation; `downsample` uses its own `[uniform, x, y]`
  layout (`act4`).
* CAMPPlus 1x1 convolutions route through `spk/linear.wgsl`, a 16 × 64 tile
  GEMM whose bias is indexed by output row and whose K accumulation matches
  the old conv1d path bit for bit.
* `tiled_gemm.wgsl`'s convolution branch loads one input row block including
  the left/right context per k block, so it requires `pad <= 32`; S2A rejects
  larger pads at setup and BigVGAN falls back to its scalar kernel.

### WaveNet during Euler integration

Euler zeros the prompt after each step. Keep the transformer attention over
all frames, then pack the suffix needed by WaveNet separately for each CFG
branch. The eight centered width-five convolutions need 16 frames of left
context in total. The gates and width-one residual projections are local to
each frame. Revisit the context calculation if the temporal dependencies change.

Packing reads `wn_cur` and writes `wn_out`. In compact mode the convolution
state lives in `wn_out` and the skip sum accumulates in `wn_cur`. Unpacking
restores the full batch stride in `wn_out` before the residual projection.
Velocity calls, traced calls and prompts within the context use the full path.
Compare both paths on the same device and check the final waveform hash.

## Verification

Run `cargo check --all-targets` and `cargo test --lib --test cli` without
weights. For CUDA comparisons set `C4_MODEL_DIR` and `C4_GOLDEN` to the local
checkpoints and reference dump. Prompt tests also use `C4_PROMPT_WAV` and
`C4_VARIANTS_DIR`. Run GPU tests serially to avoid overlapping model loads.

```sh
cargo test --release --lib --test prompt_gpu --test t2s_gpu --test decoding_gpu --test s2a_gpu --test bigvgan_gpu --test pipeline_gpu -- --include-ignored --test-threads=1
```

Compare deterministic stage outputs before benchmarking. For sampled audio,
compare fixed seeds within the same runtime. Rust and PyTorch use different
random streams. Use `synthesize --verbose` to separate loading time from
inference and record the input, device, beam count and generated code count.
