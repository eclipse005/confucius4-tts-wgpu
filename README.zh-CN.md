# Confucius4-TTS wgpu

**用 Rust + wgpu 实现 Confucius4-TTS 零样本语音合成 —— 支持 14 种语言、W8A8/W8A32 打包量化推理、内置文本正则，另带手写 CPU 参考实现。**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/confucius4-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/confucius4-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/confucius4-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/confucius4-tts-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/confucius4-tts-wgpu/build.yml?branch=main&style=flat-square&label=build)](https://github.com/eclipse005/confucius4-tts-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/confucius4-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#安装) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#安装) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#安装)

[English](README.md) · **简体中文**

[Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) 的原生 Rust
实现 —— 两阶段零样本 TTS 系统，包含 Wav2Vec2-BERT + CAMPPlus 提示音编码、GPT-2
风格文本到语义模型（T2S）、流匹配语义到声学模型（S2A DiT + WaveNet）以及
BigVGAN v2 22 kHz 声码器 —— GPU 部分用 [wgpu](https://github.com/gfx-rs/wgpu) 加速。

目标很简单：让 Confucius4-TTS **在本地原生跑起来**，运行时不需要 Python、
不需要 PyTorch、不需要 ONNX Runtime、也不需要 CUDA toolkit。

### 特性

* 🦀 纯 Rust —— 一个二进制，不用装别的东西
* 🎮 通过 wgpu 使用 GPU（Vulkan / Metal / GL），各家显卡同一条代码路径
* 🖥️ Windows / macOS / Linux
* ⚡ 手写 CPU kernel（不依赖任何神经网络框架，只有 `rayon`），用于参考对齐和 `vocode --device cpu`
* 🎙️ 零样本音色克隆：通过 Wav2Vec2-BERT + CAMPPlus 从任意参考 WAV 提取提示特征
* 🌏 支持权重覆盖的 14 种语言：中文、英文、日文、韩文、德文、法文、西班牙文、印尼文、意大利文、泰文、葡萄牙文、俄文、马来文、越南文
* 🔤 内嵌 gzip 压缩的文本正则数据（`assets/tn/`，含 `zh`、`en`、`ja`）——无需外部 FST 目录；也可用 `C4_TN_DIR` 或 `--model-dir/tn` 覆盖
* 📦 支持 FP32 与打包 W8A8/W8A32 权重（通过 `tools/pack_w8a8.py` 离线生成）——按目录中的权重文件自动选择，无需额外开关
* 🔁 常驻库 API（`ConfuciusTts::load_voice` / `FixedVoice` / `ConfuciusTts::load`），单次 CLI 则按阶段加载以压低峰值显存
* 🎚️ `--seed` 可复现采样 beam search，另有确定性 `--greedy` 解码（CUDA 对齐路径）
* 🧪 无头单元测试、静态 WGSL 校验（`naga`），以及可选的 CUDA oracle / GPU 对齐测试集

### 安装

```bash
git clone https://github.com/eclipse005/confucius4-tts-wgpu.git
cd confucius4-tts-wgpu
cargo build --release        # target/release/confucius4-tts
```

需要较新的 stable Rust（edition 2021）和支持 Vulkan / Metal / GL 的显卡驱动。
编译**不需要** CUDA toolkit、Python 环境、ONNX Runtime 或模型权重。

| 依赖 | 什么时候需要 |
|---|---|
| `onnxruntime` | 不需要。五个网络（Wav2Vec2-BERT、CAMPPlus、T2S、S2A、BigVGAN）全部以纯 Rust + wgpu 原生运行。 |
| `assets/tn/` | 已内嵌进二进制（`zh`、`en`、`ja` 的 gzip 压缩 FST / 词表）。设置 `C4_TN_DIR` 或在 `--model-dir` 下放 `tn/digits.json` 可覆盖。 |

### 下载模型

权重**不在**本仓库内。请从 Hugging Face 的
[netease-youdao/Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS)
下载官方 checkpoint（权利归原作者；代码仓库见
[GitHub](https://github.com/netease-youdao/Confucius4-TTS)）。

可通过 `--model-dir`（可重复传参或用 `;` 分隔）、`C4_MODEL_DIR`、`HF_HOME`
或默认的 `./models` 指定平铺权重目录或 `HF_HOME` 风格缓存目录。目录需包含：

* `t2s_model.safetensors`
* `s2a_model.pt`（FP32）或 `s2a_model.safetensors`（打包 W8 权重，同时存在时优先）
* `bigvgan_generator.pt` 和 `bigvgan_config.json`（嵌套官方目录也可放同级 `config.json`）
* `model.safetensors` 和 `w2v_config.json`（嵌套官方目录也可放同级 `config.json`）
* `wav2vec2bert_stats.pt`
* `campplus_cn_common.bin`
* `tokenizer.json`

如需生成体积更小、速度更快的 W8 打包权重（T2S/S2A 稠密线性层与 WaveNet 卷积转为分组 int8，BigVGAN 与 embedding 保留 FP32），可在 Python 中离线运行一次：

```bash
python tools/pack_w8a8.py models/fp32 models/w8a8
```

加载打包目录时会自动启用 W8A8/W8A32 GPU kernel，不需要额外的命令行参数。

### 快速上手

查看可见的 GPU 适配器：

```bash
confucius4-tts devices
```

使用参考音频合成语音：

```bash
confucius4-tts synthesize \
  --model-dir ./models/fp32 \
  --lang en \
  --prompt-wav ./reference.wav \
  --text "Hello, this is a test." \
  --output ./out.wav \
  --verbose
```

也可以不加载 GPU 预览文本正则结果，或直接用 BigVGAN 将原始小端 f32 mel（`(n_mels, frames)`）合成为波形：

```bash
confucius4-tts normalize --lang en --text "In 2026, it costs $12.50."
confucius4-tts vocode --model-dir ./models/fp32 --mel ./mel.bin --frames 200 --bins 80 --device cpu --output ./voc.wav
```

加上 `--verbose` 后，`synthesize` 会把每段文本、模型加载耗时、各阶段耗时
（`prompt`、`t2s`、`s2a`、`vocoder`、语义码数量）以及 RTF 输出到 **stderr**。

### 参数

`synthesize` 子命令：

| 参数 | 说明 |
|---|---|
| `--text <str>` | 输入文本（必需） |
| `--lang <code>` | 语言代码，如 `en`、`zh`、`ja`（必需） |
| `--prompt-wav <wav>` | 用于提取提示音特征的参考 WAV（必需） |
| `--output <file>` | 输出 WAV 路径（必需） |
| `--model-dir <dir>` | 权重根目录，可重复或用 `;` 分隔；默认依次读 `C4_MODEL_DIR` / `HF_HOME` / `./models` |
| `--device <name>` | `vulkan`（默认独显 Vulkan GPU）或适配器名子串（如 `NVIDIA`、`AMD`）；必须有 GPU |
| `--raw` | 跳过文本正则，但保留参考实现的分段逻辑 |
| `--single-segment` | 跳过分段与标点处理，作为单段原样合成 |
| `--max-text-tokens-per-segment <n>` | 分段阈值（中文按字符、其它按 token），默认 `80` |
| `--cross-fade-duration <f>` | 段间淡出、静音与淡入总时长（秒），默认 `0.3` |
| `--diffusion-steps <n>` | 流匹配 Euler 步数，默认 `25` |
| `--cfg-strength <f>` | Classifier-free guidance 强度，默认 `0.7` |
| `--greedy` | 使用确定性 greedy 解码（CUDA 对齐路径），替代默认采样 beam search |
| `--seed <n>` | T2S 采样与 S2A 高斯噪声种子，默认 `0`（与 PyTorch RNG 不同） |
| `--num-beams <n>` | 采样 beam 数（`1` 为单 beam 采样），默认 `3` |
| `--temperature <f>` | 采样温度（`> 0`），默认 `0.8` |
| `--top-k <n>` | Top-k 过滤阈值（`>= 1`），默认 `30` |
| `--top-p <f>` | Nucleus top-p，范围 `(0, 1]`，默认 `0.8` |
| `--repetition-penalty <f>` | 重复惩罚（`> 0`），默认 `10.0` |
| `--max-length <n>` | 包含 prompt+BOS 行的最大总序列长度，默认 `1520` |
| `--length-penalty <f>` | Beam 长度惩罚，默认 `1.0` |
| `--no-early-stopping` | 关闭采样 beam search 的早停 |
| `--verbose` | 打印分段文本、加载耗时、各阶段耗时与 RTF |

### 作为库使用

命令行只是 crate 的一层薄壳。固定音色场景推荐使用 `ConfuciusTts::load_voice`，
它只编码一次提示音，在加载 T2S、S2A 和 BigVGAN 之前就释放两个提示音网络：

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

第三个参数传 `None` 可跳过文本正则。如果每次请求都会更换参考音色，可使用
`ConfuciusTts::load`（五个网络常驻，显存占用更高）；若音色集合已知，可用
`PromptGpu` 预编码后通过 `FixedVoice::from_features` 共享同一套合成权重。
模块职责、kernel 布局与 W8 细节见 [ARCHITECTURE.md](ARCHITECTURE.md)。

### 为什么选择 wgpu？

本移植不绑定 CUDA 或任何厂商运行时，而用 **wgpu** 作为 GPU 抽象层，因此同一个
Rust 二进制能跑在 NVIDIA、AMD、Intel、Apple 以及软件适配器上。在打包 W8 权重下，
T2S 采样解码与 S2A 走 A8 dp4a 风格 kernel，而 greedy 与 teacher-forced 前向走
A32（寄存器内反量化），避免激活量化引发复读循环。

和同作者的 [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu)、
[m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) 一样，DX12 被故意编译掉：
wgpu 30 默认的 `dx12` 后端会拉 `windows = 0.62`，在锁 `windows = 0.61` 的宿主里与
`gpu-allocator` 冲突。需要时把 feature 加回来即可，推理结果不变。

### 项目状态

CLI 已覆盖适配器枚举、文本正则、独立声码器和端到端零样本合成（支持 FP32 与打包 W8 权重）。

* `synthesize` **需要 GPU**（`vulkan` 或适配器名子串）；CPU 参考模块仍保留用于
  oracle 对齐和 `vocode --device cpu`，但未接入完整的 `synthesize` 命令。
* **未实现流式合成。**
* 权重只从本地磁盘读取（不含内置 Hugging Face 下载）。
* `--seed` 在本 crate 内可复现，但与 PyTorch RNG 不同，不会与 Python 输出逐样本一致。

模块边界、着色器约定及校验命令（含 CUDA oracle 与 GPU 对齐测试）见
[ARCHITECTURE.md](ARCHITECTURE.md)。

### 相关项目

* [Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) —— 官方模型与参考实现
* [Confucius4-TTS 权重](https://huggingface.co/netease-youdao/Confucius4-TTS) —— Hugging Face 官方 checkpoint
* [wgpu](https://github.com/gfx-rs/wgpu)
* [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) —— 同作者的兄弟语音移植，沿用相同的 wgpu 与构建约定
* [m5-tts-wgpu](https://github.com/eclipse005/m5-tts-wgpu) —— 同作者的兄弟语音移植，沿用相同的 wgpu 与构建约定

### 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

本仓库是**独立的 Rust 推理实现**，用于加载并运行官方发布的 Confucius4-TTS
checkpoint——不是网易有道的官方发布物，也与原作者无关。模型权重与文本正则
资源权利归各自所有者。
