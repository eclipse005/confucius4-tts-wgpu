//! Audio I/O and the two spectral front ends the pipeline needs.
//!
//! Three reference behaviours are reproduced here, each of which has a visible
//! effect on the output:
//!
//! * `read_wav` / `write_wav` match `torchaudio.load` (mono mean) and
//!   `torchaudio.save` (libsndfile float32 layout), so files are comparable.
//! * `resample` is `torchaudio.transforms.Resample` with its defaults.
//! * `mel_spectrogram` is the reference's `utils/audio_features.py`: a
//!   librosa slaney-scale filterbank, `(n_fft - hop) / 2` reflect padding, a
//!   periodic Hann window and `log(clamp(spec, 1e-5))`.
//! * `kaldi_fbank` is `torchaudio.compliance.kaldi.fbank` (16 kHz, 80 bins,
//!   dither 0) followed by the per-bin mean subtraction CAMPPlus expects.

use anyhow::{bail, Context, Result};
use std::io::Write;

/// `torchaudio.load(...)`, mono: the per-frame mean of the channels.
pub fn read_wav(path: &str) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open wav {path}"))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        bail!("{path}: zero channels");
    }
    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<f32>, _>>()
            .with_context(|| format!("read f32 samples from {path}"))?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<Vec<f32>, _>>()
            .with_context(|| format!("read i16 samples from {path}"))?,
        (hound::SampleFormat::Int, bits @ (24 | 32)) => {
            let scale = if bits == 24 { 8388608.0f32 } else { 2147483648.0 };
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<std::result::Result<Vec<f32>, _>>()
                .with_context(|| format!("read i{bits} samples from {path}"))?
        }
        (format, bits) => bail!("{path}: unsupported wav format {format:?} {bits} bit"),
    };
    if interleaved.len() % channels != 0 {
        bail!(
            "{path}: {} samples is not a multiple of {channels} channels",
            interleaved.len()
        );
    }
    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    if channels == 1 {
        mono.extend_from_slice(&interleaved);
    } else {
        let count = channels as f32;
        for frame in interleaved.chunks_exact(channels) {
            let mut sum = 0.0f32;
            for &value in frame {
                sum += value;
            }
            mono.push(sum / count);
        }
    }
    Ok((mono, spec.sample_rate))
}

/// `torchaudio.save` for a mono waveform (soundfile / libsndfile, float32).
pub fn write_wav(path: &str, samples: &[f32], sample_rate: u32) -> Result<()> {
    let frames = samples.len();
    let data_len = (frames * 4) as u32;
    let peak_len = 16u32; // version + timestamp + one (peak, position) pair
    let riff_size = 12 + 24 + 12 + 8 + peak_len + 8 + data_len;

    let mut out: Vec<u8> = Vec::with_capacity(riff_size as usize + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size - 8).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    out.extend_from_slice(&1u16.to_le_bytes()); // channels
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"fact");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(frames as u32).to_le_bytes());
    out.extend_from_slice(b"PEAK");
    out.extend_from_slice(&peak_len.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // PEAK version
    out.extend_from_slice(&unix_now().to_le_bytes());
    let mut peak = 0.0f32;
    let mut position = 0u32;
    for (index, &value) in samples.iter().enumerate() {
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
            position = index as u32;
        }
    }
    out.extend_from_slice(&peak.to_le_bytes());
    out.extend_from_slice(&position.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &value in samples {
        out.extend_from_slice(&value.to_le_bytes());
    }

    let mut file = std::fs::File::create(path).with_context(|| format!("create wav {path}"))?;
    file.write_all(&out)
        .with_context(|| format!("write wav {path}"))?;
    Ok(())
}

fn unix_now() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(0)
}

/// `torchaudio.functional.resample(from_rate, to_rate)` (default sinc kernel).
///
/// The reference calls `functional.resample` on f32 waveforms, which evaluates
/// the sinc kernel in the waveform dtype (f32 here), unlike a default
/// `transforms.Resample` whose kernel is built in f64 and then cast. Both the
/// 16 kHz prompt rate and the reference-mel rate must use the f32 kernel.
pub fn resample(x: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == 0 || to_rate == 0 || x.is_empty() {
        return Vec::new();
    }
    if from_rate == to_rate {
        return x.to_vec();
    }
    let (kernel, width, orig, new) = sinc_kernel(from_rate, to_rate);
    apply_kernel(x, &kernel, width, orig, new)
}

/// torchaudio.functional._get_sinc_resample_kernel evaluated in f32, matching
/// `torchaudio.functional.resample(waveform.dtype=torch.float32)`.
fn sinc_kernel(from_rate: u32, to_rate: u32) -> (Vec<f32>, usize, usize, usize) {
    let gcd = gcd_u32(from_rate, to_rate) as usize;
    let orig = from_rate as usize / gcd;
    let new = to_rate as usize / gcd;
    let lowpass_filter_width = 6.0f32;
    let rolloff = 0.99f64;

    let base_freq = (orig.min(new) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64 * orig as f64) / base_freq).ceil() as usize;
    let taps = 2 * width + orig;

    let scale = (base_freq / orig as f64) as f32;
    let base_freq32 = base_freq as f32;
    let mut kernel = vec![0.0f32; new * taps];
    for phase in 0..new {
        for tap in 0..taps {
            let idx = (tap as f32 - width as f32) / orig as f32;
            let mut t = (-(phase as f32) / new as f32 + idx) * base_freq32;
            t = t.clamp(-lowpass_filter_width, lowpass_filter_width);
            let window = (t * std::f32::consts::PI / lowpass_filter_width / 2.0)
                .cos()
                .powi(2);
            let t_pi = t * std::f32::consts::PI;
            let sinc = if t_pi == 0.0 { 1.0 } else { t_pi.sin() / t_pi };
            kernel[phase * taps + tap] = sinc * (window * scale);
        }
    }
    (kernel, width, orig, new)
}

fn apply_kernel(x: &[f32], kernel: &[f32], width: usize, orig: usize, new: usize) -> Vec<f32> {
    let taps = 2 * width + orig;
    let length = x.len();
    let blocks = length / orig + 1;
    let raw_len = blocks * new;
    let target_length = (((new * length) as f64 / orig as f64) as f32).ceil() as usize;
    let out_len = raw_len.min(target_length);

    let mut out = vec![0.0f32; out_len];
    use rayon::prelude::*;
    out.par_chunks_mut(new).enumerate().for_each(|(block, chunk)| {
        let base = block * orig;
        let mut frame = vec![0.0f32; taps];
        for (tap, slot) in frame.iter_mut().enumerate() {
            let pos = base as isize + tap as isize - width as isize;
            *slot = if pos >= 0 && (pos as usize) < length {
                x[pos as usize]
            } else {
                0.0
            };
        }
        for (phase, slot) in chunk.iter_mut().enumerate() {
            let offset = phase * taps;
            let mut acc = 0.0f32;
            for tap in 0..taps {
                // Match the single rounding of the reference convolution's FMA.
                acc = kernel[offset + tap].mul_add(frame[tap], acc);
            }
            *slot = acc;
        }
    });
    out
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

// ---------------------------------------------------------------- spectrum

/// `torch.hann_window(n)` (periodic, not symmetric).
pub fn hann_window(n: usize) -> Vec<f32> {
    let step = 2.0 * std::f64::consts::PI / n as f64;
    (0..n)
        .map(|i| (0.5 - 0.5 * (step * i as f64).cos()) as f32)
        .collect()
}

/// `torch.nn.functional.pad(x, (p, p), mode="reflect")` for a 1-D signal.
pub fn reflect_pad(x: &[f32], pad: usize) -> Result<Vec<f32>> {
    if pad == 0 {
        return Ok(x.to_vec());
    }
    if x.len() <= pad {
        bail!("reflect_pad: signal {} too short for pad {pad}", x.len());
    }
    let mut out = Vec::with_capacity(x.len() + 2 * pad);
    for i in 0..pad {
        out.push(x[pad - i]);
    }
    out.extend_from_slice(x);
    for i in 0..pad {
        out.push(x[x.len() - 2 - i]);
    }
    Ok(out)
}

/// librosa's `htk=False` mel scale (the "slaney" scale: linear below 1 kHz,
/// logarithmic above), which `librosa.filters.mel` uses by default.
fn slaney_hz_to_mel(f: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if f < MIN_LOG_HZ {
        3.0 * f / 200.0
    } else {
        MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() * (27.0 / 6.4f64.ln())
    }
}

fn slaney_mel_to_hz(m: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if m < MIN_LOG_MEL {
        200.0 * m / 3.0
    } else {
        MIN_LOG_HZ * ((m - MIN_LOG_MEL) * 6.4f64.ln() / 27.0).exp()
    }
}

/// librosa `mel_frequencies(n_mels + 2, fmin, fmax)` with `norm="slaney"`,
/// then a triangular filterbank normalised by twice the band width.
pub fn librosa_mel_basis(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: Option<f32>,
) -> Vec<f32> {
    let sr = sample_rate as f64;
    let fmax = fmax.unwrap_or((sample_rate / 2) as f32) as f64;
    let mel_min = slaney_hz_to_mel(fmin as f64);
    let mel_max = slaney_hz_to_mel(fmax);
    let points: Vec<f64> = (0..n_mels + 2)
        .map(|i| slaney_mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let bins = 1 + n_fft / 2;
    let freqs: Vec<f64> = (0..bins)
        .map(|i| sr / 2.0 * i as f64 / (bins - 1) as f64)
        .collect();
    let mut basis = vec![0.0f32; n_mels * bins];
    for m in 0..n_mels {
        let lower = points[m];
        let center = points[m + 1];
        let upper = points[m + 2];
        let enorm = 2.0 / (upper - lower);
        for (k, &f) in freqs.iter().enumerate() {
            let up = (f - lower) / (center - lower);
            let down = (upper - f) / (upper - center);
            let value = up.min(down).max(0.0);
            basis[m * bins + k] = (value * enorm) as f32;
        }
    }
    basis
}

/// The reference's `mel_spectrogram`: `(n_mels, frames)` of `log(clamp(mel, 1e-5))`.
pub fn mel_spectrogram(
    audio: &[f32],
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    n_mels: usize,
    fmin: f32,
    fmax: Option<f32>,
) -> Result<(Vec<f32>, usize)> {
    if win_length != n_fft {
        bail!("mel_spectrogram: win_length {} != n_fft {n_fft}", win_length);
    }
    let pad = (n_fft - hop_length) / 2;
    let padded = reflect_pad(audio, pad)?;
    if padded.len() < n_fft {
        bail!(
            "mel_spectrogram: {} samples is shorter than n_fft {n_fft}",
            audio.len()
        );
    }
    let frames = 1 + (padded.len() - n_fft) / hop_length;
    let window = hann_window(win_length);
    let bins = n_fft / 2 + 1;

    use rayon::prelude::*;
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut spec = vec![0.0f32; frames * bins];
    spec.par_chunks_mut(bins).enumerate().for_each(|(frame, out)| {
        let mut buffer = vec![rustfft::num_complex::Complex::new(0.0, 0.0); n_fft];
        let start = frame * hop_length;
        for (slot, (sample, &w)) in buffer
            .iter_mut()
            .zip(padded[start..start + n_fft].iter().zip(&window))
        {
            *slot = rustfft::num_complex::Complex::new(sample * w, 0.0);
        }
        fft.process(&mut buffer);
        for (bin, slot) in out.iter_mut().enumerate() {
            let z = buffer[bin];
            // torch: sqrt(re^2 + im^2 + 1e-9)
            *slot = (z.re * z.re + z.im * z.im + 1e-9).sqrt();
        }
    });

    let basis = librosa_mel_basis(sample_rate, n_fft, n_mels, fmin, fmax);
    let mut mel = vec![0.0f32; frames * n_mels];
    mel.par_chunks_mut(frames).enumerate().for_each(|(m, row)| {
        let basis_row = &basis[m * bins..(m + 1) * bins];
        for frame in 0..frames {
            let spec_row = &spec[frame * bins..(frame + 1) * bins];
            let mut acc = 0.0f32;
            for bin in 0..bins {
                acc += basis_row[bin] * spec_row[bin];
            }
            row[frame] = acc.max(1e-5).ln();
        }
    });
    Ok((mel, frames))
}

// ------------------------------------------------------------- kaldi fbank

const SAMPLE_FREQUENCY: f64 = 16000.0;
const FRAME_LENGTH_MS: f64 = 25.0;
const FRAME_SHIFT_MS: f64 = 10.0;
const NUM_MEL_BINS: usize = 80;
const LOW_FREQ: f64 = 20.0;
const HIGH_FREQ: f64 = 0.0; // <= 0 means "nyquist + this"
const PREEMPHASIS: f32 = 0.97;
const MILLISECONDS_TO_SECONDS: f64 = 0.001;

#[inline]
fn window_shift() -> usize {
    (SAMPLE_FREQUENCY * FRAME_SHIFT_MS * MILLISECONDS_TO_SECONDS) as usize
}

#[inline]
fn window_size() -> usize {
    (SAMPLE_FREQUENCY * FRAME_LENGTH_MS * MILLISECONDS_TO_SECONDS) as usize
}

#[inline]
fn padded_window_size() -> usize {
    next_power_of_two(window_size())
}

fn next_power_of_two(x: usize) -> usize {
    if x == 0 {
        1
    } else {
        1usize << (usize::BITS - (x - 1).leading_zeros())
    }
}

fn mel_scale_scalar(freq: f64) -> f64 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

/// `torchaudio.compliance.kaldi._feature_window_function` for `"povey"`:
/// a symmetric Hann window raised to 0.85, built in f32.
pub fn povey_window(size: usize) -> Vec<f32> {
    let step = 2.0 * std::f32::consts::PI / (size as f32 - 1.0);
    (0..size)
        .map(|n| {
            let hann = 0.5f32 - 0.5f32 * (step * n as f32).cos();
            hann.powf(0.85)
        })
        .collect()
}

/// `kaldi.get_mel_banks(...)` with fbank's zero nyquist column appended:
/// a `NUM_MEL_BINS x (padded/2 + 1)` row-major matrix.
pub fn kaldi_mel_filterbank() -> Vec<f32> {
    let padded = padded_window_size();
    let num_fft_bins = padded / 2;
    let nyquist = 0.5 * SAMPLE_FREQUENCY;
    let high_freq = if HIGH_FREQ <= 0.0 {
        HIGH_FREQ + nyquist
    } else {
        HIGH_FREQ
    };
    let fft_bin_width = SAMPLE_FREQUENCY / padded as f64;
    let mel_low = mel_scale_scalar(LOW_FREQ);
    let mel_high = mel_scale_scalar(high_freq);
    let mel_freq_delta = (mel_high - mel_low) / (NUM_MEL_BINS as f64 + 1.0);

    let mel_low32 = mel_low as f32;
    let delta32 = mel_freq_delta as f32;
    let freq32 = fft_bin_width as f32;
    let mut bins = vec![0.0f32; NUM_MEL_BINS * (num_fft_bins + 1)];
    for bin in 0..NUM_MEL_BINS {
        let b = bin as f32;
        let left = mel_low32 + b * delta32;
        let center = mel_low32 + (b + 1.0) * delta32;
        let right = mel_low32 + (b + 2.0) * delta32;
        for i in 0..num_fft_bins {
            let mel = 1127.0f32 * (1.0 + (freq32 * i as f32) / 700.0).ln();
            let up = (mel - left) / (center - left);
            let down = (right - mel) / (right - center);
            bins[bin * (num_fft_bins + 1) + i] = up.min(down).max(0.0);
        }
    }
    bins
}

/// `1 + (num_samples - window_size) / window_shift`, zero when too short.
pub fn num_frames(num_samples: usize) -> usize {
    let size = window_size();
    if num_samples < size {
        0
    } else {
        1 + (num_samples - size) / window_shift()
    }
}

/// The DC-removed, pre-emphasised, windowed frames, zero padded to the FFT size.
fn fft_input(wav: &[f32]) -> (Vec<f32>, usize) {
    let size = window_size();
    let shift = window_shift();
    let padded = padded_window_size();
    let window = povey_window(size);
    let frames = num_frames(wav.len());
    let mut out = vec![0.0f32; frames * padded];
    let mut row = vec![0.0f32; size];
    for frame in 0..frames {
        let start = frame * shift;
        let slice = &wav[start..start + size];
        let mut sum = 0.0f32;
        for &value in slice {
            sum += value;
        }
        let mean = sum / size as f32;
        for (dst, &value) in row.iter_mut().zip(slice) {
            *dst = value - mean;
        }
        // preemphasis: x[j] -= 0.97 * x[max(0, j-1)], first sample replicated.
        let mut previous = row[0];
        row[0] -= PREEMPHASIS * previous;
        for value in row[1..size].iter_mut() {
            let current = *value;
            *value = current - PREEMPHASIS * previous;
            previous = current;
        }
        let dst = &mut out[frame * padded..frame * padded + size];
        for (d, (r, w)) in dst.iter_mut().zip(row.iter().zip(&window)) {
            *d = r * w;
        }
    }
    (out, frames)
}

/// The complete Kaldi fbank front end CAMPPlus sees: `(frames, 80)` with the
/// per-bin mean removed (`feat - feat.mean(dim=0, keepdim=True)`).
pub fn kaldi_fbank_16k(wav_16k: &[f32]) -> Vec<f32> {
    let (frames, n_frames) = fft_input(wav_16k);
    if n_frames == 0 {
        return Vec::new();
    }
    let padded = padded_window_size();
    let bins = padded / 2 + 1;
    let mel = kaldi_mel_filterbank();
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(padded);
    let mut buffer: Vec<rustfft::num_complex::Complex<f32>> =
        vec![rustfft::num_complex::Complex::new(0.0, 0.0); padded];
    let mut out = vec![0.0f32; n_frames * NUM_MEL_BINS];
    for frame in 0..n_frames {
        for (slot, &value) in buffer.iter_mut().zip(&frames[frame * padded..]) {
            *slot = rustfft::num_complex::Complex::new(value, 0.0);
        }
        fft.process(&mut buffer);
        let mut power = vec![0.0f32; bins];
        for bin in 0..bins {
            let z = buffer[bin];
            let magnitude = z.re.hypot(z.im);
            power[bin] = magnitude * magnitude;
        }
        for m in 0..NUM_MEL_BINS {
            let weights = &mel[m * bins..m * bins + bins];
            let mut acc = 0.0f32;
            for (&p, &w) in power.iter().zip(weights) {
                acc += p * w;
            }
            out[frame * NUM_MEL_BINS + m] = acc.max(f32::EPSILON).ln();
        }
    }
    // feat - feat.mean(dim=0, keepdim=True)
    let count = n_frames as f32;
    for m in 0..NUM_MEL_BINS {
        let mut sum = 0.0f32;
        for frame in 0..n_frames {
            sum += out[frame * NUM_MEL_BINS + m];
        }
        let mean = sum / count;
        for frame in 0..n_frames {
            out[frame * NUM_MEL_BINS + m] -= mean;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_is_periodic() {
        let w = hann_window(4);
        assert!((w[0]).abs() < 1e-7);
        assert!((w[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn reflect_pad_matches_torch() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(reflect_pad(&x, 2).unwrap(), [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
    }

    #[test]
    fn w2v_feature_mask_even_frames_all_valid() {
        // 10 frames exactly: 400 + 9 * 160 samples.
        let wav: Vec<f32> = (0..1840).map(|i| (i as f32 * 0.01).sin() * 0.1).collect();
        let (features, mask, pairs) = w2v_bert_features_with_mask(&wav);
        assert_eq!(pairs, 5);
        assert_eq!(features.len(), pairs * 160);
        assert_eq!(mask, vec![1u32; pairs]);
    }

    #[test]
    fn w2v_feature_mask_odd_frames_pads_last_pair() {
        // 11 frames: `SeamlessM4TFeatureExtractor` pads to a multiple of the
        // stride (2) with `padding_value` after per-bin normalization, so the
        // final pair (whose second frame is the pad) is masked out.
        let wav: Vec<f32> = (0..2000).map(|i| (i as f32 * 0.01).sin() * 0.1).collect();
        let (features, mask, pairs) = w2v_bert_features_with_mask(&wav);
        assert_eq!(pairs, 6);
        assert_eq!(features.len(), pairs * 160);
        assert_eq!(mask, vec![1, 1, 1, 1, 1, 0]);
        let last = &features[(pairs - 1) * 160..pairs * 160];
        assert!(
            last[W2V_MEL_BINS..].iter().all(|&v| v == W2V_FEATURE_PADDING_VALUE),
            "padded second half of the final pair must be the padding value"
        );
    }
}

// ------------------------------------------------------- Wav2Vec2-BERT front

/// Frame geometry of `SeamlessM4TFeatureExtractor` (400/160, 512-point FFT).
pub const W2V_FRAME_LENGTH: usize = 400;
pub const W2V_HOP_LENGTH: usize = 160;
pub const W2V_FFT_LENGTH: usize = 512;
pub const W2V_MEL_BINS: usize = 80;
pub const W2V_MEL_FLOOR: f32 = 1.192092955078125e-07; // 2^-23

/// The `spectrogram()` mel filters: 257 frequency bins x 80 filters, kaldi mel
/// scale, triangles evaluated in mel space, no area normalisation.
pub fn w2v_mel_filterbank() -> Vec<f32> {
    let bins = W2V_FFT_LENGTH / 2 + 1; // 257
    let bin_width = 16000.0 / ((bins - 1) * 2) as f64; // 31.25 Hz
    let hz_to_mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let mel_min = hz_to_mel(20.0);
    let mel_max = hz_to_mel(8000.0);
    let points: Vec<f64> = (0..W2V_MEL_BINS + 2)
        .map(|i| mel_min + (mel_max - mel_min) * i as f64 / (W2V_MEL_BINS + 1) as f64)
        .collect();
    let fft_mels: Vec<f64> = (0..bins).map(|k| hz_to_mel(bin_width * k as f64)).collect();
    let mut filters = vec![0.0f32; W2V_MEL_BINS * bins];
    for m in 0..W2V_MEL_BINS {
        let left = points[m];
        let center = points[m + 1];
        let right = points[m + 2];
        for (k, &f) in fft_mels.iter().enumerate() {
            let down = (f - left) / (center - left);
            let up = (right - f) / (right - center);
            filters[m * bins + k] = down.min(up).max(0.0) as f32;
        }
    }
    filters
}

/// Symmetric Hann raised to 0.85, in f64 (`window_function(400, "povey",
/// periodic=False)`).
fn povey_window_f64(size: usize) -> Vec<f64> {
    let step = 2.0 * std::f64::consts::PI / (size as f64 - 1.0);
    (0..size)
        .map(|n| (0.5 - 0.5 * (step * n as f64).cos()).powf(0.85))
        .collect()
}

/// `padding_value` of the pretrained `facebook/w2v-bert-2.0`
/// `SeamlessM4TFeatureExtractor` (`preprocessor_config.json`), applied after
/// per-mel-bin normalization when an odd frame count is padded to a multiple of
/// two.
pub const W2V_FEATURE_PADDING_VALUE: f32 = 1.0;

/// `SeamlessM4TFeatureExtractor`: `(pairs, 160)` log-mel features, pair-stacked
/// and normalised per mel bin exactly as the reference's processor produces.
///
/// Returns the features and the number of pairs (== frames / 2). An odd final
/// frame is dropped; use [`w2v_bert_features_with_mask`] for the reference
/// padding and attention mask.
pub fn w2v_bert_features(wav_16k: &[f32]) -> (Vec<f32>, usize) {
    let (features, _mask, pairs) = w2v_bert_features_with_mask(wav_16k);
    (features, pairs)
}

/// `SeamlessM4TFeatureExtractor` with its attention mask.
///
/// Normalization happens over the real frames only, then odd frame counts are
/// right-padded with [`W2V_FEATURE_PADDING_VALUE`] to a multiple of two before
/// pair stacking. The mask selects the second frame of each pair, so for odd
/// frame counts its final pair is masked out (0), matching the processor.
///
/// Returns `(features, mask, pairs)`.
pub fn w2v_bert_features_with_mask(wav_16k: &[f32]) -> (Vec<f32>, Vec<u32>, usize) {
    let frames = if wav_16k.len() < W2V_FRAME_LENGTH {
        0
    } else {
        1 + (wav_16k.len() - W2V_FRAME_LENGTH) / W2V_HOP_LENGTH
    };
    if frames < 2 {
        return (Vec::new(), Vec::new(), 0);
    }
    let padded_frames = frames + (frames % 2);
    let pairs = padded_frames / 2;
    let window = povey_window_f64(W2V_FRAME_LENGTH);
    let filters = w2v_mel_filterbank();
    let bins = W2V_FFT_LENGTH / 2 + 1;

    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(W2V_FFT_LENGTH);
    let mut buffer = vec![rustfft::num_complex::Complex::new(0.0, 0.0); W2V_FFT_LENGTH];
    // (W2V_MEL_BINS, frames) in f32, like the reference's log-mel output.
    let mut mel = vec![0.0f32; W2V_MEL_BINS * frames];
    for frame in 0..frames {
        let start = frame * W2V_HOP_LENGTH;
        for i in 0..W2V_FRAME_LENGTH {
            // Kaldi compliance: 16-bit scaling, then the f64 spectrogram buffer.
            buffer[i] = rustfft::num_complex::Complex::new(
                (wav_16k[start + i] * 32768.0) as f64,
                0.0,
            );
        }
        for slot in buffer.iter_mut().skip(W2V_FRAME_LENGTH) {
            *slot = rustfft::num_complex::Complex::new(0.0, 0.0);
        }
        let mut mean = 0.0f64;
        for slot in &buffer[..W2V_FRAME_LENGTH] {
            mean += slot.re;
        }
        mean /= W2V_FRAME_LENGTH as f64;
        for slot in buffer[..W2V_FRAME_LENGTH].iter_mut() {
            slot.re -= mean;
        }
        // preemphasis: buffer[1:] -= 0.97 * buffer[:-1]; buffer[0] *= 0.03
        for i in (1..W2V_FRAME_LENGTH).rev() {
            buffer[i].re -= 0.97 * buffer[i - 1].re;
        }
        buffer[0].re *= 0.03;
        for (slot, &w) in buffer[..W2V_FRAME_LENGTH].iter_mut().zip(&window) {
            slot.re *= w;
        }
        fft.process(&mut buffer);
        let mut power = vec![0.0f64; bins];
        for bin in 0..bins {
            let z = buffer[bin];
            power[bin] = z.re * z.re + z.im * z.im;
        }
        for m in 0..W2V_MEL_BINS {
            let weights = &filters[m * bins..m * bins + bins];
            let mut acc = 0.0f64;
            for (&p, &w) in power.iter().zip(weights) {
                acc += p * w as f64;
            }
            let floored = acc.max(W2V_MEL_FLOOR as f64);
            mel[m * frames + frame] = floored.ln() as f32;
        }
    }

    // `(x - x.mean(0)) / sqrt(x.var(0, ddof=1) + 1e-7)`, over real frames only.
    for m in 0..W2V_MEL_BINS {
        let row = &mut mel[m * frames..(m + 1) * frames];
        let mut mean = 0.0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean /= frames as f32;
        let mut var = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        var /= (frames - 1) as f32;
        let inv = 1.0 / (var + 1e-7).sqrt();
        for v in row.iter_mut() {
            *v = (*v - mean) * inv;
        }
    }

    let mut features = vec![0.0f32; pairs * W2V_MEL_BINS * 2];
    for pair in 0..pairs {
        let dst = &mut features[pair * W2V_MEL_BINS * 2..(pair + 1) * W2V_MEL_BINS * 2];
        let first = pair * 2;
        let second = first + 1;
        for m in 0..W2V_MEL_BINS {
            dst[m] = mel[m * frames + first];
            dst[W2V_MEL_BINS + m] = if second < frames {
                mel[m * frames + second]
            } else {
                W2V_FEATURE_PADDING_VALUE
            };
        }
    }
    let mut mask = vec![1u32; pairs];
    if frames % 2 == 1 {
        mask[pairs - 1] = 0;
    }
    (features, mask, pairs)
}
