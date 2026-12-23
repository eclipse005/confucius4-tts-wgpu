//! Reference-compatible sampling and beam-search primitives for T2S.
//!
//! The reference passes `do_sample=True, num_beams=3, temperature=0.8,
//! top_k=30, top_p=0.8, repetition_penalty=10.0, early_stopping=True,
//! max_length=1520` to HuggingFace `GenerationMixin.generate` (transformers
//! 4.52.4).  This module mirrors the host-side parts of that implementation:
//!
//! * `GenerationConfig.get_generation_mode` -> `SAMPLE` for one beam and
//!   `BEAM_SAMPLE` for more than one beam, both with `do_sample=True`.
//! * `_sample` applies processors to raw logits, softmaxes, then draws one
//!   token with `torch.multinomial`.
//! * `_beam_search` first converts logits to `log_softmax`, applies the same
//!   processors to those log-probabilities, adds the running beam score,
//!   and draws `2 * num_beams` flat candidates without replacement using
//!   `torch.multinomial(..., replacement=False)`.
//! * Processor order is repetition penalty, temperature, top-k, top-p.  In
//!   beam mode top-k/top-p keep at least `len(eos) + 1 == 2` tokens; in
//!   single-beam sampling they keep at least one.
//! * Beam ancestry, finalisation (first `num_beams` sampled candidates in
//!   sampling order are eligible, matching `top_num_beam_mask`), early
//!   stopping and length-normalised beam scores follow `_beam_search` and
//!   `_update_finished_beams`.
//!
//! The random number generator is local SplitMix64, not PyTorch's CUDA RNG;
//! a seed makes Rust runs reproducible, not bit-identical to Python.

use anyhow::{bail, Result};

pub const REFERENCE_MAX_LENGTH: usize = 1520;
pub const REFERENCE_NUM_BEAMS: usize = 3;
pub const REFERENCE_TEMPERATURE: f32 = 0.8;
pub const REFERENCE_TOP_K: usize = 30;
pub const REFERENCE_TOP_P: f32 = 0.8;
pub const REFERENCE_REPETITION_PENALTY: f32 = 10.0;
pub const REFERENCE_LENGTH_PENALTY: f32 = 1.0;
pub const REFERENCE_EARLY_STOPPING: bool = true;

/// Same absolute capacity as [`crate::t2s_gpu::MAX_SEQ`].
pub const MAX_DECODE_LENGTH: usize = 2048;
/// Keeps temporary per-beam KV allocations within an 8 GB VRAM budget.
pub const MAX_BEAMS: usize = 4;

pub const NEGATIVE_SCORE: f32 = -1.0e9;
const FILTER_VALUE: f32 = f32::NEG_INFINITY;

/// Decoding parameters exposed through the pipeline and CLI.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeOptions {
    pub max_length: usize,
    pub num_beams: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub length_penalty: f32,
    pub early_stopping: bool,
    /// Seed for this crate's T2S sampling RNG (not PyTorch's RNG).
    pub seed: u64,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_length: REFERENCE_MAX_LENGTH,
            num_beams: REFERENCE_NUM_BEAMS,
            temperature: REFERENCE_TEMPERATURE,
            top_k: REFERENCE_TOP_K,
            top_p: REFERENCE_TOP_P,
            repetition_penalty: REFERENCE_REPETITION_PENALTY,
            length_penalty: REFERENCE_LENGTH_PENALTY,
            early_stopping: REFERENCE_EARLY_STOPPING,
            seed: 0,
        }
    }
}

impl DecodeOptions {
    pub fn validate(&self) -> Result<()> {
        if self.num_beams == 0 || self.num_beams > MAX_BEAMS {
            bail!(
                "decode: num_beams must be in 1..={MAX_BEAMS}, got {}",
                self.num_beams
            );
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            bail!(
                "decode: temperature must be a finite value > 0, got {}",
                self.temperature
            );
        }
        if self.top_k == 0 {
            bail!("decode: top_k must be >= 1, got 0");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            bail!("decode: top_p must be in (0, 1], got {}", self.top_p);
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            bail!(
                "decode: repetition_penalty must be a finite value > 0, got {}",
                self.repetition_penalty
            );
        }
        if !self.length_penalty.is_finite() {
            bail!(
                "decode: length_penalty must be finite, got {}",
                self.length_penalty
            );
        }
        if self.max_length == 0 || self.max_length > MAX_DECODE_LENGTH {
            bail!(
                "decode: max_length {} is outside 1..={MAX_DECODE_LENGTH}",
                self.max_length
            );
        }
        Ok(())
    }

    pub fn validate_for_prompt(&self, start_rows: usize, capacity: usize) -> Result<()> {
        self.validate()?;
        if self.max_length <= start_rows {
            bail!(
                "decode: max_length {} must exceed the {} prompt+BOS rows",
                self.max_length,
                start_rows
            );
        }
        if self.max_length > capacity {
            bail!(
                "decode: max_length {} exceeds sequence capacity {capacity}",
                self.max_length
            );
        }
        Ok(())
    }

    pub(crate) fn min_tokens_to_keep(&self) -> usize {
        if self.num_beams > 1 {
            2
        } else {
            1
        }
    }

    pub(crate) fn beams_to_keep(&self) -> usize {
        // max(2, 1 + n_eos_tokens) * num_beams with one EOS token.
        (2 * self.num_beams).max(2)
    }
}

/// Small deterministic SplitMix64 stream for reproducible host-side sampling.
#[derive(Clone, Debug)]
pub struct DecodeRng {
    state: u64,
}

impl DecodeRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
}

/// Numerically stable `log_softmax` in f32, matching the reference's input
/// to all beam logits processors.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    let log_sum = max + sum.ln();
    logits.iter().map(|&v| v - log_sum).collect()
}

/// Softmax in f32.  Kept separate from log-softmax because `_sample` applies
/// its logits processors to raw logits and only then softmaxes.
pub fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Masked entries are exactly -inf, whose exp is exact +0.0. Skipping them
    // leaves the sum bits unchanged (adding +0.0 to a non-negative sum is a
    // no-op) and avoids an exp per masked vocabulary entry.
    let mut out: Vec<f32> = scores
        .iter()
        .map(|&v| {
            if v == f32::NEG_INFINITY {
                0.0
            } else {
                (v - max).exp()
            }
        })
        .collect();
    let sum: f32 = scores
        .iter()
        .zip(&out)
        .filter(|(&v, _)| v != f32::NEG_INFINITY)
        .map(|(_, &e)| e)
        .sum();
    if sum > 0.0 && sum.is_finite() {
        for v in &mut out {
            *v /= sum;
        }
    }
    out
}

/// `RepetitionPenaltyLogitsProcessor` after `log_softmax` in beam mode or on
/// raw logits in sample mode.  Duplicate history IDs only penalise once, as
/// in the reference scatter/gather implementation.
pub fn apply_repetition_penalty(scores: &mut [f32], history: &[u32], penalty: f32) {
    if penalty == 1.0 || history.is_empty() {
        return;
    }
    // Each unique history id is penalised once; a small sorted list avoids
    // zeroing a full-vocabulary bitmap on every decode step.
    let mut ids: Vec<u32> = history
        .iter()
        .copied()
        .filter(|&id| (id as usize) < scores.len())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        let idx = id as usize;
        let s = scores[idx];
        scores[idx] = if s < 0.0 { s * penalty } else { s / penalty };
    }
}

pub fn apply_temperature(scores: &mut [f32], temperature: f32) {
    if temperature == 1.0 {
        return;
    }
    for s in scores.iter_mut() {
        *s /= temperature;
    }
}

/// `TopKLogitsWarper`: masks scores strictly below the k-th largest score.
/// Ties at the threshold stay, and the effective k is at least
/// `min_tokens_to_keep`.
pub fn apply_top_k(scores: &mut [f32], top_k: usize, min_tokens_to_keep: usize) {
    let k = top_k.max(min_tokens_to_keep).min(scores.len());
    if k == 0 || k >= scores.len() {
        return;
    }
    let mut ord = scores.to_vec();
    ord.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = ord[k - 1];
    for s in scores.iter_mut() {
        if *s < threshold {
            *s = FILTER_VALUE;
        }
    }
}

/// `TopPLogitsWarper` as written in transformers 4.52.4: sort ascending,
/// softmax and cumsum, remove entries with `cumsum <= 1 - top_p`, then force
/// the highest `min_tokens_to_keep` entries to stay.
pub fn apply_top_p(scores: &mut [f32], top_p: f32, min_tokens_to_keep: usize) {
    if top_p >= 1.0 || scores.is_empty() {
        return;
    }
    let n = scores.len();
    let keep = min_tokens_to_keep.min(n);
    // Top-k masks rejected logits to -inf. Those entries contribute exact
    // zeros to the exp sum and cumulative mass, and are always removed (or
    // already -inf when kept), so only the finite tail needs sorting.
    if scores
        .iter()
        .any(|&s| !s.is_finite() && s != f32::NEG_INFINITY)
    {
        apply_top_p_full(scores, top_p, min_tokens_to_keep);
        return;
    }
    let mut order: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| if s.is_finite() { Some(i) } else { None })
        .collect();
    if order.is_empty() {
        return;
    }
    let m = order.len();
    order.sort_unstable_by(|&a, &b| {
        scores[a]
            .total_cmp(&scores[b])
            .then_with(|| a.cmp(&b))
    });
    let max = scores[order[m - 1]];
    let mut exps = vec![0.0f32; m];
    let mut sum = 0.0f32;
    for (pos, &idx) in order.iter().enumerate() {
        let e = (scores[idx] - max).exp();
        exps[pos] = e;
        sum += e;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return;
    }
    let cutoff = 1.0f32 - top_p;
    let mut cumulative = 0.0f32;
    let floor = m.saturating_sub(keep);
    for pos in 0..m {
        cumulative += exps[pos] / sum;
        if cumulative <= cutoff && pos < floor {
            scores[order[pos]] = FILTER_VALUE;
        }
    }
}

fn apply_top_p_full(scores: &mut [f32], top_p: f32, min_tokens_to_keep: usize) {
    let n = scores.len();
    let keep = min_tokens_to_keep.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    // Ties break on the unique index, so the ordering is total and the
    // unstable sort yields the same permutation without a scratch allocation.
    order.sort_unstable_by(|&a, &b| {
        scores[a]
            .total_cmp(&scores[b])
            .then_with(|| a.cmp(&b))
    });

    let max = scores[order[n - 1]];
    let mut exps = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for (pos, &idx) in order.iter().enumerate() {
        let e = (scores[idx] - max).exp();
        exps[pos] = e;
        sum += e;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return;
    }
    let cutoff = 1.0f32 - top_p;
    let mut remove = vec![false; n];
    let mut cumulative = 0.0f32;
    for pos in 0..n {
        cumulative += exps[pos] / sum;
        remove[pos] = cumulative <= cutoff;
    }
    for pos in n.saturating_sub(keep)..n {
        remove[pos] = false;
    }
    for (pos, &idx) in order.iter().enumerate() {
        if remove[pos] {
            scores[idx] = FILTER_VALUE;
        }
    }
}

/// Apply the reference processor chain in order.  The caller chooses whether
/// `scores` starts as raw logits (`_sample`) or log-softmax log-probs
/// (`_beam_search`).
pub fn process_logits(
    scores: &mut [f32],
    history: &[u32],
    opts: &DecodeOptions,
    min_tokens_to_keep: usize,
) {
    if opts.repetition_penalty != 1.0 {
        apply_repetition_penalty(scores, history, opts.repetition_penalty);
    }
    if opts.temperature != 1.0 {
        apply_temperature(scores, opts.temperature);
    }
    if opts.top_k != 0 {
        apply_top_k(scores, opts.top_k, min_tokens_to_keep);
    }
    if opts.top_p < 1.0 {
        apply_top_p(scores, opts.top_p, min_tokens_to_keep);
    }
}

/// Draw `k` distinct indices without replacement from `probs`, returning
/// them in sampling order (the order `torch.multinomial` returns them).
pub fn sample_multinomial_without_replacement(
    probs: &[f32],
    k: usize,
    rng: &mut DecodeRng,
) -> Result<Vec<usize>> {
    if k == 0 || k > probs.len() {
        bail!(
            "decode: cannot sample {k} tokens without replacement from {}",
            probs.len()
        );
    }
    // Zero weights contribute nothing to either the sum or the cumulative
    // scan (adding 0.0 is exact), so keep only the positive entries in their
    // original index order. Masked logits make this list tiny after top-k.
    let mut positive: Vec<(usize, f64)> = probs
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            if p > 0.0 && p.is_finite() {
                Some((i, p as f64))
            } else {
                None
            }
        })
        .collect();
    if positive.is_empty() {
        bail!("decode: sampling distribution has no positive finite probability");
    }
    let mut used = vec![false; probs.len()];
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let total: f64 = positive.iter().map(|&(_, w)| w).sum();
        let chosen = if total > 0.0 {
            let target = rng.next_f64() * total;
            let mut cumulative = 0.0f64;
            let mut picked = None;
            for (pos, &(i, w)) in positive.iter().enumerate() {
                cumulative += w;
                if target < cumulative {
                    picked = Some((i, pos));
                    break;
                }
            }
            let (i, pos) = picked
                .or_else(|| positive.last().map(|&(i, _)| (i, positive.len() - 1)))
                .expect("positive total implies a positive weight");
            positive.remove(pos);
            i
        } else {
            // Only reachable when fewer than k categories have positive mass.
            // Keep sampling defined and distinct rather than panicking.
            (0..probs.len())
                .find(|&i| !used[i])
                .ok_or_else(|| anyhow::anyhow!("decode: no indices left to sample"))?
        };
        used[chosen] = true;
        out.push(chosen);
    }
    Ok(out)
}

/// One finished-beam slot in `_beam_search`'s `sequences` / `beam_scores` /
/// `is_sent_finished` arrays.  `tokens` are the generated tokens after the
/// fixed prefix (not including the placeholder prefix tokens).
#[derive(Clone, Debug, PartialEq)]
pub struct FinishedBeam {
    pub tokens: Vec<u32>,
    pub score: f32,
    pub finished: bool,
}

impl FinishedBeam {
    pub fn placeholder() -> Self {
        Self {
            tokens: Vec::new(),
            score: NEGATIVE_SCORE,
            finished: false,
        }
    }
}

/// Result of one `_beam_search` iteration, sufficient for the GPU caller to
/// reorder KV caches and continue with the next token.
#[derive(Clone, Debug)]
pub struct BeamProgress {
    /// Running beam histories after appending the selected next token.  These
    /// include the fixed `start_rows` BOS placeholders and the generated
    /// tokens, mirroring HuggingFace's `input_ids` passed to processors.
    pub histories: Vec<Vec<u32>>,
    /// The selected next token for each new running beam.
    pub tokens: Vec<u32>,
    /// Parent running-beam index for each new running beam (KV reorder map).
    pub parents: Vec<usize>,
    /// Masked cumulative scores of the new running beams, sorted descending.
    pub running_scores: Vec<f32>,
    /// Updated finished-beam slots, sorted by descending score.
    pub finished: Vec<FinishedBeam>,
    pub should_continue: bool,
    /// Sequence length after appending the selected next token.
    pub cur_len: usize,
}

/// Compute accumulated beam log-probabilities: raw logits -> log_softmax ->
/// processors -> add running beam score, flattened `[beam, vocab]`.
pub fn beam_accumulated_scores(
    logits: &[f32],
    histories: &[Vec<u32>],
    running_scores: &[f32],
    opts: &DecodeOptions,
) -> Result<(Vec<f32>, usize)> {
    opts.validate()?;
    let nb = opts.num_beams;
    if logits.len() % nb != 0 {
        bail!(
            "decode: {} logits are not divisible by num_beams {nb}",
            logits.len()
        );
    }
    let vocab = logits.len() / nb;
    if vocab == 0 {
        bail!("decode: empty vocabulary logits");
    }
    if histories.len() != nb {
        bail!(
            "decode: {} beam histories for {nb} beams",
            histories.len()
        );
    }
    if running_scores.len() != nb {
        bail!(
            "decode: {} running scores for {nb} beams",
            running_scores.len()
        );
    }
    let min_keep = opts.min_tokens_to_keep();
    let mut accumulated = Vec::with_capacity(logits.len());
    for b in 0..nb {
        let row = &logits[b * vocab..(b + 1) * vocab];
        if row.iter().any(|v| !v.is_finite()) {
            bail!("decode: beam {b} logits contain non-finite values");
        }
        if !running_scores[b].is_finite() && running_scores[b] != NEGATIVE_SCORE {
            bail!(
                "decode: beam {b} running score is non-finite ({})",
                running_scores[b]
            );
        }
        let mut lp = log_softmax(row);
        process_logits(&mut lp, &histories[b], opts, min_keep);
        for v in &mut lp {
            *v += running_scores[b];
        }
        accumulated.extend_from_slice(&lp);
    }
    Ok((accumulated, vocab))
}

fn topk_indices_desc(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

fn beam_step_from_candidates(
    accumulated: &[f32],
    vocab: usize,
    histories: &[Vec<u32>],
    running_scores: &[f32],
    finished: &[FinishedBeam],
    cur_len: usize,
    start_rows: usize,
    eos_token: u32,
    opts: &DecodeOptions,
    topk_indices: &[usize],
) -> Result<BeamProgress> {
    opts.validate()?;
    let nb = opts.num_beams;
    let k = opts.beams_to_keep();
    if topk_indices.len() != k {
        bail!(
            "decode: expected {k} sampled candidates for {nb} beams, got {}",
            topk_indices.len()
        );
    }
    if histories.len() != nb || running_scores.len() != nb || finished.len() != nb {
        bail!("decode: inconsistent beam state sizes");
    }
    if vocab == 0 || accumulated.len() != nb * vocab {
        bail!("decode: inconsistent accumulated score size");
    }
    if cur_len < start_rows {
        bail!("decode: cur_len {cur_len} is before start_rows {start_rows}");
    }
    if histories.iter().any(|h| h.len() != cur_len) {
        bail!("decode: beam history length does not match cur_len {cur_len}");
    }
    for (i, h) in histories.iter().enumerate() {
        if h.iter().any(|&t| t as usize >= vocab) {
            bail!("decode: beam {i} history contains token outside vocab {vocab}");
        }
    }

    let mut seen = vec![false; accumulated.len()];
    struct Candidate {
        parent: usize,
        token: u32,
        log_prob: f32,
        hit: bool,
        did_top: bool,
        history: Vec<u32>,
        gen_tokens: Vec<u32>,
    }
    let mut candidates = Vec::with_capacity(k);
    for (rank, &flat) in topk_indices.iter().enumerate() {
        if flat >= accumulated.len() {
            bail!(
                "decode: candidate index {flat} outside {} candidates",
                accumulated.len()
            );
        }
        if seen[flat] {
            bail!("decode: duplicate sampled candidate index {flat}");
        }
        seen[flat] = true;
        let parent = flat / vocab;
        let token = (flat % vocab) as u32;
        let log_prob = accumulated[flat];
        if !log_prob.is_finite() && log_prob != FILTER_VALUE {
            bail!("decode: candidate {flat} has non-finite score");
        }
        // EosTokenCriteria and MaxLengthCriteria are the only active criteria.
        let hit = token == eos_token || cur_len + 1 >= opts.max_length;
        let did_top = hit && rank < nb; // top_num_beam_mask
        let mut history = histories[parent].clone();
        history.push(token);
        let gen_tokens = history[start_rows..].to_vec();
        candidates.push(Candidate {
            parent,
            token,
            log_prob,
            hit,
            did_top,
            history,
            gen_tokens,
        });
    }

    // _get_running_beams_for_next_iteration: mask hit candidates by -1e9 and
    // take torch.topk(..., num_beams) in descending score order.
    let masked_running: Vec<f32> = candidates
        .iter()
        .map(|c| c.log_prob + if c.hit { NEGATIVE_SCORE } else { 0.0 })
        .collect();
    let selected = topk_indices_desc(&masked_running, nb);
    let mut new_histories = Vec::with_capacity(nb);
    let mut new_tokens = Vec::with_capacity(nb);
    let mut new_parents = Vec::with_capacity(nb);
    let mut new_running_scores = Vec::with_capacity(nb);
    for &si in &selected {
        let c = &candidates[si];
        new_histories.push(c.history.clone());
        new_tokens.push(c.token);
        new_parents.push(c.parent);
        new_running_scores.push(masked_running[si]);
    }

    // _update_finished_beams.
    let generated_len = cur_len + 1 - start_rows;
    let denom = (generated_len as f32).powf(opts.length_penalty);
    let beams_full = finished.iter().all(|f| f.finished) && opts.early_stopping;
    let mut merged: Vec<(usize, FinishedBeam)> = Vec::with_capacity(nb + k);
    for (i, old) in finished.iter().enumerate() {
        merged.push((i, old.clone()));
    }
    for (i, c) in candidates.iter().enumerate() {
        let mut score = c.log_prob / denom;
        if beams_full {
            score += NEGATIVE_SCORE;
        }
        if !c.did_top {
            score += NEGATIVE_SCORE;
        }
        merged.push((
            nb + i,
            FinishedBeam {
                tokens: c.gen_tokens.clone(),
                score,
                finished: c.did_top,
            },
        ));
    }
    merged.sort_by(|a, b| {
        b.1.score
            .total_cmp(&a.1.score)
            .then_with(|| a.0.cmp(&b.0))
    });
    merged.truncate(nb);
    let new_finished: Vec<FinishedBeam> = merged.into_iter().map(|(_, b)| b).collect();

    // _beam_search_has_unfinished_sequences (early_stopping is bool; "never"
    // is not exposed here, so the hypothetical length is always cur_len).
    let cur_len_new = cur_len + 1;
    let hypothetical_len = (cur_len_new - start_rows) as f32;
    let best_possible_running_score =
        new_running_scores[0] / hypothetical_len.powf(opts.length_penalty);
    let all_finished = new_finished.iter().all(|f| f.finished);
    let min_beam_score = new_finished
        .iter()
        .map(|f| f.score)
        .fold(f32::INFINITY, f32::min);
    let improvement_possible = new_finished.iter().any(|f| {
        let worst_finished_score = if f.finished {
            min_beam_score
        } else {
            NEGATIVE_SCORE
        };
        best_possible_running_score > worst_finished_score
    });
    let exists_open_beam = !(all_finished && opts.early_stopping);
    let valid_continuations = !candidates.iter().all(|c| c.hit);
    let should_continue = improvement_possible && exists_open_beam && valid_continuations;

    Ok(BeamProgress {
        histories: new_histories,
        tokens: new_tokens,
        parents: new_parents,
        running_scores: new_running_scores,
        finished: new_finished,
        should_continue,
        cur_len: cur_len_new,
    })
}

/// One `_beam_search` step with explicit sampled candidate indices.  Useful
/// for deterministic unit tests of scoring, ancestry, EOS finalisation and
/// stopping.
pub fn beam_search_step_with_indices(
    logits: &[f32],
    histories: &[Vec<u32>],
    running_scores: &[f32],
    finished: &[FinishedBeam],
    cur_len: usize,
    start_rows: usize,
    eos_token: u32,
    opts: &DecodeOptions,
    topk_indices: &[usize],
) -> Result<BeamProgress> {
    let (accumulated, vocab) = beam_accumulated_scores(logits, histories, running_scores, opts)?;
    beam_step_from_candidates(
        &accumulated,
        vocab,
        histories,
        running_scores,
        finished,
        cur_len,
        start_rows,
        eos_token,
        opts,
        topk_indices,
    )
}

/// One full `_beam_search` step: processors, multinomial without replacement
/// over flattened `[num_beams, vocab]` accumulated scores, beam selection,
/// EOS finalisation, length normalisation and stopping.
#[allow(clippy::too_many_arguments)]
pub fn beam_search_step(
    logits: &[f32],
    histories: &[Vec<u32>],
    running_scores: &[f32],
    finished: &[FinishedBeam],
    cur_len: usize,
    start_rows: usize,
    eos_token: u32,
    opts: &DecodeOptions,
    rng: &mut DecodeRng,
) -> Result<BeamProgress> {
    let (accumulated, vocab) = beam_accumulated_scores(logits, histories, running_scores, opts)?;
    let probs = softmax(&accumulated);
    let topk_indices =
        sample_multinomial_without_replacement(&probs, opts.beams_to_keep(), rng)?;
    beam_step_from_candidates(
        &accumulated,
        vocab,
        histories,
        running_scores,
        finished,
        cur_len,
        start_rows,
        eos_token,
        opts,
        &topk_indices,
    )
}

/// Result of one single-beam `_sample` iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleProgress {
    pub token: u32,
    pub should_continue: bool,
}

/// One `_sample` step (num_beams == 1, do_sample == true): apply processors
/// to raw logits, softmax, draw one token with multinomial, and report the
/// EOS/max_length stopping decision after appending it.
#[allow(clippy::too_many_arguments)]
pub fn sample_step(
    logits: &[f32],
    history: &[u32],
    cur_len: usize,
    start_rows: usize,
    eos_token: u32,
    opts: &DecodeOptions,
    rng: &mut DecodeRng,
) -> Result<SampleProgress> {
    opts.validate()?;
    if opts.num_beams != 1 {
        bail!(
            "decode: sample_step is for num_beams == 1, got {}",
            opts.num_beams
        );
    }
    if logits.is_empty() {
        bail!("decode: empty logits for single-beam sample");
    }
    if history.len() != cur_len {
        bail!(
            "decode: history length {} does not match cur_len {cur_len}",
            history.len()
        );
    }
    if cur_len < start_rows {
        bail!("decode: cur_len {cur_len} is before start_rows {start_rows}");
    }
    if logits.iter().any(|v| !v.is_finite()) {
        bail!("decode: single-beam logits contain non-finite values");
    }
    let mut scores = logits.to_vec();
    process_logits(&mut scores, history, opts, opts.min_tokens_to_keep());
    let probs = softmax(&scores);
    let idx = sample_multinomial_without_replacement(&probs, 1, rng)?[0];
    let token = idx as u32;
    let should_continue = token != eos_token && cur_len + 1 < opts.max_length;
    Ok(SampleProgress {
        token,
        should_continue,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, tol: f32, what: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{what}: got {a}, expected {b} (diff {})",
            (a - b).abs()
        );
    }

    fn tiny_options() -> DecodeOptions {
        DecodeOptions {
            max_length: 20,
            num_beams: 3,
            temperature: 1.0,
            top_k: 5,
            top_p: 1.0,
            repetition_penalty: 1.0,
            length_penalty: 1.0,
            early_stopping: true,
            seed: 0,
        }
    }

    #[test]
    fn reference_defaults_match_inference_and_cli() {
        let opts = DecodeOptions::default();
        assert_eq!(opts.max_length, 1520);
        assert_eq!(opts.num_beams, 3);
        assert_eq!(opts.temperature, 0.8);
        assert_eq!(opts.top_k, 30);
        assert_eq!(opts.top_p, 0.8);
        assert_eq!(opts.repetition_penalty, 10.0);
        assert!(opts.early_stopping);
        assert_eq!(opts.length_penalty, 1.0);
        opts.validate().unwrap();
    }

    #[test]
    fn decode_options_reject_invalid_parameters() {
        let mut o = DecodeOptions::default();
        o.num_beams = 0;
        assert!(o.validate().is_err());
        o.num_beams = MAX_BEAMS + 1;
        assert!(o.validate().is_err());
        o.num_beams = 3;
        o.temperature = 0.0;
        assert!(o.validate().is_err());
        o.temperature = f32::NAN;
        assert!(o.validate().is_err());
        o.temperature = 0.8;
        o.top_k = 0;
        assert!(o.validate().is_err());
        o.top_k = 30;
        o.top_p = 0.0;
        assert!(o.validate().is_err());
        o.top_p = 1.01;
        assert!(o.validate().is_err());
        o.top_p = f32::NAN;
        assert!(o.validate().is_err());
        o.top_p = 0.8;
        o.repetition_penalty = 0.0;
        assert!(o.validate().is_err());
        o.repetition_penalty = f32::INFINITY;
        assert!(o.validate().is_err());
        o.repetition_penalty = 10.0;
        o.length_penalty = f32::NAN;
        assert!(o.validate().is_err());
        o.length_penalty = 1.0;
        o.max_length = 0;
        assert!(o.validate().is_err());
        o.max_length = MAX_DECODE_LENGTH + 1;
        assert!(o.validate().is_err());
        o.max_length = 1520;
        assert!(o.validate().is_err() || o.validate_for_prompt(1530, MAX_DECODE_LENGTH).is_err());
        assert!(o.validate_for_prompt(1520, MAX_DECODE_LENGTH).is_err());
        assert!(o.validate_for_prompt(10, 100).is_err());
        assert!(o.validate_for_prompt(10, 2048).is_ok());
    }

    #[test]
    fn log_softmax_matches_reference_math() {
        let logits = [1.0f32, 2.0, 3.0];
        let lp = log_softmax(&logits);
        let max = 3.0f64;
        let sum = ((1.0f64 - max).exp() + (2.0f64 - max).exp() + (3.0f64 - max).exp()).ln();
        let logz = max + sum;
        for (i, &v) in lp.iter().enumerate() {
            assert_close(v, (logits[i] as f64 - logz) as f32, 1e-6, "log_softmax");
        }
        let probs: f32 = lp.iter().map(|v| v.exp()).sum();
        assert_close(probs, 1.0, 1e-6, "exp(log_softmax) sum");
        // logits and log-softmax are different inputs to processors.
        assert!(lp[0] < 0.0 && logits[0] > 0.0);
    }

    #[test]
    fn repetition_penalty_matches_hf_sign_and_unique_application() {
        let mut scores = vec![1.0f32, -2.0, 0.5, -0.25];
        // Duplicates in history must not compound the penalty.
        apply_repetition_penalty(&mut scores, &[0, 1, 0, 1, 3], 2.0);
        assert_close(scores[0], 0.5, 1e-6, "positive score divided");
        assert_close(scores[1], -4.0, 1e-6, "negative score multiplied");
        assert_close(scores[2], 0.5, 1e-6, "unseen token unchanged");
        assert_close(scores[3], -0.5, 1e-6, "negative fraction multiplied");
    }

    #[test]
    fn temperature_top_k_and_top_p_match_reference_behavior() {
        let mut s = [1.0f32, -2.0, 3.0];
        apply_temperature(&mut s, 0.5);
        assert_close(s[0], 2.0, 1e-6, "temp");
        assert_close(s[1], -4.0, 1e-6, "temp negative");
        assert_close(s[2], 6.0, 1e-6, "temp positive");

        // Top-k in HF masks strictly below the k-th largest score.  Ties at
        // the threshold are kept, and min_tokens_to_keep raises k.
        let mut s = [5.0f32, 4.0, 4.0, 1.0];
        apply_top_k(&mut s, 2, 1);
        assert_eq!(s, [5.0, 4.0, 4.0, f32::NEG_INFINITY]);
        let mut s = [1.0f32, 2.0, 3.0, 4.0];
        apply_top_k(&mut s, 1, 2);
        assert_eq!(s, [f32::NEG_INFINITY, f32::NEG_INFINITY, 3.0, 4.0]);

        // Top-p: probabilities [.5, .3, .15, .05].  With top_p=.79,
        // cumulative .05 and .20 are <= .21 and removed, leaving top two.
        let probs = [0.5f32, 0.3, 0.15, 0.05];
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let mut s = logits.clone();
        apply_top_p(&mut s, 0.79, 1);
        assert_eq!(s[0], logits[0]);
        assert_eq!(s[1], logits[1]);
        assert_eq!(s[2], f32::NEG_INFINITY);
        assert_eq!(s[3], f32::NEG_INFINITY);

        // min_tokens_to_keep=2 protects the top two even for a tiny top_p.
        let mut s = logits.clone();
        apply_top_p(&mut s, 0.5, 2);
        assert_eq!(s[0], logits[0]);
        assert_eq!(s[1], logits[1]);
        assert_eq!(s[2], f32::NEG_INFINITY);
        assert_eq!(s[3], f32::NEG_INFINITY);
    }

    #[test]
    fn processor_pipeline_order_is_repetition_temperature_topk_topp() {
        let opts = DecodeOptions {
            max_length: 20,
            num_beams: 3,
            temperature: 0.5,
            top_k: 2,
            top_p: 0.9,
            repetition_penalty: 2.0,
            length_penalty: 1.0,
            early_stopping: true,
            seed: 0,
        };
        let logits = [1.0f32, 2.0, -1.0, 0.5, -3.0];
        let mut got = logits.to_vec();
        process_logits(&mut got, &[0, 3, 0], &opts, opts.min_tokens_to_keep());

        let mut want = logits.to_vec();
        apply_repetition_penalty(&mut want, &[0, 3, 0], 2.0);
        apply_temperature(&mut want, 0.5);
        apply_top_k(&mut want, 2, 2);
        apply_top_p(&mut want, 0.9, 2);
        assert_eq!(got, want);
        // Effective top_k = max(2, min_keep=2) = 2: only the two highest
        // survive; top_p can only remove more, never revive masked tokens.
        assert_eq!(got.iter().filter(|v| v.is_finite()).count(), 2);
    }

    #[test]
    fn beam_step_log_softmax_cumulative_score_ancestry_and_length_norm() {
        // Small vocab: tokens 0..=3 are normal, 4 is EOS.  Constant logits
        // give every token log-prob = -ln(5) before running scores.
        let opts = tiny_options();
        let vocab = 5usize;
        let nb = opts.num_beams;
        let start_rows = 2usize;
        let cur_len = start_rows + 1; // generated_len = cur_len + 1 - start_rows = 2
        let histories = vec![vec![0, 0, 1], vec![0, 0, 2], vec![0, 0, 3]];
        let running_scores = vec![0.0f32, -1.0, -2.0];
        let finished = vec![FinishedBeam::placeholder(); nb];
        let logits = vec![0.0f32; nb * vocab];
        let lp = -(vocab as f32).ln();

        // Rank 0 is EOS from beam 0 -> eligible (rank < 3), finalised with
        // score divided by generated_len=2.  Rank 3 is EOS from beam 1 but
        // rank >= num_beams -> must NOT be finalised.
        #[allow(clippy::erasing_op)]
        let candidates: [usize; 6] = [
            0 * vocab + 4, // EOS, rank 0, did_top
            0 * vocab + 1, // normal, parent 0
            1 * vocab + 2, // normal, parent 1
            1 * vocab + 4, // EOS, rank 3, NOT did_top
            2 * vocab + 3, // normal, parent 2
            2 * vocab + 0, // normal, parent 2
        ];
        let progress = beam_search_step_with_indices(
            &logits,
            &histories,
            &running_scores,
            &finished,
            cur_len,
            start_rows,
            4,
            &opts,
            &candidates,
        )
        .unwrap();

        // Running selection masks hit candidates by -1e9 and sorts by score.
        assert_eq!(progress.parents, vec![0, 1, 2]);
        assert_eq!(progress.tokens, vec![1, 2, 3]);
        assert_eq!(
            progress.histories,
            vec![
                vec![0, 0, 1, 1],
                vec![0, 0, 2, 2],
                vec![0, 0, 3, 3]
            ]
        );
        assert_close(progress.running_scores[0], lp, 1e-6, "best running");
        assert_close(progress.running_scores[1], lp - 1.0, 1e-6, "second");
        assert_close(progress.running_scores[2], lp - 2.0, 1e-6, "third");
        assert_eq!(progress.cur_len, cur_len + 1);

        let finalized: Vec<&FinishedBeam> =
            progress.finished.iter().filter(|f| f.finished).collect();
        assert_eq!(finalized.len(), 1, "only rank < num_beams EOS finalises");
        assert_eq!(finalized[0].tokens, vec![1, 4]);
        // Length normalisation uses generated_len = cur_len + 1 - start_rows.
        assert_close(finalized[0].score, lp / 2.0, 1e-6, "length normalized");
        assert!(progress.should_continue);
    }

    #[test]
    fn beam_early_stopping_and_eos_slots() {
        let vo = tiny_options();
        let vocab = 3usize;
        let eos = 2u32;
        let start_rows = 1usize;
        let cur_len = 2usize;
        let histories = vec![vec![0, 0], vec![0, 1], vec![0, 0]];
        let logits = vec![0.0f32; vo.num_beams * vocab];
        let running_scores = vec![-0.5f32, -0.6, -0.7];
        let finished = vec![
            FinishedBeam {
                tokens: vec![1],
                score: -1.0,
                finished: true,
            },
            FinishedBeam {
                tokens: vec![0],
                score: -2.0,
                finished: true,
            },
            FinishedBeam {
                tokens: vec![1, 0],
                score: -3.0,
                finished: true,
            },
        ];
        // Six distinct non-EOS candidates: all hit=false (cur_len+1=3 < 20).
        let candidates = [0usize, 1, 3, 4, 6, 7];

        let mut early = vo.clone();
        early.early_stopping = true;
        let p = beam_search_step_with_indices(
            &logits,
            &histories,
            &running_scores,
            &finished,
            cur_len,
            start_rows,
            eos,
            &early,
            &candidates,
        )
        .unwrap();
        // All top slots were already finished and early_stopping=true:
        // exists_open_beam is false, and old finished hypotheses win.
        assert!(!p.should_continue);
        assert_eq!(p.finished, finished);
        assert!(p.finished.iter().all(|f| f.finished));

        // With early_stopping=false, the same state can keep searching.
        let mut no_early = vo.clone();
        no_early.early_stopping = false;
        let p = beam_search_step_with_indices(
            &logits,
            &histories,
            &running_scores,
            &finished,
            cur_len,
            start_rows,
            eos,
            &no_early,
            &candidates,
        )
        .unwrap();
        assert!(p.should_continue);
        assert_eq!(p.finished, finished);
    }

    #[test]
    fn beam_max_length_and_eos_stop_condition() {
        // At max_length the MaxLengthCriteria makes every candidate hit, so
        // the first num_beams candidates are finalised and search stops.
        let mut opts = tiny_options();
        opts.max_length = 3;
        let vocab = 3usize;
        let nb = opts.num_beams;
        let start_rows = 1usize;
        let cur_len = 2usize; // cur_len + 1 == max_length == 3
        let histories = vec![vec![0, 0]; nb];
        let running_scores = vec![0.0, -0.1, -0.2];
        let finished = vec![FinishedBeam::placeholder(); nb];
        let logits = vec![0.0f32; nb * vocab];
        let candidates = [0usize, 1, 3, 4, 6, 7];
        let p = beam_search_step_with_indices(
            &logits,
            &histories,
            &running_scores,
            &finished,
            cur_len,
            start_rows,
            2,
            &opts,
            &candidates,
        )
        .unwrap();
        assert!(!p.should_continue);
        assert_eq!(p.finished.iter().filter(|f| f.finished).count(), nb);
        assert_eq!(p.finished[0].tokens, vec![0, 0]); // parent0 + token0
    }

    #[test]
    fn multinomial_without_replacement_is_distinct_and_seeded() {
        let probs = [0.5f32, 0.3, 0.15, 0.05, 0.0, 0.0];
        let mut rng_a = DecodeRng::new(42);
        let picked = sample_multinomial_without_replacement(&probs, 4, &mut rng_a).unwrap();
        assert_eq!(picked.len(), 4);
        let mut sorted = picked.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
        assert!(picked.iter().all(|&i| i < 4));

        let mut rng_b = DecodeRng::new(42);
        let again = sample_multinomial_without_replacement(&probs, 4, &mut rng_b).unwrap();
        assert_eq!(picked, again, "same seed reproduces sampling");

        let mut rng = DecodeRng::new(7);
        assert!(sample_multinomial_without_replacement(&probs, 7, &mut rng).is_err());
        assert!(sample_multinomial_without_replacement(&[0.0, 0.0], 1, &mut rng).is_err());
    }

    #[test]
    fn single_beam_sample_uses_raw_logits_scores_and_stops_on_eos() {
        let mut opts = DecodeOptions {
            max_length: 10,
            num_beams: 1,
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            repetition_penalty: 1.0,
            length_penalty: 1.0,
            early_stopping: true,
            seed: 1,
        };
        let mut rng = DecodeRng::new(1);
        // Top-k keeps token 1; sampling must return it even for one beam
        // (GenerationMode.SAMPLE, not greedy).
        let p = sample_step(&[0.0, 10.0], &[0], 1, 1, 2, &opts, &mut rng).unwrap();
        assert_eq!(p.token, 1);
        assert!(p.should_continue);

        // Raw-logit repetition penalty on positive scores divides by penalty:
        // token 0 becomes 0.1 and token 1 stays 1.0 even though token 0's raw
        // logit was much larger.
        opts.repetition_penalty = 10.0;
        opts.top_k = 1;
        let mut rng = DecodeRng::new(3);
        let p = sample_step(&[5.0, 1.0], &[0, 0], 2, 1, 2, &opts, &mut rng).unwrap();
        assert_eq!(p.token, 1);

        // EOS stops, as does reaching max_length.
        opts.top_k = 2;
        opts.repetition_penalty = 1.0;
        let mut rng = DecodeRng::new(1);
        let p = sample_step(&[0.0, 0.0, 100.0], &[0], 1, 1, 2, &opts, &mut rng).unwrap();
        assert_eq!(p.token, 2);
        assert!(!p.should_continue);

        opts.max_length = 2;
        let mut rng = DecodeRng::new(1);
        let p = sample_step(&[0.0, 10.0, -10.0], &[0], 1, 1, 2, &opts, &mut rng).unwrap();
        assert_eq!(p.token, 1);
        assert!(!p.should_continue);

        // sample_step is rejected if configured for beam search.
        opts.max_length = 10;
        opts.num_beams = 3;
        assert!(sample_step(&[0.0], &[0], 1, 1, 2, &opts, &mut rng).is_err());
    }
}
