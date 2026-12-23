use anyhow::{bail, Context, Result};

use super::cache::plan_beam_slots;
use super::*;
use crate::config::{T2S_BOS, T2S_EOS};
use crate::decoding::{
    beam_search_step, sample_step, DecodeOptions, DecodeRng, FinishedBeam, NEGATIVE_SCORE,
};
use crate::gpu::readback::download_f32;
use crate::t2s::Generated;

impl T2sGpu {
    fn argmax_row(row: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut best_val = row[0];
        for (i, &v) in row.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best = i;
            }
        }
        best as u32
    }

    /// Cached greedy decode with a GPU-resident KV cache. Mirrors
    /// [`T2s::generate_greedy`]: host work is limited to the existing
    /// `prepare_embeds` / semantic token lookup / logits argmax; the hidden
    /// latent rows are copied and kept on the GPU until the final readback.
    pub fn generate_greedy(
        &self,
        ids: &[u32],
        semantic: &[f32],
        frames: usize,
        max_length: usize,
        return_latent: bool,
    ) -> Result<Generated> {
        if ids.is_empty() {
            bail!("t2s generate: empty text ids");
        }
        let start_rows = 1 + ids.len() + 1;
        if max_length <= start_rows {
            bail!("t2s generate: max_length {max_length} must exceed start length {start_rows}");
        }
        if max_length > MAX_SEQ {
            bail!("t2s generate: max_length {max_length} exceeds GPU capacity {MAX_SEQ}");
        }
        let max_new = max_length - start_rows;

        let embeds = self.t2s.prepare_embeds(ids, &[T2S_BOS], semantic, frames)?;
        if embeds.len() != start_rows * DIM {
            bail!(
                "t2s generate: prepared embeds has {} values, expected {start_rows}x{DIM}",
                embeds.len()
            );
        }
        self.queue
            .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&embeds));

        // Greedy decoding is deterministic argmax: use the accurate A32 path
        // (FP32 activations, dequantized weights) so packed-W8 checkpoints keep
        // faithful logits and cannot fall into repetition loops.
        let prefill = self.run_forward(
            start_rows,
            0,
            Some((start_rows - 1, 1)),
            if return_latent {
                Some((start_rows - 1, 0))
            } else {
                None
            },
            false,
            W8Precision::A32,
        )?;
        let mut logits = prefill
            .logits
            .context("t2s generate: prefill produced no logits")?;
        let mut token = Self::argmax_row(&logits);

        let mut codes: Vec<u32> = Vec::new();
        let mut ended_eos = false;
        for step in 0..max_new {
            if token == T2S_EOS {
                ended_eos = true;
                break;
            }
            codes.push(token);
            if codes.len() == max_new {
                break;
            }
            let position = step + 1;
            let token_emb = self.t2s.semantic_token_embedding(token, position)?;
            self.queue
                .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&token_emb));
            let latent_row = codes.len();
            let kv_base = start_rows + step;
            let out = self.run_forward(
                1,
                kv_base,
                Some((0, 1)),
                if return_latent {
                    Some((0, latent_row))
                } else {
                    None
                },
                false,
                W8Precision::A32,
            )?;
            logits = out
                .logits
                .context("t2s generate: decode step produced no logits")?;
            token = Self::argmax_row(&logits);
        }
        if return_latent && !ended_eos {
            codes.pop();
        }
        let latent = if return_latent {
            let rows = codes.len();
            Some(download_f32(
                &self.device,
                &self.queue,
                &self.scratch.latent,
                0,
                rows * DIM,
                READBACK,
            )?)
        } else {
            None
        };
        Ok(Generated { codes, latent })
    }

    fn sample_single_beam(
        &self,
        start_rows: usize,
        options: &DecodeOptions,
        mut logits: Vec<f32>,
    ) -> Result<Vec<u32>> {
        let max_new = options.max_length - start_rows;
        let mut rng = DecodeRng::new(options.seed);
        let mut history = vec![T2S_BOS; start_rows];
        let mut generated = Vec::new();
        let mut cur_len = start_rows;
        for _ in 0..max_new {
            let step = sample_step(
                &logits, &history, cur_len, start_rows, T2S_EOS, options, &mut rng,
            )
            .context("t2s sampled single-beam step")?;
            let token = step.token;
            if token as usize >= SEM_VOCAB {
                bail!("t2s sampled single-beam: sampled token {token} outside vocab {SEM_VOCAB}");
            }
            generated.push(token);
            history.push(token);
            cur_len += 1;
            if !step.should_continue {
                break;
            }
            let position = cur_len - start_rows;
            let emb = self.t2s.semantic_token_embedding(token, position)?;
            if emb.len() != DIM {
                bail!(
                    "t2s sampled single-beam: token embed has {} values, expected {DIM}",
                    emb.len()
                );
            }
            self.queue
                .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&emb));
            let out = self.run_forward(
                1,
                cur_len - 1,
                Some((0, 1)),
                None,
                false,
                W8Precision::A8,
            )?;
            logits = out
                .logits
                .context("t2s sampled single-beam: decode step produced no logits")?;
            if logits.len() != SEM_VOCAB {
                bail!(
                    "t2s sampled single-beam: decode step returned {} logits, expected {SEM_VOCAB}",
                    logits.len()
                );
            }
        }
        Ok(generated)
    }

    pub(super) fn sample_beam_search(
        &self,
        start_rows: usize,
        options: &DecodeOptions,
        prefill_logits: &[f32],
    ) -> Result<Vec<u32>> {
        let nb = options.num_beams;
        let max_new = options.max_length - start_rows;
        // Avoid reserving every beam's maximum history alongside other models.
        let mut capacity = (start_rows + 64).min(options.max_length);
        let mut extra = self
            .allocate_extra_beam_kv(nb - 1, capacity)
            .context("t2s sampled beam: allocate per-beam KV slots")?;
        self.copy_beam_prefix_to_extras(&extra, start_rows)?;
        let mut beam_groups = self.build_beam_groups(&extra, nb)?;
        let mut slot_map: Vec<usize> = (0..nb).collect();

        let mut rng = DecodeRng::new(options.seed);
        let mut histories = vec![vec![T2S_BOS; start_rows]; nb];
        let mut cur_len = start_rows;
        let mut running_scores = vec![NEGATIVE_SCORE; nb];
        running_scores[0] = 0.0;
        let mut finished = vec![FinishedBeam::placeholder(); nb];
        let mut logits = Vec::with_capacity(nb * SEM_VOCAB);
        for _ in 0..nb {
            logits.extend_from_slice(prefill_logits);
        }

        let mut final_tokens: Option<Vec<u32>> = None;
        for _ in 0..max_new {
            let progress = beam_search_step(
                &logits,
                &histories,
                &running_scores,
                &finished,
                cur_len,
                start_rows,
                T2S_EOS,
                options,
                &mut rng,
            )
            .context("t2s sampled beam step")?;
            if !progress.should_continue {
                let best = progress
                    .finished
                    .first()
                    .context("t2s sampled beam: no finished hypothesis")?;
                if !best.finished {
                    bail!(
                        "t2s sampled beam: stopped without a finished hypothesis (score {})",
                        best.score
                    );
                }
                final_tokens = Some(best.tokens.clone());
                break;
            }
            if progress.parents.len() != nb
                || progress.tokens.len() != nb
                || progress.histories.len() != nb
                || progress.running_scores.len() != nb
            {
                bail!("t2s sampled beam: inconsistent beam progress sizes");
            }
            if progress.cur_len != cur_len + 1 {
                bail!(
                    "t2s sampled beam: progress cur_len {} after {cur_len}",
                    progress.cur_len
                );
            }
            let plan = plan_beam_slots(&slot_map, &progress.parents)
                .context("t2s sampled beam: plan KV slot mapping")?;
            self.copy_beam_suffix(&extra, &plan.copies, start_rows, cur_len)
                .context("t2s sampled beam: copy duplicate KV suffix")?;
            slot_map = plan.next;

            let semantic_position = progress.cur_len - start_rows;
            let mut beam_embeds = Vec::with_capacity(nb * DIM);
            for beam in 0..nb {
                let token = progress.tokens[beam];
                if token as usize >= SEM_VOCAB {
                    bail!("t2s sampled beam: beam {beam} token {token} outside vocab {SEM_VOCAB}");
                }
                let emb = self
                    .t2s
                    .semantic_token_embedding(token, semantic_position)?;
                if emb.len() != DIM {
                    bail!(
                        "t2s sampled beam: beam {beam} token embed has {} values, expected {DIM}",
                        emb.len()
                    );
                }
                beam_embeds.extend_from_slice(&emb);
            }
            self.queue
                .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&beam_embeds));
            if cur_len == capacity {
                capacity = (capacity * 2).min(options.max_length);
                // The array bindings retain every old KV slot. Release them
                // before replacing slots one at a time to bound peak memory.
                drop(beam_groups);
                self.grow_beam_kv(&mut extra, cur_len, capacity)?;
                beam_groups = self.build_beam_groups(&extra, nb)?;
            }
            let next_logits = self.run_forward_beams(
                nb,
                cur_len,
                capacity,
                &extra,
                &slot_map,
                beam_groups.as_ref(),
                W8Precision::A8,
            )?;
            if next_logits.len() != nb * SEM_VOCAB {
                bail!(
                    "t2s sampled beam: batched decode returned {} logits, expected {}",
                    next_logits.len(),
                    nb * SEM_VOCAB
                );
            }
            cur_len = progress.cur_len;
            histories = progress.histories;
            running_scores = progress.running_scores;
            finished = progress.finished;
            logits = next_logits;
        }
        final_tokens.context("t2s sampled beam: search did not terminate within max_length")
    }

    /// Pre-batching serial beam reference retained for the ignored real-GPU
    /// regression test. Runs one forward per beam, downloading each logit row.
    #[cfg(test)]
    pub(super) fn sample_beam_search_serial_reference(
        &self,
        start_rows: usize,
        options: &DecodeOptions,
        prefill_logits: &[f32],
    ) -> Result<Vec<u32>> {
        let nb = options.num_beams;
        let max_new = options.max_length - start_rows;
        let extra = self
            .allocate_extra_beam_kv(nb - 1, options.max_length)
            .context("t2s sampled beam serial: allocate per-beam KV slots")?;
        self.copy_beam_prefix_to_extras(&extra, start_rows)?;

        let mut rng = DecodeRng::new(options.seed);
        let mut histories = vec![vec![T2S_BOS; start_rows]; nb];
        let mut cur_len = start_rows;
        let mut running_scores = vec![NEGATIVE_SCORE; nb];
        running_scores[0] = 0.0;
        let mut finished = vec![FinishedBeam::placeholder(); nb];
        let mut logits = Vec::with_capacity(nb * SEM_VOCAB);
        for _ in 0..nb {
            logits.extend_from_slice(prefill_logits);
        }

        let mut final_tokens: Option<Vec<u32>> = None;
        for _ in 0..max_new {
            let progress = beam_search_step(
                &logits,
                &histories,
                &running_scores,
                &finished,
                cur_len,
                start_rows,
                T2S_EOS,
                options,
                &mut rng,
            )
            .context("t2s sampled beam serial step")?;
            if !progress.should_continue {
                let best = progress
                    .finished
                    .first()
                    .context("t2s sampled beam serial: no finished hypothesis")?;
                if !best.finished {
                    bail!(
                        "t2s sampled beam serial: stopped without a finished hypothesis (score {})",
                        best.score
                    );
                }
                final_tokens = Some(best.tokens.clone());
                break;
            }
            if progress.parents.len() != nb
                || progress.tokens.len() != nb
                || progress.histories.len() != nb
                || progress.running_scores.len() != nb
            {
                bail!("t2s sampled beam serial: inconsistent beam progress sizes");
            }
            if progress.cur_len != cur_len + 1 {
                bail!(
                    "t2s sampled beam serial: progress cur_len {} after {cur_len}",
                    progress.cur_len
                );
            }
            self.reorder_beam_kv(&extra, &progress.parents, cur_len)
                .context("t2s sampled beam serial: reorder KV cache")?;

            let semantic_position = progress.cur_len - start_rows;
            let mut next_logits = Vec::with_capacity(nb * SEM_VOCAB);
            for beam in 0..nb {
                let token = progress.tokens[beam];
                if token as usize >= SEM_VOCAB {
                    bail!(
                        "t2s sampled beam serial: beam {beam} token {token} outside vocab {SEM_VOCAB}"
                    );
                }
                let emb = self
                    .t2s
                    .semantic_token_embedding(token, semantic_position)?;
                if emb.len() != DIM {
                    bail!(
                        "t2s sampled beam serial: beam {beam} token embed has {} values, expected {DIM}",
                        emb.len()
                    );
                }
                self.queue
                    .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&emb));
                let out = if beam == 0 {
                    self.run_forward_in(
                        1,
                        cur_len,
                        MAX_SEQ,
                        &self.bgs.kv,
                        &self.bgs.attn,
                        Some((0, 1)),
                        None,
                        false,
                        W8Precision::A8,
                    )?
                } else {
                    let slot = &extra[beam - 1];
                    self.write_uniform(&slot.uniform, [1, cur_len as u32, 0, 0]);
                    self.run_forward_in(
                        1,
                        cur_len,
                        options.max_length,
                        &slot.kv_bgs,
                        &slot.attn_bgs,
                        Some((0, 1)),
                        None,
                        false,
                        W8Precision::A8,
                    )?
                };
                let row = out.logits.with_context(|| {
                    format!("t2s sampled beam serial: beam {beam} returned no logits")
                })?;
                if row.len() != SEM_VOCAB {
                    bail!(
                        "t2s sampled beam serial: beam {beam} returned {} logits, expected {SEM_VOCAB}",
                        row.len()
                    );
                }
                next_logits.extend_from_slice(&row);
            }
            cur_len = progress.cur_len;
            histories = progress.histories;
            running_scores = progress.running_scores;
            finished = progress.finished;
            logits = next_logits;
        }
        final_tokens.context("t2s sampled beam serial: search did not terminate within max_length")
    }

    /// Sampled T2S decode with the reference Transformers 4.52.4 split:
    /// `num_beams == 1` uses the raw-logit `_sample` path, and `num_beams > 1`
    /// uses sampled beam search (`log_softmax` before processors, multinomial
    /// without replacement over flattened `[beams, vocab]` scores).  The
    /// per-beam KV cache lives on the GPU; logical beams are remapped to
    /// physical KV slots after each selection, copying only duplicate-child
    /// suffixes, and the latent is produced by a GPU teacher-forced forward
    /// over `[BOS, codes[..-1]]`.
    ///
    /// With `return_latent == true`, matches `Text2Semantic.generate` with
    /// `return_latent=True`: the final generated token (EOS or the capped last
    /// token) is dropped from `codes`, and `latent` has `codes.len()` rows
    /// (hidden after `BOS`, `codes[0]`, ...).  With `return_latent == false`,
    /// `codes` is the full generated sequence including a final EOS/capped
    /// token, and no latent is computed.
    pub fn generate_sampled(
        &self,
        ids: &[u32],
        semantic: &[f32],
        frames: usize,
        options: &DecodeOptions,
        return_latent: bool,
    ) -> Result<Generated> {
        if ids.is_empty() {
            bail!("t2s sampled generate: empty text ids");
        }
        let start_rows = 1 + ids.len() + 1;
        options
            .validate_for_prompt(start_rows, MAX_SEQ)
            .context("t2s sampled generate: invalid decode options")?;

        // The speaker conditioning and text rows depend only on the prompt and
        // text, so keep them for the teacher-forced pass instead of running the
        // speaker encoder twice.
        let cond = self.t2s.speaker_encoder(semantic, frames)?;
        let text = self.t2s.text_embedding(ids)?;
        let sem = self.t2s.semantic_embedding(&[T2S_BOS])?;
        let mut embeds = Vec::with_capacity(start_rows * DIM);
        embeds.extend_from_slice(&cond);
        embeds.extend_from_slice(&text);
        embeds.extend_from_slice(&sem);
        if embeds.len() != start_rows * DIM {
            bail!(
                "t2s sampled generate: prepared embeds has {} values, expected {start_rows}x{DIM}",
                embeds.len()
            );
        }
        self.queue
            .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&embeds));
        let prefill = self.run_forward(
            start_rows,
            0,
            Some((start_rows - 1, 1)),
            None,
            false,
            W8Precision::A8,
        )?;
        let prefill_logits = prefill
            .logits
            .context("t2s sampled generate: prefill produced no logits")?;
        if prefill_logits.len() != SEM_VOCAB {
            bail!(
                "t2s sampled generate: prefill returned {} logits, expected {SEM_VOCAB}",
                prefill_logits.len()
            );
        }

        let generated_tokens = if options.num_beams == 1 {
            self.sample_single_beam(start_rows, options, prefill_logits)?
        } else {
            self.sample_beam_search(start_rows, options, &prefill_logits)?
        };
        if generated_tokens.is_empty() {
            bail!("t2s sampled generate: decode produced no tokens");
        }

        if !return_latent {
            return Ok(Generated {
                codes: generated_tokens,
                latent: None,
            });
        }

        // Text2Semantic.generate(return_latent=True) constructs
        // [BOS, generated...] and slices semantic_codes[:, 1:-1], dropping the
        // final generated token (EOS or the max-length cap).  The hidden slice
        // covers rows for BOS, g1, ..., g_{N-2}: latent.len() == codes.len().
        let mut codes = generated_tokens;
        codes.pop();
        let latent_rows = codes.len();
        let latent = if latent_rows == 0 {
            Vec::new()
        } else {
            let mut semantic_tokens = Vec::with_capacity(latent_rows);
            semantic_tokens.push(T2S_BOS);
            semantic_tokens.extend_from_slice(&codes[..latent_rows - 1]);
            let sem_teacher = self.t2s.semantic_embedding(&semantic_tokens)?;
            let rows = 1 + ids.len() + semantic_tokens.len();
            let mut teacher = Vec::with_capacity(rows * DIM);
            teacher.extend_from_slice(&cond);
            teacher.extend_from_slice(&text);
            teacher.extend_from_slice(&sem_teacher);
            if teacher.len() != rows * DIM {
                bail!(
                    "t2s sampled generate: teacher embeds has {} values, expected {rows}x{DIM}",
                    teacher.len()
                );
            }
            self.queue
                .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(&teacher));
            let out = self.run_forward(rows, 0, None, None, true, W8Precision::A8)?;
            let hidden = out
                .hidden
                .context("t2s sampled generate: teacher forward returned no hidden")?;
            let start = (start_rows - 1) * DIM;
            let end = start + latent_rows * DIM;
            if hidden.len() != rows * DIM || end != hidden.len() || start > end {
                bail!(
                    "t2s sampled generate: teacher hidden has {} values, expected slice {start}..{end} of {} rows",
                    hidden.len(),
                    rows
                );
            }
            hidden[start..end].to_vec()
        };
        Ok(Generated {
            codes,
            latent: Some(latent),
        })
    }
}
