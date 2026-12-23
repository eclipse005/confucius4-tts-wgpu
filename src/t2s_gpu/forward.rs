use anyhow::{bail, Result};

use super::*;
use crate::config::T2S_LAYERS;
use crate::gpu::bindings::make_bind_group;
use crate::gpu::buffers::storage_buffer;
use crate::gpu::dispatch::Batch;
use crate::gpu::readback::download_f32;

/// Trim `rows` rows of `SEM_VOCAB_PAD`-strided head output down to the public
/// `SEM_VOCAB` width.
fn trim_logits_padded(raw: Vec<f32>, rows: usize) -> Result<Vec<f32>> {
    if raw.len() != rows * SEM_VOCAB_PAD {
        bail!(
            "t2s-gpu: read back {} logits, expected {}",
            raw.len(),
            rows * SEM_VOCAB_PAD
        );
    }
    if rows == 1 {
        let mut out = raw;
        out.truncate(SEM_VOCAB);
        return Ok(out);
    }
    let mut out = Vec::with_capacity(rows * SEM_VOCAB);
    for r in 0..rows {
        let start = r * SEM_VOCAB_PAD;
        out.extend_from_slice(&raw[start..start + SEM_VOCAB]);
    }
    Ok(out)
}

/// Which kernel family executes a GPT linear projection.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LinearPath {
    Fp32,
    W8a8,
    W8a32,
}

impl T2sGpu {
    /// Grow the semantic-head output buffer only when a forward asks for more
    /// rows than its current capacity (normal decoding uses 1..=4 rows).
    fn ensure_logits_capacity(&self, rows: usize) -> Result<()> {
        let cap = self.logits_cap_rows.get();
        if rows <= cap {
            return Ok(());
        }
        let new_cap = rows.next_power_of_two().min(MAX_SEQ);
        let buf = storage_buffer(&self.device, new_cap * SEM_VOCAB_PAD, "t2s.logits");
        let bg = make_bind_group(
            &self.device,
            &self.lin_ln_bgl,
            "t2s.bg.head",
            &[
                &self.uniforms.lin_head,
                &self.scratch.norm,
                &self._weights.head_w,
                &self._weights.head_b,
                &buf,
            ],
        );
        *self.logits_buf.borrow_mut() = buf;
        *self.head_bg.borrow_mut() = bg;
        self.logits_cap_rows.set(new_cap);
        Ok(())
    }

    pub(super) fn write_uniform(&self, buf: &wgpu::Buffer, words: [u32; 4]) {
        self.queue
            .write_buffer(buf, 0, bytemuck::cast_slice(&words));
    }

    fn write_lin_uniform(&self, buf: &wgpu::Buffer, m: usize, n: usize, k: usize) {
        // 20 bytes: gemv/gemv_beam read m,n,k; the shared tiled GEMM also reads
        // ks=0 and dilation=0 for the dense (non-convolution) specialization.
        self.queue.write_buffer(
            buf,
            0,
            bytemuck::cast_slice(&[m as u32, n as u32, k as u32, 0u32, 0u32]),
        );
    }

    /// Pick the bind group and execution path for a GPT linear projection:
    /// FP32 checkpoint, or a W8 checkpoint in its A8 or A32 precision.
    fn linear_target(
        &self,
        slot: W8Slot,
        layer: usize,
        precision: W8Precision,
    ) -> (&wgpu::BindGroup, LinearPath) {
        if let Some(w8) = &self.w8 {
            let path = match precision {
                W8Precision::A8 => LinearPath::W8a8,
                W8Precision::A32 => LinearPath::W8a32,
            };
            return (w8.bind_group(slot, layer, precision), path);
        }
        let bg = match slot {
            W8Slot::Qkv => &self.bgs.qkv[layer],
            W8Slot::Proj => &self.bgs.proj[layer],
            W8Slot::Fc => &self.bgs.fc[layer],
            W8Slot::Mlp => &self.bgs.mlp[layer],
        };
        (bg, LinearPath::Fp32)
    }

    fn record_linear(
        &self,
        batch: &mut Batch<'_>,
        rows: usize,
        n: usize,
        bind_group: &wgpu::BindGroup,
        path: LinearPath,
    ) {
        match path {
            LinearPath::W8a8 => {
                let a8 = &self.w8.as_ref().expect("w8a8 path requires w8 state").a8;
                if rows == 1 {
                    let grid = ((n as u32).div_ceil(16), 1, 1);
                    batch.dispatch(&a8.gemv[0][0], bind_group, grid);
                } else if rows <= 32 {
                    let grid = ((n as u32).div_ceil(64), 1, 1);
                    batch.dispatch(&a8.gemm, bind_group, grid);
                } else {
                    let grid = ((n as u32).div_ceil(64), (rows as u32).div_ceil(64), 1);
                    batch.dispatch(&a8.gemm64, bind_group, grid);
                }
            }
            LinearPath::W8a32 => {
                let a32 = &self.w8.as_ref().expect("w8a32 path requires w8 state").a32;
                if rows == 1 {
                    let grid = ((n as u32).div_ceil(16), 1, 1);
                    batch.dispatch(&a32.gemv[0][0][0], bind_group, grid);
                } else {
                    let grid = ((n as u32).div_ceil(64), (rows as u32).div_ceil(32), 1);
                    batch.dispatch(&a32.gemm, bind_group, grid);
                }
            }
            LinearPath::Fp32 => {
                if rows == 1 {
                    let grid = ((n as u32).div_ceil(64), 1, 1);
                    batch.dispatch(&self._pipes.gemv, bind_group, grid);
                } else if n % 4 == 0 {
                    let grid = ((n as u32).div_ceil(64), (rows as u32).div_ceil(64), 1);
                    batch.dispatch(&self._pipes.tiled_gemm, bind_group, grid);
                } else {
                    let grid = ((n as u32).div_ceil(64), (rows as u32).div_ceil(16), 1);
                    batch.dispatch(&self._pipes.gemm, bind_group, grid);
                }
            }
        }
    }

    fn record_beam_linear(
        &self,
        batch: &mut Batch<'_>,
        name: &'static str,
        rows: usize,
        n: usize,
        bind_group: &wgpu::BindGroup,
        path: LinearPath,
        interleaved_proj: bool,
    ) {
        let out = usize::from(name == "fc");
        match path {
            LinearPath::W8a8 => {
                let a8 = &self.w8.as_ref().expect("w8a8 path requires w8 state").a8;
                let grid = ((n as u32).div_ceil(16), 1, 1);
                batch.dispatch(&a8.gemv[rows - 1][out], bind_group, grid);
            }
            LinearPath::W8a32 => {
                let inter = usize::from(name == "mlp" || (name == "proj" && interleaved_proj));
                let a32 = &self.w8.as_ref().expect("w8a32 path requires w8 state").a32;
                let grid = ((n as u32).div_ceil(16), 1, 1);
                batch.dispatch(&a32.gemv[inter][rows - 1][out], bind_group, grid);
            }
            LinearPath::Fp32 => {
                let grid = ((n as u32).div_ceil(32), 1, 1);
                let pipe = match name {
                    // fc writes GELU(fc) in an interleaved [column, beam] layout for mlp.
                    "fc" => &self._pipes.gemv_beam4_fc[rows - 2],
                    // mlp reads the interleaved fc output; the batched attention
                    // kernel writes the interleaved layout that proj consumes.
                    "mlp" => &self._pipes.gemv_beam_x4[rows - 2],
                    "proj" if interleaved_proj => &self._pipes.gemv_beam_x4[rows - 2],
                    _ if n >= 2048 && n % 4 == 0 => &self._pipes.gemv_beam4[rows - 2],
                    _ => &self._pipes.gemv_beam[rows - 2],
                };
                batch.dispatch(pipe, bind_group, grid);
            }
        }
    }

    /// One decode step for 2..=4 sampled beams: all beam rows share the
    /// batched multi-row GEMV for projections/MLP/head, and the packed slot
    /// map selects each beam's physical KV cache inside one batched
    /// KV-write and attention dispatch per layer. Logits for every beam are
    /// downloaded together.
    pub(super) fn run_forward_beams(
        &self,
        rows: usize,
        kv_base: usize,
        kv_capacity: usize,
        extra: &[BeamKvSlot],
        slot_map: &[usize],
        beam_groups: Option<&BeamKvGroups>,
        precision: W8Precision,
    ) -> Result<Vec<f32>> {
        if rows < 2 || rows > 4 {
            bail!("t2s-gpu beam forward: rows {rows} outside 2..=4");
        }
        if rows > extra.len() + 1 {
            bail!(
                "t2s-gpu beam forward: {rows} rows for {} extra KV slots",
                extra.len()
            );
        }
        if slot_map.len() != rows {
            bail!(
                "t2s-gpu beam forward: {} slot mappings for {rows} rows",
                slot_map.len()
            );
        }
        let mut seen_slots = [false; 4];
        for &physical in slot_map {
            if physical >= rows || seen_slots[physical] {
                bail!(
                    "t2s-gpu beam forward: slot mapping is not a permutation of 0..{rows}: {slot_map:?}"
                );
            }
            seen_slots[physical] = true;
        }
        if kv_capacity == 0 || kv_capacity > MAX_SEQ {
            bail!("t2s-gpu beam forward: invalid KV capacity {kv_capacity}");
        }
        if kv_base + 1 > kv_capacity {
            bail!("t2s-gpu beam forward: position {kv_base} exceeds KV capacity {kv_capacity}");
        }

        self.write_uniform(&self.uniforms.ln_layer, [rows as u32, 0, 0, 0]);
        self.write_lin_uniform(&self.uniforms.lin_qkv, rows, QKV_DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_proj, rows, DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_fc, rows, FF_DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_mlp, rows, DIM, FF_DIM);
        self.write_lin_uniform(&self.uniforms.lin_head, rows, SEM_VOCAB_PAD, DIM);
        self.write_uniform(&self.uniforms.ln_final, [rows as u32, 0, 0, 0]);
        self.write_uniform(&self.uniforms.gelu, [(rows * FF_DIM) as u32, 0, 0, 0]);
        self.write_uniform(&self.uniforms.add, [(rows * DIM) as u32, 0, 0, 0]);
        // One token per physical slot at kv_base. With binding arrays the
        // packed map selects each logical beam's physical slot inside the
        // batched KV/attention kernels; otherwise each slot gets its own
        // uniform row offset and dispatch.
        let mut slot_pack = 0u32;
        for (logical, &physical) in slot_map.iter().enumerate() {
            slot_pack |= (physical as u32) << (8 * logical as u32);
            if beam_groups.is_none() {
                let words = [1, kv_base as u32, logical as u32, 0];
                if physical == 0 {
                    self.write_uniform(&self.uniforms.kv_attn, words);
                } else {
                    self.write_uniform(&extra[physical - 1].uniform, words);
                }
            }
        }
        if beam_groups.is_some() {
            self.queue.write_buffer(
                &self.beam_params,
                0,
                bytemuck::cast_slice(&[rows as u32, kv_base as u32, slot_pack, 0u32]),
            );
        }
        let mut batch = Batch::new(&self.device, &self.queue, &self.primed, "t2s-forward");
        let rows_u32 = rows as u32;
        let elem_kv = ((rows * DIM) as u32).div_ceil(256);

        let prep = self
            .w8
            .as_ref()
            .filter(|_| precision == W8Precision::A8)
            .map(|w| &w.a8);
        for i in 0..T2S_LAYERS {
            if i == 0 {
                batch.dispatch(&self._pipes.ln, &self.bgs.ln1[i], (rows_u32, 1, 1));
            } else {
                batch.dispatch(
                    &self._pipes.ln_add,
                    &self.bgs.ln1_add[i - 1],
                    (rows_u32, 1, 1),
                );
            }
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_norm, (W8A8_NB_1280, rows_u32, 1));
            }
            let (qkv_bg, qkv_path) = self.linear_target(W8Slot::Qkv, i, precision);
            self.record_beam_linear(&mut batch, "qkv", rows, QKV_DIM, qkv_bg, qkv_path, false);
            if let Some(groups) = beam_groups {
                batch.dispatch(
                    self._pipes.attention_beam.as_ref().expect("binding arrays"),
                    &groups.attn_bgs[i],
                    (HEADS as u32, rows_u32, 1),
                );
            } else {
                for &physical in slot_map {
                    let (kv_bg, attn_bg) = if physical == 0 {
                        (&self.bgs.kv[i], &self.bgs.attn[i])
                    } else {
                        let slot = &extra[physical - 1];
                        (&slot.kv_bgs[i], &slot.attn_bgs[i])
                    };
                    batch.dispatch(&self._pipes.kv_write, kv_bg, (elem_kv, 1, 1));
                    batch.dispatch(&self._pipes.attention, attn_bg, (HEADS as u32, 1, 1));
                }
            }
            if let Some(a8) = prep {
                let prep_pipe = if beam_groups.is_some() {
                    &a8.prep_inter
                } else {
                    &a8.prep_row
                };
                batch.dispatch(prep_pipe, &a8.prep_proj, (W8A8_NB_1280, rows_u32, 1));
            }
            let (proj_bg, proj_path) = self.linear_target(W8Slot::Proj, i, precision);
            self.record_beam_linear(
                &mut batch,
                "proj",
                rows,
                DIM,
                proj_bg,
                proj_path,
                beam_groups.is_some(),
            );
            batch.dispatch(
                &self._pipes.ln_add,
                &self.bgs.ln2_add[i],
                (rows_u32, 1, 1),
            );
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_norm, (W8A8_NB_1280, rows_u32, 1));
            }
            let (fc_bg, fc_path) = self.linear_target(W8Slot::Fc, i, precision);
            self.record_beam_linear(&mut batch, "fc", rows, FF_DIM, fc_bg, fc_path, false);
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_inter, &a8.prep_mlp, (W8A8_NB_5120, rows_u32, 1));
            }
            let (mlp_bg, mlp_path) = self.linear_target(W8Slot::Mlp, i, precision);
            self.record_beam_linear(&mut batch, "mlp", rows, DIM, mlp_bg, mlp_path, false);
        }
        batch.dispatch(
            &self._pipes.ln_add,
            &self.bgs.lnf_add,
            (rows_u32, 1, 1),
        );
        batch.dispatch(&self._pipes.ln, &self.bgs.final_norm, (rows_u32, 1, 1));
        // The semantic head stays FP32 in every checkpoint; it is stored padded
        // to `SEM_VOCAB_PAD` so the vectorized beam GEMV covers it.
        self.ensure_logits_capacity(rows)?;
        {
            let head_bg = self.head_bg.borrow();
            self.record_beam_linear(
                &mut batch,
                "head",
                rows,
                SEM_VOCAB_PAD,
                &head_bg,
                LinearPath::Fp32,
                false,
            );
        }

        let padded_len = rows * SEM_VOCAB_PAD;
        let bytes = (padded_len * 4) as u64;
        let logits_buf = self.logits_buf.borrow();
        batch.finish_with_copy(&logits_buf, 0, &self.logits_staging, 0, bytes);
        let slice = self.logits_staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("t2s beam logits poll: {e:?}"))?;
        rx.recv()
            .map_err(|e| anyhow::anyhow!("t2s beam logits map callback: {e}"))?
            .map_err(|e| anyhow::anyhow!("t2s beam logits map failed: {e:?}"))?;
        let logits = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| anyhow::anyhow!("t2s beam logits mapped range: {e:?}"))?;
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        self.logits_staging.unmap();
        trim_logits_padded(logits, rows)
    }

    fn copy_f32(
        &self,
        src: &wgpu::Buffer,
        src_off: usize,
        dst: &wgpu::Buffer,
        dst_off: usize,
        len: usize,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("t2s-copy"),
            });
        encoder.copy_buffer_to_buffer(
            src,
            (src_off * 4) as u64,
            dst,
            (dst_off * 4) as u64,
            (len * 4) as u64,
        );
        self.queue.submit(Some(encoder.finish()));
    }

    /// Run all 24 GPT2 blocks + `ln_f` (+ optionally `final_norm` and the
    /// semantic head) from embeddings already written to the `x` scratch buffer.
    /// `logit_range = Some((row_offset, row_count))` computes logits for those
    /// post-`ln_f` hidden rows; `latent_copy = Some((hidden_row, latent_row))`
    /// saves one post-`ln_f` row to the GPU latent buffer without a readback.
    pub(super) fn run_forward(
        &self,
        rows: usize,
        kv_base: usize,
        logit_range: Option<(usize, usize)>,
        latent_copy: Option<(usize, usize)>,
        want_hidden: bool,
        precision: W8Precision,
    ) -> Result<ForwardOutput> {
        self.run_forward_in(
            rows,
            kv_base,
            MAX_SEQ,
            &self.bgs.kv,
            &self.bgs.attn,
            logit_range,
            latent_copy,
            want_hidden,
            precision,
        )
    }

    /// [`Self::run_forward`] with an explicit per-beam KV bind group and row
    /// capacity. Used by sampled beam search for the per-beam cache slots.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_forward_in(
        &self,
        rows: usize,
        kv_base: usize,
        kv_capacity: usize,
        kv_bgs: &[wgpu::BindGroup],
        attn_bgs: &[wgpu::BindGroup],
        logit_range: Option<(usize, usize)>,
        latent_copy: Option<(usize, usize)>,
        want_hidden: bool,
        precision: W8Precision,
    ) -> Result<ForwardOutput> {
        if rows == 0 || rows > MAX_SEQ {
            bail!("t2s-gpu forward: rows {rows} outside 1..={MAX_SEQ}");
        }
        if kv_bgs.len() != T2S_LAYERS || attn_bgs.len() != T2S_LAYERS {
            bail!(
                "t2s-gpu forward: expected {T2S_LAYERS} KV bind groups, got {} and {}",
                kv_bgs.len(),
                attn_bgs.len()
            );
        }
        if kv_capacity == 0 || kv_capacity > MAX_SEQ {
            bail!("t2s-gpu forward: invalid KV capacity {kv_capacity}");
        }
        if kv_base + rows > kv_capacity {
            bail!(
                "t2s-gpu forward: positions {}..{} exceed KV capacity {kv_capacity}",
                kv_base,
                kv_base + rows
            );
        }
        if let Some((off, count)) = logit_range {
            if count == 0 || off + count > rows {
                bail!("t2s-gpu forward: invalid logit range {off}+{count} for {rows} rows");
            }
            self.ensure_logits_capacity(count)?;
        }

        self.write_uniform(&self.uniforms.ln_layer, [rows as u32, 0, 0, 0]);
        self.write_lin_uniform(&self.uniforms.lin_qkv, rows, QKV_DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_proj, rows, DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_fc, rows, FF_DIM, DIM);
        self.write_lin_uniform(&self.uniforms.lin_mlp, rows, DIM, FF_DIM);
        self.write_uniform(&self.uniforms.kv_attn, [rows as u32, kv_base as u32, 0, 0]);
        self.write_uniform(&self.uniforms.gelu, [(rows * FF_DIM) as u32, 0, 0, 0]);
        self.write_uniform(&self.uniforms.add, [(rows * DIM) as u32, 0, 0, 0]);
        if let Some((off, count)) = logit_range {
            self.write_uniform(&self.uniforms.ln_final, [count as u32, off as u32, 0, 0]);
            self.write_lin_uniform(&self.uniforms.lin_head, count, SEM_VOCAB_PAD, DIM);
        }
        let mut batch = Batch::new(&self.device, &self.queue, &self.primed, "t2s-forward");
        let rows_u32 = rows as u32;
        let elem_add = ((rows * DIM) as u32).div_ceil(256);
        let elem_gelu = ((rows * FF_DIM) as u32).div_ceil(256);
        let elem_kv = ((rows * DIM) as u32).div_ceil(256);

        let prep = self
            .w8
            .as_ref()
            .filter(|_| precision == W8Precision::A8)
            .map(|w| &w.a8);
        for i in 0..T2S_LAYERS {
            batch.dispatch(&self._pipes.ln, &self.bgs.ln1[i], (rows_u32, 1, 1));
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_norm, (W8A8_NB_1280, rows_u32, 1));
            }
            let (qkv_bg, qkv_path) = self.linear_target(W8Slot::Qkv, i, precision);
            self.record_linear(&mut batch, rows, QKV_DIM, qkv_bg, qkv_path);
            batch.dispatch(&self._pipes.kv_write, &kv_bgs[i], (elem_kv, 1, 1));
            batch.dispatch(
                &self._pipes.attention,
                &attn_bgs[i],
                (HEADS as u32, rows_u32, 1),
            );
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_proj, (W8A8_NB_1280, rows_u32, 1));
            }
            let (proj_bg, proj_path) = self.linear_target(W8Slot::Proj, i, precision);
            self.record_linear(&mut batch, rows, DIM, proj_bg, proj_path);
            batch.dispatch(&self._pipes.add, &self.bgs.add, (elem_add, 1, 1));
            batch.dispatch(&self._pipes.ln, &self.bgs.ln2[i], (rows_u32, 1, 1));
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_norm, (W8A8_NB_1280, rows_u32, 1));
            }
            let (fc_bg, fc_path) = self.linear_target(W8Slot::Fc, i, precision);
            self.record_linear(&mut batch, rows, FF_DIM, fc_bg, fc_path);
            batch.dispatch(&self._pipes.gelu, &self.bgs.gelu, (elem_gelu, 1, 1));
            if let Some(a8) = prep {
                batch.dispatch(&a8.prep_row, &a8.prep_mlp, (W8A8_NB_5120, rows_u32, 1));
            }
            let (mlp_bg, mlp_path) = self.linear_target(W8Slot::Mlp, i, precision);
            self.record_linear(&mut batch, rows, DIM, mlp_bg, mlp_path);
            batch.dispatch(&self._pipes.add, &self.bgs.add, (elem_add, 1, 1));
        }
        batch.dispatch(&self._pipes.ln, &self.bgs.lnf, (rows_u32, 1, 1));
        if let Some((_, count)) = logit_range {
            batch.dispatch(&self._pipes.ln, &self.bgs.final_norm, (count as u32, 1, 1));
            let head_bg = self.head_bg.borrow();
            self.record_linear(
                &mut batch,
                count,
                SEM_VOCAB_PAD,
                &head_bg,
                LinearPath::Fp32,
            );
        }
        batch.finish();
        if let Some((src_row, dst_row)) = latent_copy {
            self.copy_f32(
                &self.scratch.hidden,
                src_row * DIM,
                &self.scratch.latent,
                dst_row * DIM,
                DIM,
            );
        }

        let hidden = if want_hidden {
            Some(download_f32(
                &self.device,
                &self.queue,
                &self.scratch.hidden,
                0,
                rows * DIM,
                READBACK,
            )?)
        } else {
            None
        };
        let logits = if let Some((_, count)) = logit_range {
            let logits_buf = self.logits_buf.borrow();
            Some(trim_logits_padded(
                download_f32(
                    &self.device,
                    &self.queue,
                    &logits_buf,
                    0,
                    count * SEM_VOCAB_PAD,
                    READBACK,
                )?,
                count,
            )?)
        } else {
            None
        };
        Ok(ForwardOutput { hidden, logits })
    }

    /// Teacher-forced forward from host-prepared embeddings `[rows, 1280]`.
    /// All 24 blocks, `ln_f`, `final_norm` and the semantic head run on the
    /// GPU; if `want_logits` is true, logits for all rows are returned.
    pub fn forward_embeds(
        &self,
        embeds: &[f32],
        rows: usize,
        want_logits: bool,
    ) -> Result<ForwardOutput> {
        if rows == 0 || rows > MAX_SEQ {
            bail!("t2s-gpu forward: rows {rows} outside 1..={MAX_SEQ}");
        }
        if embeds.len() != rows * DIM {
            bail!(
                "t2s-gpu forward: embeds has {} values, expected {rows}x{DIM}",
                embeds.len()
            );
        }
        self.queue
            .write_buffer(&self.scratch.x, 0, bytemuck::cast_slice(embeds));
        self.run_forward(
            rows,
            0,
            if want_logits { Some((0, rows)) } else { None },
            None,
            true,
            W8Precision::A32,
        )
    }

    /// Convenience: hidden after `ln_f` plus semantic logits for every row.
    pub fn forward(&self, embeds: &[f32], rows: usize) -> Result<ForwardOutput> {
        self.forward_embeds(embeds, rows, true)
    }

    /// `semantic_head(final_norm(hidden))` on the GPU with resident weights.
    pub fn logits(&self, hidden: &[f32], rows: usize) -> Result<Vec<f32>> {
        if rows == 0 || rows > MAX_SEQ {
            bail!("t2s-gpu logits: rows {rows} outside 1..={MAX_SEQ}");
        }
        if hidden.len() != rows * DIM {
            bail!(
                "t2s-gpu logits: hidden has {} values, expected {rows}x{DIM}",
                hidden.len()
            );
        }
        self.ensure_logits_capacity(rows)?;
        self.queue
            .write_buffer(&self.scratch.hidden, 0, bytemuck::cast_slice(hidden));
        self.write_uniform(&self.uniforms.ln_final, [rows as u32, 0, 0, 0]);
        self.write_lin_uniform(&self.uniforms.lin_head, rows, SEM_VOCAB_PAD, DIM);
        let mut batch = Batch::new(&self.device, &self.queue, &self.primed, "t2s-forward");
        batch.dispatch(&self._pipes.ln, &self.bgs.final_norm, (rows as u32, 1, 1));
        // The semantic head stays FP32 in every checkpoint; it is stored padded
        // to `SEM_VOCAB_PAD` so the tiled GEMM covers it.
        {
            let head_bg = self.head_bg.borrow();
            self.record_linear(
                &mut batch,
                rows,
                SEM_VOCAB_PAD,
                &head_bg,
                LinearPath::Fp32,
            );
        }
        batch.finish();
        let logits_buf = self.logits_buf.borrow();
        trim_logits_padded(
            download_f32(
                &self.device,
                &self.queue,
                &logits_buf,
                0,
                rows * SEM_VOCAB_PAD,
                READBACK,
            )?,
            rows,
        )
    }
}
