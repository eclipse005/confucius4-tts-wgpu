use anyhow::{bail, Context, Result};

use super::*;
use crate::config::T2S_LAYERS;
use crate::gpu::bindings::{make_bind_group, make_bind_group_arrays, ArrayBinding};
use crate::gpu::buffers::{storage_buffer, uniform_buffer};

fn beam_kv_buffer<'a>(
    base: &'a [KvBuffers],
    extra: &'a [BeamKvSlot],
    slot: usize,
    layer: usize,
    is_value: bool,
) -> &'a wgpu::Buffer {
    if slot == 0 {
        if is_value {
            &base[layer].v
        } else {
            &base[layer].k
        }
    } else if is_value {
        &extra[slot - 1].v[layer]
    } else {
        &extra[slot - 1].k[layer]
    }
}

/// Map each new logical beam to a physical KV slot. The first child of each
/// old physical parent keeps its slot; duplicate children take unused slots
/// that are not parents of any new beam. Permutations therefore need no copies.
pub(super) fn plan_beam_slots(current: &[usize], parents: &[usize]) -> Result<BeamSlotPlan> {
    let nb = current.len();
    if !(2..=4).contains(&nb) || parents.len() != nb {
        bail!(
            "t2s sampled beam slot map: {} current slots for {} parents",
            current.len(),
            parents.len()
        );
    }
    let mut seen = [false; 4];
    for &slot in current {
        if slot >= nb || seen[slot] {
            bail!("t2s sampled beam slot map: current mapping is not a permutation: {current:?}");
        }
        seen[slot] = true;
    }
    if parents.iter().any(|&p| p >= nb) {
        bail!("t2s sampled beam slot map: parent index outside 0..{nb}: {parents:?}");
    }

    // Reserve every parent before assigning free slots to its siblings.
    let mut next = Vec::with_capacity(nb);
    let mut copies = Vec::new();
    let mut free = (0..nb).filter(|slot| !parents.iter().any(|&p| current[p] == *slot));
    for &parent in parents {
        let src = current[parent];
        if next.contains(&src) {
            let dst = free.next().context("no free KV slot for duplicate beam")?;
            copies.push((src, dst));
            next.push(dst);
        } else {
            next.push(src);
        }
    }
    Ok(BeamSlotPlan { next, copies })
}

impl T2sGpu {
    pub(super) fn allocate_extra_beam_kv(
        &self,
        extra_slots: usize,
        capacity: usize,
    ) -> Result<Vec<BeamKvSlot>> {
        if capacity == 0 || capacity > MAX_SEQ {
            bail!("t2s sampled beam: invalid KV capacity {capacity}");
        }
        let elems = capacity
            .checked_mul(DIM)
            .context("t2s sampled beam: KV element count overflow")?;
        let mut slots = Vec::with_capacity(extra_slots);
        for slot in 0..extra_slots {
            let label_slot = slot + 1;
            let uniform = uniform_buffer(&self.device, &format!("t2s.beam{label_slot}.u.kv_attn"));
            let mut k = Vec::with_capacity(T2S_LAYERS);
            let mut v = Vec::with_capacity(T2S_LAYERS);
            let mut kv_bgs = Vec::with_capacity(T2S_LAYERS);
            let mut attn_bgs = Vec::with_capacity(T2S_LAYERS);
            for layer in 0..T2S_LAYERS {
                let k_buf = storage_buffer(
                    &self.device,
                    elems,
                    &format!("t2s.beam{label_slot}.kv.{layer}.k"),
                );
                let v_buf = storage_buffer(
                    &self.device,
                    elems,
                    &format!("t2s.beam{label_slot}.kv.{layer}.v"),
                );
                let kv_bg = make_bind_group(
                    &self.device,
                    &self.kv_bgl,
                    &format!("t2s.beam{label_slot}.bg.kv.{layer}"),
                    &[&uniform, &self.scratch.qkv, &k_buf, &v_buf],
                );
                let attn_bg = make_bind_group(
                    &self.device,
                    &self.attn_bgl,
                    &format!("t2s.beam{label_slot}.bg.attn.{layer}"),
                    &[
                        &uniform,
                        &self.scratch.qkv,
                        &k_buf,
                        &v_buf,
                        &self.scratch.attn,
                    ],
                );
                k.push(k_buf);
                v.push(v_buf);
                kv_bgs.push(kv_bg);
                attn_bgs.push(attn_bg);
            }
            slots.push(BeamKvSlot {
                k,
                v,
                uniform,
                kv_bgs,
                attn_bgs,
            });
        }
        Ok(slots)
    }

    /// Build the per-layer bind groups that expose every beam's physical KV
    /// slot as a four-element binding array. Missing slots alias slot 0 and are
    /// never selected by the packed slot map.
    pub(super) fn build_beam_groups(
        &self,
        extra: &[BeamKvSlot],
        nb: usize,
    ) -> Result<Option<BeamKvGroups>> {
        if !(2..=4).contains(&nb) || extra.len() + 1 < nb {
            bail!(
                "t2s sampled beam groups: {nb} beams for {} extra KV slots",
                extra.len()
            );
        }
        let Some(attn_beam_bgl) = &self.attn_beam_bgl else {
            return Ok(None);
        };
        let mut attn_bgs = Vec::with_capacity(T2S_LAYERS);
        for layer in 0..T2S_LAYERS {
            let mut ks: Vec<&wgpu::Buffer> = Vec::with_capacity(4);
            let mut vs: Vec<&wgpu::Buffer> = Vec::with_capacity(4);
            for slot in 0..4 {
                if slot == 0 {
                    ks.push(&self._kv[layer].k);
                    vs.push(&self._kv[layer].v);
                } else if slot < nb {
                    ks.push(&extra[slot - 1].k[layer]);
                    vs.push(&extra[slot - 1].v[layer]);
                } else {
                    ks.push(&self._kv[layer].k);
                    vs.push(&self._kv[layer].v);
                }
            }
            attn_bgs.push(make_bind_group_arrays(
                &self.device,
                attn_beam_bgl,
                &format!("t2s.beam.bg.attn.{layer}"),
                &[
                    ArrayBinding::Single(&self.beam_params),
                    ArrayBinding::Single(&self.scratch.qkv),
                    ArrayBinding::Array(&ks),
                    ArrayBinding::Array(&vs),
                    ArrayBinding::Single(&self.scratch.attn),
                ],
            ));
        }
        Ok(Some(BeamKvGroups { attn_bgs }))
    }

    /// Grow one physical slot at a time. Logical beam order stays unchanged.
    pub(super) fn grow_beam_kv(
        &self,
        slots: &mut [BeamKvSlot],
        rows: usize,
        capacity: usize,
    ) -> Result<()> {
        let bytes = (rows * DIM * size_of::<f32>()) as u64;
        for slot in slots {
            let next = self.allocate_extra_beam_kv(1, capacity)?.remove(0);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let old = slot.k.iter().chain(&slot.v);
            let new = next.k.iter().chain(&next.v);
            for (src, dst) in old.zip(new) {
                encoder.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
            }
            self.queue.submit([encoder.finish()]);
            *slot = next;
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow::anyhow!("grow beam cache: {e:?}"))?;
        }
        Ok(())
    }

    pub(super) fn copy_beam_prefix_to_extras(
        &self,
        extra: &[BeamKvSlot],
        rows: usize,
    ) -> Result<()> {
        if rows == 0 || rows > MAX_SEQ {
            bail!("t2s sampled beam: invalid prefix copy rows {rows}");
        }
        if extra.is_empty() {
            return Ok(());
        }
        let bytes = rows
            .checked_mul(DIM)
            .and_then(|n| n.checked_mul(4))
            .context("t2s sampled beam: prefix copy size overflow")? as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("t2s-beam-kv-prefill"),
            });
        for slot in extra {
            for layer in 0..T2S_LAYERS {
                encoder.copy_buffer_to_buffer(&self._kv[layer].k, 0, &slot.k[layer], 0, bytes);
                encoder.copy_buffer_to_buffer(&self._kv[layer].v, 0, &slot.v[layer], 0, bytes);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Copy each new running beam's KV rows `0..rows` from its parent slot.
    /// The parent mapping may duplicate slots or contain cycles, so old slot
    /// contents are staged through the idle `scratch.fc` buffer first.
    #[cfg(test)]
    pub(super) fn reorder_beam_kv(
        &self,
        extra: &[BeamKvSlot],
        parents: &[usize],
        rows: usize,
    ) -> Result<()> {
        let nb = parents.len();
        if nb == 0 || nb > extra.len() + 1 {
            bail!(
                "t2s sampled beam reorder: {} parents for {} extra slots",
                parents.len(),
                extra.len()
            );
        }
        if parents.iter().any(|&p| p >= nb) {
            bail!("t2s sampled beam reorder: parent index outside 0..{nb}: {parents:?}");
        }
        if rows == 0 || rows > MAX_SEQ {
            bail!("t2s sampled beam reorder: invalid rows {rows}");
        }
        if parents.iter().enumerate().all(|(dst, &src)| dst == src) {
            return Ok(());
        }
        let total = nb
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(DIM))
            .context("t2s sampled beam reorder: temp size overflow")?;
        let temp_cap = MAX_SEQ * FF_DIM;
        if total > temp_cap {
            bail!(
                "t2s sampled beam reorder: {nb}x{rows} rows need {total} f32 temp, capacity {temp_cap}"
            );
        }
        let bytes = rows
            .checked_mul(DIM)
            .and_then(|n| n.checked_mul(4))
            .context("t2s sampled beam reorder: copy size overflow")? as u64;
        let temp = &self.scratch.fc;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("t2s-beam-kv-reorder"),
            });
        for layer in 0..T2S_LAYERS {
            for is_value in [false, true] {
                for src_slot in 0..nb {
                    let temp_off = (src_slot * rows * DIM * 4) as u64;
                    let src = beam_kv_buffer(&self._kv, extra, src_slot, layer, is_value);
                    encoder.copy_buffer_to_buffer(src, 0, temp, temp_off, bytes);
                }
                for dst_slot in 0..nb {
                    let temp_off = (parents[dst_slot] * rows * DIM * 4) as u64;
                    let dst = beam_kv_buffer(&self._kv, extra, dst_slot, layer, is_value);
                    encoder.copy_buffer_to_buffer(temp, temp_off, dst, 0, bytes);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Copy only the generated suffix rows from surviving parent slots into
    /// unused duplicate-child slots. Sources and destinations are disjoint, so
    /// direct slot-to-slot copies need no staging buffer.
    pub(super) fn copy_beam_suffix(
        &self,
        extra: &[BeamKvSlot],
        copies: &[(usize, usize)],
        start_rows: usize,
        cur_len: usize,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        if start_rows > cur_len || cur_len > MAX_SEQ {
            bail!("t2s sampled beam suffix copy: invalid rows {start_rows}..{cur_len}");
        }
        let rows = cur_len - start_rows;
        if rows == 0 {
            return Ok(());
        }
        let nb = extra.len() + 1;
        for &(src, dst) in copies {
            if src >= nb || dst >= nb || src == dst {
                bail!(
                    "t2s sampled beam suffix copy: invalid slot pair ({src}, {dst}) for {nb} slots"
                );
            }
        }
        let bytes = rows
            .checked_mul(DIM)
            .and_then(|n| n.checked_mul(4))
            .context("t2s sampled beam suffix copy: size overflow")? as u64;
        let offset = start_rows
            .checked_mul(DIM)
            .and_then(|n| n.checked_mul(4))
            .context("t2s sampled beam suffix copy: offset overflow")? as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("t2s-beam-kv-suffix"),
            });
        for layer in 0..T2S_LAYERS {
            for is_value in [false, true] {
                for &(src_slot, dst_slot) in copies {
                    let src = beam_kv_buffer(&self._kv, extra, src_slot, layer, is_value);
                    let dst = beam_kv_buffer(&self._kv, extra, dst_slot, layer, is_value);
                    encoder.copy_buffer_to_buffer(src, offset, dst, offset, bytes);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
