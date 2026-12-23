//! Native reader and shortest-path transducer for the WeText TN tables.
//! These vector/standard FSTs use UTF-8 byte labels, input-sorted arcs and
//! acyclic input-epsilon transitions. Other OpenFst formats are unsupported.
use anyhow::{ensure, Context, Result};
use std::{fs, path::Path};

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (bytes, tail) = self.0.split_at_checked(N).context("truncated FST")?;
        self.0 = tail;
        Ok(bytes.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn count(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.read()?).try_into()?)
    }
    fn weight(&mut self) -> Result<f32> {
        let w = f32::from_bits(self.u32()?);
        ensure!(w.is_finite() || w == f32::INFINITY, "invalid FST weight");
        Ok(w)
    }
}

struct State {
    first: usize,
    epsilon: usize,
    end: usize,
    final_cost: f32,
}
struct Arc {
    input: u8,
    output: u8,
    cost: f32,
    to: usize,
}
pub(crate) struct Fst {
    states: Vec<State>,
    arcs: Vec<Arc>,
    start: usize,
}

// Keep only one winning path per state. A path index of zero means empty.
#[derive(Copy, Clone)]
struct Best {
    cost: f32,
    path: usize,
}
impl Best {
    const NONE: Self = Self {
        cost: f32::INFINITY,
        path: 0,
    };
    fn relax(&mut self, prev: Self, arc: &Arc, paths: &mut Vec<(usize, u8)>) {
        let cost = prev.cost + arc.cost;
        if cost < self.cost {
            self.cost = cost;
            self.path = if arc.output == 0 {
                prev.path
            } else {
                paths.push((prev.path, arc.output));
                paths.len()
            };
        }
    }
}

impl Fst {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&bytes).with_context(|| format!("parse {}", path.display()))
    }
    pub(crate) fn from_bytes(bytes: &[u8], name: &str) -> Result<Self> {
        Self::parse(bytes).with_context(|| format!("parse {name}"))
    }
    fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader(bytes);
        ensure!(
            r.u32()? == 2125659606
                && r.u32()? == 6
                && &r.read::<6>()? == b"vector"
                && r.u32()? == 8
                && &r.read::<8>()? == b"standard",
            "unsupported FST format"
        );
        ensure!(
            r.u32()? == 2 && r.u32()? == 0,
            "unsupported FST version or flags"
        );
        r.read::<8>()?; // properties
        let start = r.count()?;
        let n = r.count()?;
        r.read::<8>()?; // vector FSTs store individual arc counts below
        ensure!(
            start < n && n <= r.0.len() / 12,
            "invalid FST start or state count"
        );
        let mut states = Vec::with_capacity(n);
        let mut arcs = Vec::with_capacity((r.0.len() - 12 * n) / 16);
        for _ in 0..n {
            let final_cost = r.weight()?;
            let count = r.count()?;
            ensure!(count <= r.0.len() / 16, "invalid FST arc count");
            let first = arcs.len();
            let mut epsilon = first;
            let mut last = 0;
            for _ in 0..count {
                let input = u8::try_from(r.u32()?)?;
                let output = u8::try_from(r.u32()?)?;
                let cost = r.weight()?;
                let to = r.u32()? as usize;
                ensure!(
                    to < n && input >= last && cost.is_finite(),
                    "invalid or unsorted FST arc"
                );
                last = input;
                if input == 0 {
                    epsilon += 1;
                }
                arcs.push(Arc {
                    input,
                    output,
                    cost,
                    to,
                });
            }
            states.push(State {
                first,
                epsilon,
                end: arcs.len(),
                final_cost,
            });
        }
        ensure!(r.0.is_empty(), "trailing FST data");
        Ok(Self {
            states,
            arcs,
            start,
        })
    }

    // Restrict the product graph to one input position at a time. Since all
    // epsilon arcs precede consuming arcs, DFS discovers next-position roots
    // in this layer's postorder. Reverse postorder preserves tie-breaking.
    pub(crate) fn apply(&self, input: &str) -> Result<String> {
        ensure!(!input.contains('\0'), "NUL is reserved for epsilon");
        let mut current = vec![Best::NONE; self.states.len()];
        let mut next = current.clone();
        current[self.start] = Best { cost: 0., path: 0 };
        let mut roots = vec![self.start];
        let mut color = vec![0u8; self.states.len()];
        let mut stack = Vec::new();
        let mut post = Vec::new();
        let mut paths = Vec::new();
        let mut winner = Best::NONE;
        for byte in input.bytes().map(Some).chain([None]) {
            for root in roots.drain(..) {
                if color[root] != 0 {
                    continue;
                }
                color[root] = 1;
                stack.push((root, self.states[root].first));
                while let Some((state, index)) = stack.last_mut() {
                    if *index == self.states[*state].epsilon {
                        color[*state] = 2;
                        post.push(*state);
                        stack.pop();
                        continue;
                    }
                    let to = self.arcs[*index].to;
                    *index += 1;
                    ensure!(color[to] != 1, "cycle in FST epsilon transitions");
                    if color[to] == 0 {
                        color[to] = 1;
                        stack.push((to, self.states[to].first));
                    }
                }
            }
            for id in post.drain(..).rev() {
                color[id] = 0;
                let prev = current[id];
                let state = &self.states[id];
                for arc in &self.arcs[state.first..state.epsilon] {
                    current[arc.to].relax(prev, arc, &mut paths);
                }
                if let Some(b) = byte {
                    let row = &self.arcs[state.epsilon..state.end];
                    let offset = row.partition_point(|a| a.input < b);
                    let base = roots.len();
                    // Equal-cost parallel arcs must retain the file's order.
                    for arc in row[offset..].iter().take_while(|a| a.input == b) {
                        next[arc.to].relax(prev, arc, &mut paths);
                        roots.push(arc.to);
                    }
                    roots[base..].reverse();
                } else if prev.cost + state.final_cost < winner.cost {
                    winner = Best {
                        cost: prev.cost + state.final_cost,
                        path: prev.path,
                    };
                }
                current[id] = Best::NONE;
            }
            roots.reverse();
            std::mem::swap(&mut current, &mut next);
        }
        let mut bytes = Vec::new();
        let mut index = winner.path;
        while index > 0 {
            let (prev, b) = paths[index - 1];
            bytes.push(b);
            index = prev;
        }
        bytes.reverse();
        Ok(String::from_utf8(bytes)?)
    }
}

#[test]
fn invalid_headers_are_rejected() {
    assert!(Fst::parse(b"").is_err());
    assert!(Fst::parse(&[0; 128]).is_err());
}
