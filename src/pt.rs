//! Minimal reader for torch `.pt` / `.bin` files.
//!
//! Every checkpoint the reference loads through `torch.load` is a ZIP archive
//! whose `data.pkl` pickles the object and whose `data/<key>` entries hold the
//! raw little-endian storages. This module parses exactly that subset:
//! `torch.save(state_dict)`, `torch.save({"generator": state_dict})` and
//! `torch.save({"mean": tensor, "var": tensor})`, all written with pickle
//! protocol 2 by torch 2.x. Non-float tensors (`num_batches_tracked`) are
//! parsed and dropped: none of the inference graphs read them.
//!
//! Keeping this reader is what preserves the port's "no Python, no torch"
//! property while still consuming the published checkpoints unchanged.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// One float tensor recovered from the archive, C-contiguous, f32.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DType {
    F32,
    F64,
    F16,
    I64,
    Bool,
}

/// A tensor reference recovered from the pickle.
#[derive(Debug, Clone)]
struct TensorRef {
    storage_key: String,
    dtype: DType,
    offset: u64,
    sizes: Vec<u64>,
    strides: Vec<u64>,
}

#[derive(Debug, Clone)]
struct StorageRef {
    key: String,
    dtype: DType,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // the pickle value model; not every variant is read
enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Val>),
    List(Vec<Val>),
    Dict(Vec<(Val, Val)>),
    Global(String),
    Storage(Box<StorageRef>),
    Tensor(Box<TensorRef>),
}

impl Val {
    fn dict_get(&self, key: &str) -> Option<&Val> {
        if let Val::Dict(entries) = self {
            for (k, v) in entries {
                if let Val::Str(s) = k {
                    if s == key {
                        return Some(v);
                    }
                }
            }
        }
        None
    }
}

/// Stack machine for the pickle subset torch writes.
struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Val>,
    marks: Vec<usize>,
    memo: Vec<Option<Val>>,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: Vec::new(),
        }
    }

    fn le_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn le_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn le_i32(&mut self) -> Result<i32> {
        Ok(self.le_u32()? as i32)
    }

    fn le_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// BINFLOAT is big-endian in the pickle spec.
    fn be_f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).context("pickle ended")?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("pickle length")?;
        if end > self.data.len() {
            bail!(
                "pickle wants {n} bytes at {} of {}",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn line(&mut self) -> Result<&'a [u8]> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            bail!("unterminated pickle line");
        }
        let s = &self.data[start..self.pos];
        self.pos += 1;
        Ok(s)
    }

    fn pop(&mut self) -> Result<Val> {
        self.stack.pop().context("pickle stack underflow")
    }

    fn pop_mark(&mut self) -> Result<Vec<Val>> {
        let m = self.marks.pop().context("pickle mark underflow")?;
        if m > self.stack.len() {
            bail!("pickle mark out of range");
        }
        Ok(self.stack.split_off(m))
    }

    fn parse_storage(v: &Val) -> Result<StorageRef> {
        if let Val::Storage(s) = v {
            return Ok((**s).clone());
        }
        let tuple = match v {
            Val::Tuple(t) => t,
            other => bail!("expected a storage tuple, got {other:?}"),
        };
        if tuple.len() < 3 {
            bail!("storage tuple has {} entries", tuple.len());
        }
        let key = match &tuple[2] {
            Val::Str(s) => s.clone(),
            other => bail!("storage key is {other:?}"),
        };
        let dtype = match &tuple[1] {
            Val::Global(g) if g.ends_with("FloatStorage") => DType::F32,
            Val::Global(g) if g.ends_with("DoubleStorage") => DType::F64,
            Val::Global(g) if g.ends_with("HalfStorage") => DType::F16,
            Val::Global(g) if g.ends_with("LongStorage") => DType::I64,
            Val::Global(g) if g.ends_with("BoolStorage") => DType::Bool,
            other => bail!("unsupported storage type {other:?}"),
        };
        Ok(StorageRef { key, dtype })
    }

    fn rebuild_tensor(args: &[Val]) -> Result<Val> {
        let storage = match args.first() {
            Some(v) => Self::parse_storage(v)?,
            None => bail!("tensor rebuild without a storage"),
        };
        let offset = match args.get(1) {
            Some(Val::Int(n)) => *n as u64,
            _ => 0,
        };
        let sizes = match args.get(2) {
            Some(Val::Tuple(t)) => t
                .iter()
                .map(|v| match v {
                    Val::Int(n) => Ok(*n as u64),
                    other => bail!("tensor size is {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let strides = match args.get(3) {
            Some(Val::Tuple(t)) => t
                .iter()
                .map(|v| match v {
                    Val::Int(n) => Ok(*n as u64),
                    other => bail!("tensor stride is {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        Ok(Val::Tensor(Box::new(TensorRef {
            storage_key: storage.key,
            dtype: storage.dtype,
            offset,
            sizes,
            strides,
        })))
    }

    fn run(&mut self) -> Result<Val> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    let _proto = self.u8()?;
                }
                0x95 => {
                    // FRAME: length-prefixed block, nothing to do.
                    let _n = self.le_u64()?;
                }
                b'c' => {
                    let module = self.line()?.to_vec();
                    let name = self.line()?.to_vec();
                    let full = format!(
                        "{}.{}",
                        String::from_utf8_lossy(&module),
                        String::from_utf8_lossy(&name)
                    );
                    self.stack.push(Val::Global(full));
                }
                b'X' => {
                    let n = self.le_u32()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                0x8d => {
                    let n = self.le_u64()? as usize;
                    let s = String::from_utf8(self.take(n)?.to_vec()).context("pickle string")?;
                    self.stack.push(Val::Str(s));
                }
                b'B' => {
                    let n = self.le_u32()? as usize;
                    let bytes = self.take(n)?.to_vec();
                    self.stack.push(Val::Bytes(bytes));
                }
                b'K' => {
                    let v = self.u8()? as i64;
                    self.stack.push(Val::Int(v));
                }
                b'M' => {
                    let v = self.le_u16()?;
                    self.stack.push(Val::Int(v as i64));
                }
                b'J' => {
                    let v = self.le_i32()?;
                    self.stack.push(Val::Int(v as i64));
                }
                0x8a => {
                    let n = self.u8()? as usize;
                    let bytes = self.take(n)?;
                    let mut v: i64 = if bytes.last().map(|b| b & 0x80 != 0).unwrap_or(false) {
                        -1
                    } else {
                        0
                    };
                    for (i, b) in bytes.iter().enumerate() {
                        v |= (*b as i64) << (8 * i);
                    }
                    self.stack.push(Val::Int(v));
                }
                b'G' => {
                    let v = self.be_f64()?;
                    self.stack.push(Val::Float(v));
                }
                b'(' => self.marks.push(self.stack.len()),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Val::Tuple(items));
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(Val::Tuple(vec![a, b, c]));
                }
                b')' => self.stack.push(Val::Tuple(Vec::new())),
                b']' => self.stack.push(Val::List(Vec::new())),
                b'}' => self.stack.push(Val::Dict(Vec::new())),
                0x89 => self.stack.push(Val::Bool(true)),
                0x88 => self.stack.push(Val::Bool(false)),
                b'N' => self.stack.push(Val::None),
                b'q' => {
                    let idx = self.u8()? as usize;
                    let v = self.stack.last().cloned().context("BINPUT on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b'r' => {
                    let idx = self.le_u32()? as usize;
                    let v = self
                        .stack
                        .last()
                        .cloned()
                        .context("LONG_BINPUT on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b'h' => {
                    let idx = self.u8()? as usize;
                    let v = self.memo.get(idx).cloned().flatten().context("memo miss")?;
                    self.stack.push(v);
                }
                b'j' => {
                    let idx = self.le_u32()? as usize;
                    let v = self.memo.get(idx).cloned().flatten().context("memo miss")?;
                    self.stack.push(v);
                }
                0x94 => {
                    // MEMOIZE: store the top of stack under the next index.
                    let idx = self.memo.len();
                    let v = self.stack.last().cloned().context("MEMOIZE on empty stack")?;
                    self.memo_put_at(idx, v);
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    if let Some(Val::Dict(entries)) = self.stack.last_mut() {
                        entries.push((k, v));
                    } else {
                        bail!("SETITEM on a non-dict");
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        bail!("SETITEMS with an odd number of values");
                    }
                    if let Some(Val::Dict(entries)) = self.stack.last_mut() {
                        for pair in items.chunks(2) {
                            entries.push((pair[0].clone(), pair[1].clone()));
                        }
                    } else {
                        bail!("SETITEMS on a non-dict");
                    }
                }
                b'Q' => {
                    let v = self.pop()?;
                    self.stack.push(Val::Storage(Box::new(Self::parse_storage(&v)?)));
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let g = match &func {
                        Val::Global(g) => g.clone(),
                        other => bail!("REDUCE on {other:?}"),
                    };
                    if g.ends_with("_rebuild_tensor_v2") || g.ends_with("_rebuild_tensor") {
                        let args = match args {
                            Val::Tuple(t) => t,
                            other => bail!("rebuild args are {other:?}"),
                        };
                        let t = Self::rebuild_tensor(&args)?;
                        self.stack.push(t);
                    } else if g.ends_with("OrderedDict") {
                        // `torch.save(state_dict)` stores collections.OrderedDict;
                        // the value only needs to be a SETITEMS target.
                        self.stack.push(Val::Dict(Vec::new()));
                    } else if g.ends_with("torch.Size") {
                        self.stack.push(args);
                    } else {
                        // Unknown constructor: keep a tuple so SETITEMS/BUILD that
                        // follow still have a value to attach to.
                        self.stack.push(Val::Tuple(Vec::new()));
                    }
                }
                b'b' => {
                    // BUILD: state applies to the object below; the only state
                    // torch attaches here is the backward-hooks dict.
                    self.pop()?;
                }
                b'.' => break,
                other => bail!(
                    "unsupported pickle opcode 0x{other:02x} at {}",
                    self.pos - 1
                ),
            }
        }
        self.stack.pop().context("empty pickle")
    }

    fn memo_put_at(&mut self, idx: usize, v: Val) {
        if self.memo.len() <= idx {
            self.memo.resize(idx + 1, None);
        }
        self.memo[idx] = Some(v);
    }
}

// ---------------------------------------------------------------------------
// ZIP (stored entries only, which is what torch writes)
// ---------------------------------------------------------------------------

struct ZipEntry {
    name: String,
    offset: usize,
    size: usize,
    method: u16,
}

fn rd_u16(data: &[u8], off: usize) -> Result<u16> {
    let s = data.get(off..off + 2).context("truncated ZIP field")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(data: &[u8], off: usize) -> Result<u32> {
    let s = data.get(off..off + 4).context("truncated ZIP field")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_zip(data: &[u8]) -> Result<Vec<ZipEntry>> {
    if data.len() < 22 {
        bail!("not a ZIP file ({} bytes)", data.len());
    }
    let mut eocd = None;
    for i in (0..=data.len() - 22).rev() {
        if data[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd = Some(i);
            break;
        }
    }
    let eocd = eocd.context("not a ZIP file (no end-of-central-directory)")?;
    let count = rd_u16(data, eocd + 10)? as usize;
    let mut cd = rd_u32(data, eocd + 16)? as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if data.get(cd..cd + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            bail!("bad ZIP central directory");
        }
        let method = rd_u16(data, cd + 10)?;
        let size = rd_u32(data, cd + 20)? as usize;
        let name_len = rd_u16(data, cd + 28)? as usize;
        let extra_len = rd_u16(data, cd + 30)? as usize;
        let comment_len = rd_u16(data, cd + 32)? as usize;
        let local = rd_u32(data, cd + 42)? as usize;
        let name = String::from_utf8_lossy(
            data.get(cd + 46..cd + 46 + name_len)
                .context("ZIP entry name is out of bounds")?,
        )
        .into_owned();
        let l_name = rd_u16(data, local + 26)? as usize;
        let l_extra = rd_u16(data, local + 28)? as usize;
        let payload = local
            .checked_add(30 + l_name + l_extra)
            .context("ZIP local header overflow")?;
        entries.push(ZipEntry {
            name,
            offset: payload,
            size,
            method,
        });
        cd += 46 + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

fn entry_bytes<'a>(data: &'a [u8], e: &ZipEntry) -> Result<&'a [u8]> {
    if e.method != 0 {
        bail!(
            "{} is compressed (method {}); torch.save writes stored entries, so this \
             file came from another tool",
            e.name,
            e.method
        );
    }
    let end = e.offset.checked_add(e.size).context("ZIP entry size")?;
    data.get(e.offset..end)
        .with_context(|| format!("ZIP entry {} is out of bounds", e.name))
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

fn elem_size(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I64 => 4,
        DType::F64 => 8,
        DType::F16 => 2,
        DType::Bool => 1,
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let f = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f)
}

struct Archive {
    data: Vec<u8>,
    entries: Vec<ZipEntry>,
}

impl Archive {
    fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("open {}", path.display()))?;
        if !data.starts_with(b"PK\x03\x04") {
            bail!(
                "{} is a legacy (pre-1.6) torch pickle; re-save it with torch.save on \
                 torch >= 1.6 to get the ZIP format",
                path.display()
            );
        }
        let entries = read_zip(&data)?;
        Ok(Self { data, entries })
    }

    fn entry(&self, name: &str) -> Option<&ZipEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    fn pickle(&self) -> Result<&[u8]> {
        let pkl = self
            .entries
            .iter()
            .find(|e| e.name.ends_with("data.pkl"))
            .context("no data.pkl in the archive")?;
        entry_bytes(&self.data, pkl)
    }

    fn prefix(&self) -> String {
        self.entries
            .iter()
            .find(|e| e.name.ends_with("data.pkl"))
            .map(|e| e.name.strip_suffix("data.pkl").unwrap_or("").to_string())
            .unwrap_or_default()
    }
}

/// Decode one tensor reference into f32, rejecting non-contiguous views.
fn decode_tensor(data: &[u8], entries: &[ZipEntry], prefix: &str, t: &TensorRef) -> Result<TensorData> {
    if !t.sizes.is_empty() && !t.strides.is_empty() {
        let mut expected = vec![1u64; t.sizes.len()];
        for i in (0..t.sizes.len().saturating_sub(1)).rev() {
            expected[i] = expected[i + 1] * t.sizes[i + 1];
        }
        if t.strides != expected {
            bail!(
                "non-contiguous tensor (strides {:?}, expected {:?}); call .contiguous() \
                 before torch.save",
                t.strides,
                expected
            );
        }
    }
    let name = format!("{prefix}data/{}", t.storage_key);
    let storage = entries
        .iter()
        .find(|e| e.name == name)
        .with_context(|| format!("archive has no storage entry data/{}", t.storage_key))?;
    let bytes = entry_bytes(data, storage)?;
    let numel = t.sizes.iter().product::<u64>() as usize;
    let elem = elem_size(t.dtype);
    let start = t.offset as usize * elem;
    let raw = bytes
        .get(start..start + numel * elem)
        .context("storage is too short for the tensor")?;
    let data = match t.dtype {
        DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        DType::F64 => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            })
            .collect(),
        DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        DType::I64 | DType::Bool => Vec::new(),
    };
    Ok(TensorData {
        shape: t.sizes.iter().map(|&s| s as usize).collect(),
        data,
    })
}

/// Flatten a pickled value into `name -> TensorData`, descending into any
/// outer dict (the `{"generator": ...}` wrapper bigvgan uses).
fn collect(value: &Val, prefix: &str, archive: &Archive, out: &mut BTreeMap<String, TensorData>) -> Result<()> {
    match value {
        Val::Tensor(t) => {
            let decoded = decode_tensor(&archive.data, &archive.entries, &archive.prefix(), t)?;
            if !decoded.data.is_empty() || decoded.shape.iter().product::<usize>() == 0 {
                out.insert(prefix.to_string(), decoded);
            }
            Ok(())
        }
        Val::Dict(entries) => {
            for (k, v) in entries {
                let name = match k {
                    Val::Str(s) => s.clone(),
                    other => bail!("state dict key is {other:?}"),
                };
                let full = if prefix.is_empty() {
                    name
                } else {
                    format!("{prefix}.{name}")
                };
                // A dict of state dicts (bigvgan's `generator`) is unwrapped one
                // level: the inner keys keep their own names.
                if matches!(v, Val::Dict(_)) && prefix.is_empty() {
                    collect(v, "", archive, out)?;
                } else {
                    collect(v, &full, archive, out)?;
                }
            }
            Ok(())
        }
        Val::Tuple(items) if items.is_empty() => Ok(()),
        other => bail!("archive root holds {other:?}, not a tensor or a dict of tensors"),
    }
}

/// Load a whole `torch.save`d state dict.
pub fn load_state_dict(path: &Path) -> Result<BTreeMap<String, TensorData>> {
    let archive = Archive::open(path)?;
    let pickle = archive.pickle()?;
    let value = Unpickler::new(pickle).run().with_context(|| {
        format!(
            "{}: parse the tensor pickle (only torch.save of a tensor or a dict \
             of tensors is supported)",
            path.display()
        )
    })?;
    let mut out = BTreeMap::new();
    collect(&value, "", &archive, &mut out)?;
    if out.is_empty() {
        bail!("{} holds no float tensors", path.display());
    }
    Ok(out)
}

/// Load a dict of one-dimensional tensors (`wav2vec2bert_stats.pt`).
pub fn load_stats(path: &Path) -> Result<BTreeMap<String, Vec<f32>>> {
    Ok(load_state_dict(path)?
        .into_iter()
        .map(|(k, v)| (k, v.data))
        .collect())
}

/// Load the first tensor of a `.pt` file (single-tensor saves).
pub fn load_tensor(path: &Path) -> Result<Vec<f32>> {
    let archive = Archive::open(path)?;
    let pickle = archive.pickle()?;
    let value = Unpickler::new(pickle).run()?;
    match &value {
        Val::Tensor(t) => Ok(decode_tensor(&archive.data, &archive.entries, &archive.prefix(), t)?.data),
        Val::Dict(_) => {
            let mut all = BTreeMap::new();
            collect(&value, "", &archive, &mut all)?;
            all.into_values()
                .next()
                .map(|t| t.data)
                .context("dict without a tensor")
        }
        other => bail!("{} holds {other:?}, not a tensor", path.display()),
    }
}
