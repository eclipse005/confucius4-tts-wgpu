//! Readers for the oracle dumps the parity tests compare against.
//!
//! The Python reference writes `.npy` files (numpy.save 1.0, C order, f32) from
//! `tests/oracle/dump.py`; every stage of this port is validated by loading the
//! same file and comparing element-wise. `C4_GOLDEN` points at the dump
//! directory; tests skip when it is unset so a plain `cargo test` needs no
//! checkpoints.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// One `.npy` payload: shape plus the f32 values in C order.
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Npy {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DType {
    F32,
    F64,
    I64,
    Bool,
}

pub fn read_npy(path: &Path) -> Result<Npy> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("not an npy file: {}", path.display());
    }
    let major = bytes[6];
    let (hdr_len, off) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[off..off + hdr_len])
        .with_context(|| format!("{}: npy header is not utf-8", path.display()))?;
    let descr = extract(header, "'descr': '")?;
    let fortran = extract(header, "'fortran_order': ")?;
    if fortran.trim() != "False" {
        bail!("{}: fortran-order npy is not supported", path.display());
    }
    let shape_text = {
        let start = header
            .find("'shape':")
            .with_context(|| format!("{}: npy header lacks shape", path.display()))?
            + "'shape':".len();
        let rest = &header[start..];
        let open = rest.find('(').context("npy shape: no '('")?;
        let close = rest.find(')').context("npy shape: no ')'")?;
        rest[open + 1..close].to_string()
    };
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().context("npy shape component"))
        .collect::<Result<_>>()?;
    let dtype = match descr.as_str() {
        "<f4" => DType::F32,
        "<f8" => DType::F64,
        "<i8" => DType::I64,
        "|b1" => DType::Bool,
        other => bail!("{}: unsupported npy dtype {other}", path.display()),
    };
    let payload = &bytes[off + hdr_len..];
    let data = match dtype {
        DType::F32 => payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        DType::F64 => payload
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        DType::I64 => payload
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        DType::Bool => payload.iter().map(|&b| b as f32).collect(),
    };
    Ok(Npy { shape, data })
}

fn extract<'a>(header: &'a str, key: &'a str) -> Result<String> {
    let start = header
        .find(key)
        .with_context(|| format!("header missing {key}"))?
        + key.len();
    let rest = &header[start..];
    let end = rest
        .find([',', '}'])
        .with_context(|| format!("unterminated {key}"))?;
    Ok(rest[..end]
        .trim()
        .trim_matches('\'')
        .trim_matches('"')
        .to_string())
}

/// The dump directory (`C4_GOLDEN`), or `None` when the tests should skip.
pub fn dir() -> Option<PathBuf> {
    let dir = std::env::var_os("C4_GOLDEN")?;
    let path = PathBuf::from(dir);
    path.is_dir().then_some(path)
}

/// `$C4_GOLDEN/<name>.npy`, with a skip-friendly error.
pub fn load(name: &str) -> Result<Option<Npy>> {
    let Some(dir) = dir() else { return Ok(None) };
    let path = dir.join(format!("{name}.npy"));
    if !path.is_file() {
        return Ok(None);
    }
    Ok(Some(read_npy(&path)?))
}

/// Compare two f32 buffers: max absolute, max relative, and relative L2 norm.
pub fn compare(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    let (max_abs, max_rel) = diff(got, want);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in got.iter().zip(want) {
        let d = (*a as f64) - (*b as f64);
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    let l2 = if den > 0.0 { (num / den).sqrt() as f32 } else { 0.0 };
    (max_abs, max_rel, l2)
}

/// Compare two f32 buffers: max absolute and relative error.
pub fn diff(got: &[f32], want: &[f32]) -> (f32, f32) {
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let abs = (a - b).abs();
        max_abs = max_abs.max(abs);
        let scale = a.abs().max(b.abs());
        if scale > 1e-6 {
            max_rel = max_rel.max(abs / scale);
        }
    }
    (max_abs, max_rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_golden_dir_is_a_skip() {
        if dir().is_none() {
            assert!(load("anything").unwrap().is_none());
        }
    }
}
