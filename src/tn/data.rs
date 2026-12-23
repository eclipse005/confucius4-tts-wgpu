//! Compressed normalization data embedded in the binary.
//!
//! The blobs in `assets/tn/` are gzip-compressed normalization tables
//! decompressed lazily, one language at a time, so no `models/tn` directory
//! is needed at runtime.
use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use std::io::Read;

const DIGITS: &[u8] = include_bytes!("../../assets/tn/digits.json.gz");
const JA: &[u8] = include_bytes!("../../assets/tn/ja.json.gz");
const REGIONS: &[u8] = include_bytes!("../../assets/tn/regions.bin.gz");
const EN_TAGGER: &[u8] = include_bytes!("../../assets/tn/en/tagger.fst.gz");
const EN_VERBALIZER: &[u8] = include_bytes!("../../assets/tn/en/verbalizer.fst.gz");
const ZH_TAGGER: &[u8] = include_bytes!("../../assets/tn/zh/tagger.fst.gz");
const ZH_VERBALIZER: &[u8] = include_bytes!("../../assets/tn/zh/verbalizer.fst.gz");

fn unpack(bytes: &[u8], name: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .with_context(|| format!("decompress embedded normalization data {name}"))?;
    Ok(out)
}

pub(super) fn digits() -> Result<Vec<u8>> {
    unpack(DIGITS, "digits.json")
}

pub(super) fn japanese() -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((unpack(JA, "ja.json")?, unpack(REGIONS, "regions.bin")?))
}

pub(super) fn rules(lang: &str) -> Result<(Vec<u8>, Vec<u8>)> {
    let (tagger, verbalizer) = match lang {
        "en" => (EN_TAGGER, EN_VERBALIZER),
        "zh" => (ZH_TAGGER, ZH_VERBALIZER),
        _ => anyhow::bail!("no embedded normalization rules for language {lang}"),
    };
    Ok((
        unpack(tagger, &format!("{lang}/tagger.fst"))?,
        unpack(verbalizer, &format!("{lang}/verbalizer.fst"))?,
    ))
}
