//! Inference-only frontend. Normalization data is embedded (gzip-compressed)
//! in the binary; an external directory with `digits.json` can still override
//! it via `C4_TN_DIR` or `--model-dir/<tn>`.
//! Language selection in the outer normalizer and inside WeText is independent.
mod data;
mod fst;
mod japanese;
mod number_en;
mod reorder;

use fst::Fst;
use anyhow::{Context, Result};
use japanese::Japanese;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

struct Rules {
    tagger: Fst,
    verbalizer: Fst,
}
impl Rules {
    fn load(path: &Path) -> Result<Self> {
        Ok(Self {
            tagger: Fst::load(&path.join("tagger.fst"))?,
            verbalizer: Fst::load(&path.join("verbalizer.fst"))?,
        })
    }
    fn embedded(lang: &str) -> Result<Self> {
        let (tagger, verbalizer) = data::rules(lang)?;
        let tagger_name = format!("{lang}/tagger.fst");
        let verbalizer_name = format!("{lang}/verbalizer.fst");
        Ok(Self {
            tagger: Fst::from_bytes(&tagger, &tagger_name)?,
            verbalizer: Fst::from_bytes(&verbalizer, &verbalizer_name)?,
        })
    }
    fn apply(&self, text: &str, en: bool) -> Result<String> {
        let tagged = self.tagger.apply(text)?;
        let ordered = reorder::reorder(tagged.trim(), en)?;
        Ok(self.verbalizer.apply(&ordered)?.trim().to_owned())
    }
}

enum Source {
    External(PathBuf),
    Embedded,
}

/// Loaded rule tables are reused across requests. Only load languages in use.
pub struct TextNormalizer {
    source: Source,
    digits: HashMap<char, String>,
    zh: Option<Rules>,
    en: Option<Rules>,
    ja: Option<Japanese>,
}

fn dir_in_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    roots
        .iter()
        .map(|root| root.join("tn"))
        .find(|dir| dir.join("digits.json").is_file())
}

/// Preferred external normalization directory. If none of the candidates
/// exists, [`TextNormalizer::load`] uses the data embedded in the binary.
pub fn default_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("C4_TN_DIR") {
        return dir.into();
    }
    if let Some(dir) = dir_in_roots(&crate::config::roots_from_env()) {
        return dir;
    }
    let relative = PathBuf::from("models/tn");
    if relative.join("digits.json").is_file() {
        return relative;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

/// Resolve normalization data for explicit model roots (e.g. CLI `--model-dir`).
/// `C4_TN_DIR` remains the explicit override; otherwise the first root with a
/// prepared `tn/digits.json` wins, falling back to [`default_dir`] and finally
/// to the embedded data.
pub fn dir_for_roots(roots: &[PathBuf]) -> PathBuf {
    if let Some(dir) = std::env::var_os("C4_TN_DIR") {
        return dir.into();
    }
    if let Some(dir) = dir_in_roots(roots) {
        return dir;
    }
    default_dir()
}

impl TextNormalizer {
    /// Load from `root` when it contains an external `digits.json`; otherwise
    /// fall back to the embedded data (so no separate `tn` directory is needed).
    pub fn load(root: &Path) -> Result<Self> {
        let digits_file = root.join("digits.json");
        let (source, digits) = if digits_file.is_file() {
            let bytes = fs::read(&digits_file)
                .with_context(|| format!("read {}", digits_file.display()))?;
            (
                Source::External(root.to_owned()),
                serde_json::from_slice(&bytes)?,
            )
        } else {
            let bytes = data::digits()?;
            (Source::Embedded, serde_json::from_slice(&bytes)?)
        };
        Ok(Self {
            source,
            digits,
            zh: None,
            en: None,
            ja: None,
        })
    }

    pub fn normalize(&mut self, input: &str, language: &str) -> Result<String> {
        let text = input
            .split(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() {
            return Ok(text);
        }
        if language == "ja" {
            if self.ja.is_none() {
                let ja = match &self.source {
                    Source::External(root) => Japanese::load(root),
                    Source::Embedded => data::japanese().and_then(|(ja, regions)| {
                        Japanese::from_bytes(&ja, &regions)
                    }),
                }
                .context("load Japanese readings")?;
                self.ja = Some(ja);
            }
            return Ok(self.ja.as_ref().unwrap().convert(&text));
        }
        let han = text.chars().any(|c| matches!(c, '一'..='鿿'));
        let chinese = language == "zh" || (language == "auto" && han);
        let en = !han && !text.chars().all(|c| self.digits.contains_key(&c));
        let text = if en
            || text
                .chars()
                .any(|c| self.digits.get(&c).is_some_and(|v| !v.is_empty()))
        {
            let (slot, dir) = if en {
                (&mut self.en, "en/tn")
            } else {
                (&mut self.zh, "zh/tn")
            };
            if slot.is_none() {
                let rules = match &self.source {
                    Source::External(root) => Rules::load(&root.join(dir))
                        .with_context(|| format!("load {dir}"))?,
                    Source::Embedded => {
                        let lang = if en { "en" } else { "zh" };
                        Rules::embedded(lang).with_context(|| format!("load {dir}"))?
                    }
                };
                *slot = Some(rules);
            }
            slot.as_ref().unwrap().apply(&text, en)?
        } else {
            text
        };
        if chinese {
            Ok(clean_zh(&text))
        } else {
            self.spell_out_numbers(&text)
        }
    }

    fn spell_out_numbers(&self, text: &str) -> Result<String> {
        let mut out = String::with_capacity(text.len());
        let mut number: Option<u128> = None;
        for c in text.chars().map(Some).chain([None]) {
            if let Some(value) = c.and_then(|v| self.digits.get(&v)) {
                let n = number.get_or_insert(0);
                if let Some(b) = value.as_bytes().first() {
                    anyhow::ensure!(
                        value.len() == 1 && b.is_ascii_digit(),
                        "invalid digit table"
                    );
                    *n = n
                        .checked_mul(10)
                        .and_then(|n| n.checked_add((b - b'0') as u128))
                        .context("number exceeds inflect range")?;
                }
            } else {
                if let Some(n) = number.take() {
                    out.push_str(
                        &number_en::number_to_words(n).context("number exceeds inflect range")?,
                    );
                }
                if let Some(c) = c {
                    out.push(c);
                }
            }
        }
        Ok(out)
    }
}

fn clean_zh(text: &str) -> String {
    let bytes = text.as_bytes();
    let ascii = |b: &u8| b.is_ascii() && *b != b' ';
    let s: String = text
        .char_indices()
        .filter_map(|(i, c)| {
            (c != ' ' || (i > 0 && ascii(&bytes[i - 1]) && bytes.get(i + 1).is_some_and(ascii)))
                .then_some(c)
        })
        .collect();
    let mut s = s
        .replace('²', "平方")
        .replace('³', "立方")
        .replace('.', "。")
        .replace(" - ", "，")
        .replace(['（', '）', '【', '】', '`'], "")
        .replace("——", " ");
    let n = s.trim_end_matches(['，', ',', '、']).len();
    if n < s.len() {
        s.truncate(n);
        s.push('。');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_cleanup_preserves_ascii_words() {
        assert_eq!(
            clean_zh("【中 文】 A B 2m²——x³,、"),
            "中文A B 2m平方 x立方。"
        );
        assert_eq!(clean_zh("abc - def."), "abc，def。");
    }

    #[test]
    fn inflect_grouping() {
        assert_eq!(
            number_en::number_to_words(1234).unwrap(),
            "one thousand, two hundred and thirty-four"
        );
        assert_eq!(
            number_en::number_to_words(1000001).unwrap(),
            "one million and one"
        );
    }
}
