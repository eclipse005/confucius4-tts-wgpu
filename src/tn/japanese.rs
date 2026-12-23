//! Dictionary-based kana readings for the original Japanese frontend.
use anyhow::{ensure, Result};
use std::{collections::HashMap, fs, path::Path};

type Words = HashMap<String, String>;

pub(super) struct Japanese {
    words: Words,
    by_context: HashMap<String, Words>,
    variants: HashMap<char, String>,
    regions: Vec<u8>,
    longest: usize,
}

fn katakana(c: char) -> char {
    let n = c as u32;
    match n {
        0x3041..=0x3096 => char::from_u32(n + 0x60).unwrap(),
        0x1b150..=0x1b152 => char::from_u32(n + 0x14).unwrap(),
        _ => c,
    }
}

impl Japanese {
    pub(super) fn load(root: &Path) -> Result<Self> {
        Self::from_bytes(&fs::read(root.join("ja.json"))?, &fs::read(root.join("regions.bin"))?)
    }

    pub(super) fn from_bytes(ja: &[u8], regions: &[u8]) -> Result<Self> {
        let (words, by_context, variants): (Words, HashMap<String, Words>, HashMap<char, String>) =
            serde_json::from_slice(ja)?;
        ensure!(
            regions.len() == 0x110000,
            "invalid Japanese character table"
        );
        let longest = words
            .keys()
            .chain(by_context.values().flat_map(|m| m.keys()))
            .map(String::len)
            .max()
            .unwrap_or(0);
        ensure!(longest > 0, "empty Japanese dictionary");
        Ok(Self {
            words,
            by_context,
            variants,
            regions: regions.to_vec(),
            longest,
        })
    }

    fn reading(&self, input: &str, previous: &str) -> Option<(&str, usize)> {
        let contextual = self.by_context.get(previous);
        let mut key = String::new();
        let mut best = None;
        for (offset, c) in input.char_indices() {
            if let Some(variant) = self.variants.get(&c) {
                key.push_str(variant);
            } else {
                key.push(c);
            }
            if key.len() > self.longest {
                break;
            }
            if let Some(kana) = contextual
                .and_then(|m| m.get(&key))
                .or_else(|| self.words.get(&key))
            {
                best = Some((kana.as_str(), offset + c.len_utf8()));
            }
        }
        best
    }

    pub(super) fn convert(&self, mut input: &str) -> String {
        let mut output = String::new();
        let mut original = String::new();
        let mut kana = String::new();
        let mut previous = 0;
        while let Some(c) = input.chars().next() {
            let region = self.regions[c as usize];
            let mut consumed = c.len_utf8();
            match region {
                0 => {
                    output.push_str(&kana);
                    if ('\u{3400}'..'\u{e000}').contains(&c) || self.variants.contains_key(&c) {
                        let reading = self.reading(input, &original);
                        original.clear();
                        kana.clear();
                        if let Some((value, n)) = reading {
                            consumed = n;
                            original.push_str(&input[..n]);
                            kana.extend(value.chars().map(katakana));
                        } else if let Some(next) = input[consumed..].chars().next() {
                            // pykakasi increments once for unknown kanji and
                            // once more when handling BUFOUT_AND_SKIP_CURRENT.
                            consumed += next.len_utf8();
                        }
                        previous = 0;
                    } else if matches!(c as u32, 0xf000..=0xfffd | 0x10000..=0x10fffd) {
                        // The converter flushes but retains the preceding buffer.
                        previous = 6;
                    }
                }
                2 => {
                    original.push(c);
                    kana.push(c);
                }
                6 if previous == 6 => {
                    output.push_str(&kana);
                    output.push(c);
                    original.clear();
                    kana.clear();
                }
                _ => {
                    if region == 1 || region != previous {
                        output.push_str(&kana);
                        original.clear();
                        kana.clear();
                    }
                    original.push(c);
                    kana.push(katakana(c));
                    previous = if region == 1 { 6 } else { region };
                }
            }
            input = &input[consumed..];
        }
        output.push_str(&kana);
        output
    }
}
