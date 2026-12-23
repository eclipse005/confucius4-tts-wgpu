//! Reference text template and tokenizer front end for the deterministic
//! synthesis path.
//!
//! This mirrors `confuciustts/cli/inference.py`'s prompt construction and
//! `confuciustts/utils/text_utils.py`'s `LANGUAGE_TOKEN_MAP` (including the
//! unknown-language fallback). Text is expected to be already normalized and
//! segmented by the caller; no normalizer lives here.

use anyhow::{bail, Context, Result};
use std::path::Path;
use tokenizers::{AddedToken, Tokenizer};

/// `LANGUAGE_TOKEN_MAP` from the reference, in source order.
pub const LANGUAGE_TOKEN_MAP: &[(&str, &str)] = &[
    ("zh", "请用中文朗读接下来的文字"),
    ("ja", "请用日语朗读接下来的文字"),
    ("ko", "请用韩语朗读接下来的文字"),
    ("vi", "请用越南语朗读接下来的文字"),
    ("th", "请用泰语朗读接下来的文字"),
    ("id", "请用印尼语朗读接下来的文字"),
    ("ms", "请用马来语朗读接下来的文字"),
    ("tl", "请用菲律宾语朗读接下来的文字"),
    ("my", "请用缅甸语朗读接下来的文字"),
    ("km", "请用高棉语朗读接下来的文字"),
    ("lo", "请用老挝语朗读接下来的文字"),
    ("hi", "请用印地语朗读接下来的文字"),
    ("bn", "请用孟加拉语朗读接下来的文字"),
    ("ta", "请用泰米尔语朗读接下来的文字"),
    ("te", "请用泰卢固语朗读接下来的文字"),
    ("mr", "请用马拉地语朗读接下来的文字"),
    ("gu", "请用古吉拉特语朗读接下来的文字"),
    ("kn", "请用卡纳达语朗读接下来的文字"),
    ("ml", "请用马拉雅拉姆语朗读接下来的文字"),
    ("pa", "请用旁遮普语朗读接下来的文字"),
    ("ur", "请用乌尔都语朗读接下来的文字"),
    ("ne", "请用尼泊尔语朗读接下来的文字"),
    ("si", "请用僧伽罗语朗读接下来的文字"),
    ("en", "请用英文朗读接下来的文字"),
    ("de", "请用德语朗读接下来的文字"),
    ("nl", "请用荷兰语朗读接下来的文字"),
    ("sv", "请用瑞典语朗读接下来的文字"),
    ("da", "请用丹麦语朗读接下来的文字"),
    ("no", "请用挪威语朗读接下来的文字"),
    ("nb", "请用挪威语朗读接下来的文字"),
    ("nn", "请用挪威语朗读接下来的文字"),
    ("is", "请用冰岛语朗读接下来的文字"),
    ("af", "请用南非荷兰语朗读接下来的文字"),
    ("lb", "请用卢森堡语朗读接下来的文字"),
    ("fy", "请用弗里斯兰语朗读接下来的文字"),
    ("fr", "请用法语朗读接下来的文字"),
    ("es", "请用西班牙语朗读接下来的文字"),
    ("pt", "请用葡萄牙语朗读接下来的文字"),
    ("it", "请用意大利语朗读接下来的文字"),
    ("ro", "请用罗马尼亚语朗读接下来的文字"),
    ("ca", "请用加泰罗尼亚语朗读接下来的文字"),
    ("gl", "请用加利西亚语朗读接下来的文字"),
    ("oc", "请用奥克语朗读接下来的文字"),
    ("la", "请用拉丁语朗读接下来的文字"),
    ("ru", "请用俄语朗读接下来的文字"),
    ("uk", "请用乌克兰语朗读接下来的文字"),
    ("pl", "请用波兰语朗读接下来的文字"),
    ("cs", "请用捷克语朗读接下来的文字"),
    ("sk", "请用斯洛伐克语朗读接下来的文字"),
    ("bg", "请用保加利亚语朗读接下来的文字"),
    ("sr", "请用塞尔维亚语朗读接下来的文字"),
    ("hr", "请用克罗地亚语朗读接下来的文字"),
    ("sl", "请用斯洛文尼亚语朗读接下来的文字"),
    ("mk", "请用马其顿语朗读接下来的文字"),
    ("bs", "请用波斯尼亚语朗读接下来的文字"),
    ("be", "请用白俄罗斯语朗读接下来的文字"),
    ("lt", "请用立陶宛语朗读接下来的文字"),
    ("lv", "请用拉脱维亚语朗读接下来的文字"),
    ("fi", "请用芬兰语朗读接下来的文字"),
    ("et", "请用爱沙尼亚语朗读接下来的文字"),
    ("hu", "请用匈牙利语朗读接下来的文字"),
    ("ga", "请用爱尔兰语朗读接下来的文字"),
    ("cy", "请用威尔士语朗读接下来的文字"),
    ("gd", "请用苏格兰盖尔语朗读接下来的文字"),
    ("br", "请用布列塔尼语朗读接下来的文字"),
    ("el", "请用希腊语朗读接下来的文字"),
    ("sq", "请用阿尔巴尼亚语朗读接下来的文字"),
    ("eu", "请用巴斯克语朗读接下来的文字"),
    ("mt", "请用马耳他语朗读接下来的文字"),
    ("tr", "请用土耳其语朗读接下来的文字"),
    ("az", "请用阿塞拜疆语朗读接下来的文字"),
    ("kk", "请用哈萨克语朗读接下来的文字"),
    ("uz", "请用乌兹别克语朗读接下来的文字"),
    ("tk", "请用土库曼语朗读接下来的文字"),
    ("ky", "请用吉尔吉斯语朗读接下来的文字"),
    ("tt", "请用鞑靼语朗读接下来的文字"),
    ("ar", "请用阿拉伯语朗读接下来的文字"),
    ("he", "请用希伯来语朗读接下来的文字"),
    ("am", "请用阿姆哈拉语朗读接下来的文字"),
    ("fa", "请用波斯语朗读接下来的文字"),
    ("ps", "请用普什图语朗读接下来的文字"),
    ("ku", "请用库尔德语朗读接下来的文字"),
    ("tg", "请用塔吉克语朗读接下来的文字"),
    ("ka", "请用格鲁吉亚语朗读接下来的文字"),
    ("hy", "请用亚美尼亚语朗读接下来的文字"),
    ("sw", "请用斯瓦希里语朗读接下来的文字"),
    ("yo", "请用约鲁巴语朗读接下来的文字"),
    ("ha", "请用豪萨语朗读接下来的文字"),
    ("ig", "请用伊博语朗读接下来的文字"),
    ("zu", "请用祖鲁语朗读接下来的文字"),
    ("xh", "请用科萨语朗读接下来的文字"),
    ("mn", "请用蒙古语朗读接下来的文字"),
    ("eo", "请用世界语朗读接下来的文字"),
];

/// `LANGUAGE_TOKEN_MAP.get(lang, f"请用{lang}朗读接下来的文字")`.
pub fn language_token(lang: &str) -> String {
    match LANGUAGE_TOKEN_MAP.iter().find(|(code, _)| *code == lang) {
        Some((_, token)) => (*token).to_string(),
        None => format!("请用{lang}朗读接下来的文字"),
    }
}

/// `f"You are a helpful assistant. {lang_token}:{text}"` from `inference.py`.
pub fn format_prompt(text: &str, lang: &str) -> String {
    format!(
        "You are a helpful assistant. {}:{}",
        language_token(lang),
        text
    )
}

/// The tokenizer with the reference's BOS/EOS wrapper.
pub struct TextTokenizer {
    tokenizer: Tokenizer,
    bos: u32,
    eos: u32,
}

impl TextTokenizer {
    /// Count raw pieces as in tokenizer.tokenize(), before adding BOS and EOS.
    pub fn token_count(&self, text: &str) -> Result<usize> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.len())
            .map_err(|e| anyhow::anyhow!("tokenize segment: {e}"))
    }

    /// Load `Paths.tokenizer` (`tokenizer.json`), register the special tokens
    /// and verify the ids the reference tokenizer uses.
    pub fn load(path: &Path) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", path.display()))?;
        tokenizer.add_special_tokens(&[
            AddedToken::from("<unk>", true),
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
        ]);
        let bos = tokenizer
            .token_to_id("<s>")
            .context("tokenizer lacks <s> after adding special tokens")?;
        let eos = tokenizer
            .token_to_id("</s>")
            .context("tokenizer lacks </s> after adding special tokens")?;
        let unk = tokenizer
            .token_to_id("<unk>")
            .context("tokenizer lacks <unk> after adding special tokens")?;
        if (unk, bos, eos) != (0, 1, 2) {
            bail!(
                "tokenizer special ids are <unk>={unk}, <s>={bos}, </s>={eos}; expected 0, 1, 2"
            );
        }
        Ok(Self { tokenizer, bos, eos })
    }

    /// Encode a prompt with one leading `<s>` and one trailing `</s>`
    /// (`add_bos_token` / `add_eos_token` in the reference config).
    ///
    /// The tokenizer's automatic special tokens are disabled so literal
    /// `<s>`, `</s>` and `<unk>` in the text survive, then BOS/EOS are wrapped
    /// unconditionally as the reference `LlamaTokenizer` does.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize prompt: {e}"))?;
        let mut ids = Vec::with_capacity(encoding.get_ids().len() + 2);
        ids.push(self.bos);
        ids.extend_from_slice(encoding.get_ids());
        ids.push(self.eos);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_map_has_all_reference_entries_and_fallback() {
        assert_eq!(LANGUAGE_TOKEN_MAP.len(), 93);
        for &(code, token) in LANGUAGE_TOKEN_MAP {
            assert_eq!(language_token(code), token, "language {code}");
            assert!(token.starts_with("请用") && token.ends_with("朗读接下来的文字"));
        }
        assert_eq!(language_token("en"), "请用英文朗读接下来的文字");
        assert_eq!(language_token("zh"), "请用中文朗读接下来的文字");
        assert_eq!(language_token("xx"), "请用xx朗读接下来的文字");
        assert_eq!(
            format_prompt("Hello, this is a test.", "en"),
            "You are a helpful assistant. 请用英文朗读接下来的文字:Hello, this is a test."
        );
        assert_eq!(
            format_prompt("raw text", "unknown"),
            "You are a helpful assistant. 请用unknown朗读接下来的文字:raw text"
        );
    }
}
