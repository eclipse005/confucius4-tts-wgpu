//! Compare the native frontend with the original ConfuciusTTS environment.
use anyhow::Result;
use confucius4_tts_wgpu::tn::{default_dir, TextNormalizer};

#[test]
fn normalization_matches_reference() -> Result<()> {
    let mut tn = TextNormalizer::load(&default_dir())?;
    let mut cases: Vec<(String, String, String)> = [
        (
            "zh",
            "今天是2026年12月18日。",
            "今天是二零二六年十二月十八日。",
        ),
        (
            "zh",
            "他有2个苹果，重1.5kg。",
            "他有两个苹果，重一点五千克。",
        ),
        ("zh", "中文 English AI,", "中文English AI。"),
        (
            "zh",
            "请拨打13800138000。",
            "请拨打幺三八零零幺三八零零零。",
        ),
        ("en", "2024-03-09", "the ninth of march twenty twenty four"),
        (
            "en",
            "I paid $12.35 at 9:30.",
            "I paid twelve point three five dollars at nine thirty.",
        ),
        ("en", "test@example.com", "test at example dot com"),
        (
            "en",
            "https://example.com/4",
            "HTTPS colon slash slash example dot com slash four",
        ),
        ("en", "1st 22nd 43rd", "first twenty second forty third"),
        ("auto", "123", "一百二十三"),
        ("en", "123", "一百二十三"),
        ("zh", "3/7", "three sevenths"),
        ("fr", "Hello 123", "Hello one hundred and twenty three"),
        (
            "ja",
            "日本語を勉強しています。",
            "ニホンゴヲベンキョウシテイマス。",
        ),
        ("ja", "今日は良い天気です。", "コンニチハヨイテンキデス。"),
        ("auto", " \t \r\n", ""),
    ]
    .into_iter()
    .map(|(l, s, t)| (l.into(), s.into(), t.into()))
    .collect();
    if let Some(path) = std::env::var_os("C4_TN_CASES") {
        cases.extend(serde_json::from_slice::<Vec<(String, String, String)>>(
            &std::fs::read(path)?,
        )?);
    }
    let mut failed = 0;
    for (lang, input, expected) in &cases {
        let actual = tn.normalize(input, lang);
        if actual.as_ref().ok() != Some(expected) {
            failed += 1;
            if failed <= 15 {
                eprintln!("{lang} {input:?} expected {expected:?}, got {actual:?}");
            }
        }
    }
    println!(
        "{} of {} normalization cases matched",
        cases.len() - failed,
        cases.len()
    );
    assert_eq!(failed, 0);
    Ok(())
}
