//! Restore the field order expected by the WeText verbalizer.
use anyhow::{ensure, Context, Result};
use regex::Regex;
use std::sync::OnceLock;

fn order(en: bool, kind: &str) -> Option<&'static [&'static str]> {
    Some(match (en, kind) {
        (true, "date") => &["preserve_order", "text", "day", "month", "year"],
        (true, "money") => &[
            "integer_part",
            "fractional_part",
            "quantity",
            "currency_maj",
        ],
        (false, "date") => &["year", "month", "day"],
        (false, "fraction") => &["denominator", "numerator"],
        (false, "measure") => &["denominator", "numerator", "value"],
        (false, "money") => &["value", "currency"],
        (false, "time") => &["noon", "hour", "minute", "second"],
        _ => return None,
    })
}

pub(super) fn reorder(mut input: &str, en: bool) -> Result<String> {
    static FIELD: OnceLock<Regex> = OnceLock::new();
    let field = FIELD.get_or_init(|| Regex::new(r#"^([A-Za-z_]+): *"((?:[^"\\]|\\.)*)""#).unwrap());
    let mut out = String::with_capacity(input.len());
    while !input.is_empty() {
        let (kind, rest) = input.split_once('{').context("missing tag opening brace")?;
        let kind = kind.trim();
        input = rest.trim_start();
        let mut fields = Vec::new();
        while !input.starts_with('}') {
            let parts = field.captures(input).context("malformed tag field")?;
            fields.push((
                parts.get(1).unwrap().as_str(),
                parts.get(2).unwrap().as_str(),
            ));
            input = input[parts[0].len()..].trim_start();
        }
        input = input[1..].trim_start();
        ensure!(!kind.is_empty(), "missing tag name");
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(kind);
        out.push_str(" {");
        let mut emit = |key: &str| {
            if let Some((_, value)) = fields.iter().rev().find(|(k, _)| *k == key) {
                out.push(' ');
                out.push_str(key);
                out.push_str(": \"");
                out.push_str(value);
                out.push('"');
            }
        };
        if let Some(keys) =
            order(en, kind).filter(|_| !fields.contains(&("preserve_order", "true")))
        {
            for key in keys {
                emit(key);
            }
        } else {
            for (key, _) in &fields {
                emit(key);
            }
        }
        out.push_str(" }");
    }
    Ok(out)
}

#[test]
fn quoted_and_ordered_fields() {
    assert_eq!(
        reorder(
            r#"money { currency_maj: "dollars" integer_part: "two" } p { v: "\"" }"#,
            true
        )
        .unwrap(),
        r#"money { integer_part: "two" currency_maj: "dollars" } p { v: "\"" }"#
    );
    assert_eq!(
        reorder(r#"fraction { numerator: "一" denominator: "三" }"#, false).unwrap(),
        r#"fraction { denominator: "三" numerator: "一" }"#
    );
    assert!(reorder("money { missing", true).is_err());
}
