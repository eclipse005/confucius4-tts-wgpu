//! Integer grouping adapted from ming-3.0-tts-wgpu for Confucius4 inflect defaults.
const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const SCALES: [&str; 12] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
];

fn three_digits(mut n: u128) -> String {
    if n == 0 {
        return String::new();
    }
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 {
            t.to_string()
        } else {
            format!("{t}-{}", ONES[r as usize])
        };
    }
    let h = ONES[(n / 100) as usize];
    n %= 100;
    let mut out = format!("{h} hundred");
    if n > 0 {
        out.push_str(" and ");
        out.push_str(&three_digits(n));
    }
    out
}

/// `inflect.engine().number_to_words(n)` for a non-negative integer.
pub(super) fn number_to_words(n: u128) -> Option<String> {
    if n == 0 {
        return Some("zero".to_string());
    }
    let mut rest = n;
    let mut groups: Vec<u128> = Vec::new();
    while rest > 0 {
        groups.push(rest % 1000);
        rest /= 1000;
    }
    if groups.len() > SCALES.len() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for i in (0..groups.len()).rev() {
        let g = groups[i];
        if g == 0 {
            continue;
        }
        let mut word = three_digits(g);
        if i > 0 {
            word.push(' ');
            word.push_str(SCALES[i]);
        }
        parts.push(word);
    }
    if parts.len() <= 1 {
        return Some(parts.pop().unwrap_or_default());
    }
    let tail = groups[0];
    let mut out = parts[..parts.len() - 1].join(", ");
    if tail > 0 && tail < 100 {
        out.push_str(" and ");
    } else {
        out.push_str(", ");
    }
    out.push_str(parts.last().unwrap());
    Some(out)
}
