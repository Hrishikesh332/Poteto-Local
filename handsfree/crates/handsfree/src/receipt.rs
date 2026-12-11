//! Reading a receipt into expense fields.
//!
//! [`fallback`] reads what the receipt states outright (the Total line, the
//! date, the merchant, a purpose line) with no model at all. It goes first:
//! a model can misread a total (an 8B model added the VAT in testing), while
//! a labelled Total line cannot be misread. Only when something is missing is
//! the model asked once, for JSON only ([`prompt`]); [`parse`] accepts what
//! small models return (code fences, single quotes, `True`), and [`merge`]
//! keeps the stated values and takes only the gaps from the model.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    pub date: String,
    pub merchant: String,
    pub amount: String,
    pub currency: String,
    pub category: String,
    pub purpose: String,
    pub billable: bool,
}

impl Receipt {
    pub fn is_usable(&self) -> bool {
        !self.merchant.trim().is_empty() && self.amount.parse::<f64>().is_ok_and(|a| a > 0.0)
    }

    /// The row for expenses.csv.
    pub fn row(&self) -> Value {
        serde_json::json!({
            "date": self.date, "merchant": self.merchant, "amount": self.amount, "currency": self.currency,
            "category": self.category, "purpose": self.purpose, "billable": self.billable,
        })
    }
}

pub fn prompt(text: &str, categories: &[String]) -> String {
    format!(
        "Read this receipt and answer with JSON only, no other words:\n\
{{\"date\": \"YYYY-MM-DD\", \"merchant\": \"...\", \"amount\": \"0.00\", \"currency\": \"EUR\", \
\"category\": one of {cats}, \"purpose\": \"short business purpose\", \"billable\": true or false}}\n\
The amount is the total paid. billable is true when the purpose names a client.\n\nRECEIPT:\n{text}",
        cats = serde_json::to_string(categories).unwrap_or_default()
    )
}

/// The model's answer -> fields, tolerating fences, single quotes and Python booleans.
pub fn parse(answer: &str, categories: &[String]) -> Option<Receipt> {
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    let raw = &answer[start..=end];
    let v: Value = serde_json::from_str(raw).ok().or_else(|| serde_json::from_str(&pythonish_to_json(raw)).ok())?;
    let s = |k: &str| match v.get(k) {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    };
    let billable = match v.get("billable") {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => matches!(s.to_lowercase().as_str(), "true" | "yes" | "ja"),
        _ => false,
    };
    let r = Receipt {
        date: normalize_date(&s("date")).unwrap_or_default(),
        merchant: s("merchant"),
        amount: normalize_amount(&s("amount")).unwrap_or_default(),
        currency: if s("currency").is_empty() { "EUR".into() } else { s("currency").to_uppercase() },
        category: closest(&s("category"), categories),
        purpose: s("purpose"),
        billable,
    };
    r.is_usable().then_some(r)
}

/// Read the usual receipt layout without a model.
pub fn fallback(text: &str, categories: &[String]) -> Receipt {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let merchant = lines.first().map(|l| title_case(l)).unwrap_or_default();
    let date = Regex::new(r"(\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})")
        .unwrap()
        .captures(text)
        .and_then(|c| normalize_date(&c[1]))
        .unwrap_or_default();
    let total = Regex::new(r"(?i)^(?:total|summe|gesamt|betrag|amount due)\b[^\d]*?([A-Z]{3}|€|\$)?\s*(\d+[.,]\d{2})").unwrap();
    let (mut amount, mut currency) = (String::new(), "EUR".to_string());
    for l in &lines {
        if let Some(c) = total.captures(l) {
            amount = normalize_amount(&c[2]).unwrap_or_default();
            if let Some(cur) = c.get(1) {
                currency = match cur.as_str() {
                    "€" => "EUR".into(),
                    "$" => "USD".into(),
                    other => other.to_uppercase(),
                };
            }
            break;
        }
    }
    let purpose = lines
        .iter()
        .find_map(|l| l.split_once(':').filter(|(k, _)| k.to_lowercase().contains("purpose") || k.to_lowercase().contains("zweck")))
        .map(|(_, v)| v.trim().to_string())
        .unwrap_or_default();
    let lower = text.to_lowercase();
    let guess = if ["trattoria", "restaurant", "cafe", "café", "dinner", "lunch", "pasta", "pizza", "bistro"].iter().any(|w| lower.contains(w)) {
        "Meals"
    } else if ["hotel", "hostel", "übernachtung"].iter().any(|w| lower.contains(w)) {
        "Lodging"
    } else if ["taxi", "train", "bahn", "flight", "uber", "ticket"].iter().any(|w| lower.contains(w)) {
        "Travel"
    } else {
        ""
    };
    Receipt {
        date,
        merchant,
        amount,
        currency,
        category: if guess.is_empty() { String::new() } else { closest(guess, categories) },
        billable: purpose.to_lowercase().contains("client") || purpose.to_lowercase().contains("kunde"),
        purpose,
    }
}

impl Receipt {
    /// Every field the form needs is known.
    pub fn is_complete(&self) -> bool {
        self.is_usable() && !self.date.is_empty() && !self.category.is_empty() && !self.purpose.is_empty()
    }
}

/// What the receipt states wins; the model only fills the gaps.
pub fn merge(stated: Receipt, model: Option<Receipt>) -> Receipt {
    let Some(m) = model else { return stated };
    let pick = |a: String, b: String| if a.trim().is_empty() { b } else { a };
    Receipt {
        date: pick(stated.date, m.date),
        merchant: pick(stated.merchant, m.merchant),
        amount: pick(stated.amount, m.amount),
        currency: pick(stated.currency, m.currency),
        category: pick(stated.category, m.category),
        billable: if stated.purpose.is_empty() { m.billable } else { stated.billable },
        purpose: pick(stated.purpose, m.purpose),
    }
}

fn pythonish_to_json(s: &str) -> String {
    s.replace('\'', "\"").replace(": True", ": true").replace(": False", ": false").replace(": None", ": null")
}

fn normalize_amount(s: &str) -> Option<String> {
    let t: String = s.chars().filter(|c| c.is_ascii_digit() || *c == '.' || *c == ',').collect();
    let t = if t.contains(',') && !t.contains('.') { t.replace(',', ".") } else { t.replace(',', "") };
    t.parse::<f64>().ok().filter(|a| *a > 0.0).map(|a| format!("{a:.2}"))
}

fn normalize_date(s: &str) -> Option<String> {
    let s = s.trim();
    if Regex::new(r"^\d{4}-\d{2}-\d{2}$").unwrap().is_match(s) {
        return Some(s.to_string());
    }
    let c = Regex::new(r"^(\d{1,2})[./](\d{1,2})[./](\d{2,4})$").unwrap().captures(s)?;
    let y = if c[3].len() == 2 { format!("20{}", &c[3]) } else { c[3].to_string() };
    Some(format!("{y}-{:0>2}-{:0>2}", &c[2], &c[1]))
}

/// The category option closest to what was said (case-insensitive prefix/contains).
fn closest(want: &str, options: &[String]) -> String {
    let w = want.trim().to_lowercase();
    let real: Vec<&String> = options.iter().filter(|o| !o.trim().is_empty() && !o.contains('…') && !o.to_lowercase().starts_with("choose")).collect();
    real.iter()
        .find(|o| o.to_lowercase() == w)
        .or_else(|| real.iter().find(|o| !w.is_empty() && (o.to_lowercase().starts_with(&w) || w.starts_with(&o.to_lowercase()))))
        .or_else(|| real.iter().find(|o| !w.is_empty() && (o.to_lowercase().contains(&w) || w.contains(&o.to_lowercase()))))
        .map(|o| o.to_string())
        .unwrap_or_else(|| if want.is_empty() { real.first().map(|o| o.to_string()).unwrap_or_default() } else { want.to_string() })
}

fn title_case(s: &str) -> String {
    if s.chars().any(|c| c.is_lowercase()) {
        return s.to_string();
    }
    s.split_whitespace()
        .map(|w| {
            let lw = w.to_lowercase();
            if ["da", "di", "de", "la", "le", "von", "und", "and"].contains(&lw.as_str()) {
                return lw;
            }
            let mut c = lw.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cats() -> Vec<String> {
        ["Choose…", "Meals", "Travel", "Lodging", "Office supplies"].iter().map(|s| s.to_string()).collect()
    }

    const DEMO: &str = include_str!("../demo/receipt-trattoria.txt");

    #[test]
    fn reads_the_demo_receipt_without_a_model() {
        let r = fallback(DEMO, &cats());
        assert_eq!(r.merchant, "Trattoria da Luca");
        assert_eq!(r.date, "2024-01-15");
        assert_eq!(r.amount, "42.50");
        assert_eq!(r.currency, "EUR");
        assert_eq!(r.category, "Meals");
        assert_eq!(r.purpose, "client dinner, Acme GmbH");
        assert!(r.billable);
    }

    #[test]
    fn accepts_what_small_models_return() {
        let a = "```json\n{'date': '15.01.2024', 'merchant': 'Trattoria da Luca', 'amount': 42.5, 'currency': 'eur', 'category': 'dinner', 'purpose': 'client dinner', 'billable': True}\n```";
        let r = parse(a, &cats()).unwrap();
        assert_eq!((r.date.as_str(), r.amount.as_str(), r.currency.as_str()), ("2024-01-15", "42.50", "EUR"));
        assert!(r.billable);
        assert_eq!(parse("{\"merchant\": \"\", \"amount\": \"0\"}", &cats()), None, "unusable answers fall back");
        assert_eq!(parse("I think it was dinner", &cats()), None);
    }

    #[test]
    fn stated_values_beat_the_model() {
        let stated = fallback(DEMO, &cats());
        assert!(stated.is_complete(), "the demo receipt needs no model");
        let wrong = Receipt { amount: "49.29".into(), ..stated.clone() };
        assert_eq!(merge(stated.clone(), Some(wrong)).amount, "42.50");
        let gaps = Receipt { category: String::new(), purpose: String::new(), ..stated.clone() };
        let m = merge(gaps, Some(Receipt { category: "Travel".into(), purpose: "offsite".into(), ..Receipt::default() }));
        assert_eq!((m.category.as_str(), m.purpose.as_str(), m.amount.as_str()), ("Travel", "offsite", "42.50"));
    }

    #[test]
    fn categories_snap_to_the_form_options() {
        assert_eq!(closest("meals", &cats()), "Meals");
        assert_eq!(closest("Office", &cats()), "Office supplies");
        assert_eq!(closest("", &cats()), "Meals");
    }
}
