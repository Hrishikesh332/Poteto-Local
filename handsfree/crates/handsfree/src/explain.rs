//! Visual explanations: the model returns a small diagram plus narration
//! steps; the drawing pad animates each step while it is spoken, and the
//! same text appears as captions.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Node {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Edge {
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DStep {
    pub say: String,
    #[serde(default)]
    pub show: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Diagram {
    pub title: String,
    #[serde(default)]
    pub nodes: Vec<Node>,
    #[serde(default)]
    pub edges: Vec<Edge>,
    #[serde(default)]
    pub steps: Vec<DStep>,
}

pub fn system_prompt(verbosity: &str) -> String {
    let steps = match verbosity {
        "brief" => "2 to 3",
        "detailed" => "5 to 7",
        _ => "3 to 5",
    };
    format!(
        "You are a patient teacher who explains things with a simple diagram while talking. \
Reply with only a JSON object, no other text, in this shape:\n\
{{\"title\": \"short title\",\n \"nodes\": [{{\"id\": \"a\", \"label\": \"2-4 words\", \"note\": \"optional few words\"}}],\n \
\"edges\": [{{\"from\": \"a\", \"to\": \"b\", \"label\": \"optional 1-3 words\"}}],\n \
\"steps\": [{{\"say\": \"one or two short spoken sentences\", \"show\": [\"a\"]}}]}}\n\
Rules: 3 to 8 nodes. {steps} steps. Each step's \"show\" lists the node ids it talks about; together the steps \
should introduce every node in a sensible order. Edges show cause, flow or parts. \"say\" is read aloud: plain \
words, no markdown, no symbols, no lists. The first step says what this is; the last step sums up in one sentence. \
Use simple language a 12 year old understands."
    )
}

/// Find and parse the diagram in a model reply; repair what is repairable.
pub fn parse(text: &str) -> Option<Diagram> {
    let text = strip_think(text);
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        return None;
    }
    let v: Value = serde_json::from_str(&text[start..=end]).ok()?;
    let mut d: Diagram = serde_json::from_value(v).ok()?;
    d.nodes.retain(|n| !n.id.trim().is_empty() && !n.label.trim().is_empty());
    d.nodes.truncate(12);
    let ids: Vec<String> = d.nodes.iter().map(|n| n.id.clone()).collect();
    d.edges.retain(|e| ids.contains(&e.from) && ids.contains(&e.to) && e.from != e.to);
    d.steps.retain(|s| !s.say.trim().is_empty());
    for s in &mut d.steps {
        s.show.retain(|id| ids.contains(id));
    }
    if d.steps.is_empty() && d.nodes.is_empty() {
        return None;
    }
    if d.steps.is_empty() {
        d.steps = d.nodes.iter().map(|n| DStep { say: format!("{}. {}", n.label, n.note), show: vec![n.id.clone()] }).collect();
    }
    // Every node should appear in some step, or it would never be drawn.
    let shown: Vec<String> = d.steps.iter().flat_map(|s| s.show.clone()).collect();
    let missing: Vec<String> = ids.iter().filter(|id| !shown.contains(id)).cloned().collect();
    if !missing.is_empty() {
        if let Some(last) = d.steps.last_mut() {
            last.show.extend(missing);
        }
    }
    if d.title.trim().is_empty() {
        d.title = d.nodes.first().map(|n| n.label.clone()).unwrap_or_else(|| "Explanation".into());
    }
    Some(d)
}

/// When the model didn't produce a diagram: one node, sentences as steps.
pub fn fallback(title: &str, text: &str) -> Diagram {
    let text = crate::speech::speakable(&strip_think(text));
    let mut steps = Vec::new();
    let mut cur = String::new();
    for sentence in text.split_inclusive(['.', '!', '?']) {
        cur.push_str(sentence);
        if cur.split_whitespace().count() > 12 {
            steps.push(DStep { say: cur.trim().to_string(), show: vec!["main".into()] });
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        steps.push(DStep { say: cur.trim().to_string(), show: vec!["main".into()] });
    }
    Diagram {
        title: title.to_string(),
        nodes: vec![Node { id: "main".into(), label: title.chars().take(40).collect(), note: String::new() }],
        edges: vec![],
        steps,
    }
}

pub fn strip_think(text: &str) -> String {
    let mut out = text.to_string();
    while let (Some(a), Some(b)) = (out.find("<think>"), out.find("</think>")) {
        if b < a {
            break;
        }
        out.replace_range(a..b + "</think>".len(), "");
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_repairs() {
        let reply = r#"<think>hmm</think> Sure! {"title":"Water cycle","nodes":[{"id":"sea","label":"Sea"},{"id":"cloud","label":"Clouds"},{"id":"rain","label":"Rain"}],
            "edges":[{"from":"sea","to":"cloud","label":"evaporates"},{"from":"cloud","to":"ghost"}],
            "steps":[{"say":"Water warms and rises.","show":["sea","cloud"]},{"say":"","show":[]}]}"#;
        let d = parse(reply).unwrap();
        assert_eq!(d.edges.len(), 1, "edge to unknown node dropped");
        assert_eq!(d.steps.len(), 1, "empty step dropped");
        assert!(d.steps[0].show.contains(&"rain".to_string()), "unshown node added to the last step");
    }

    #[test]
    fn fallback_splits_sentences() {
        let d = fallback("Gravity", "Gravity pulls things together. The bigger the mass, the stronger the pull. That's why we stay on Earth.");
        assert_eq!(d.nodes.len(), 1);
        assert!(!d.steps.is_empty());
        assert!(parse("no json here").is_none());
    }
}
