use std::collections::HashMap;
use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;
use what_llm_core::catalog::BenchmarkScores;

const OPENROUTER_MODELS_URL: &str = "https://openrouter.ai/api/v1/models";
const AIDER_POLYGLOT_URL: &str =
    "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml";

#[derive(Debug, Default)]
pub struct BenchmarkIndex {
    /// normalized slug -> coding score (0..100)
    pub coding: HashMap<String, f32>,
    /// normalized slug -> reasoning score (0..100)
    pub reasoning: HashMap<String, f32>,
    /// normalized slug -> general score (0..100)
    pub general: HashMap<String, f32>,
    /// normalized slug -> active OpenRouter metadata (e.g. supports vision)
    pub openrouter_vision: HashMap<String, bool>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterResponse {
    #[serde(default)]
    data: Vec<OpenRouterModel>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterModel {
    id: String,
    #[serde(default)]
    architecture: Option<OpenRouterArch>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterArch {
    #[serde(default)]
    input_modalities: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct AiderEntry {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    pass_rate_2: Option<f32>,
    #[serde(default)]
    pass_rate_1: Option<f32>,
}

impl BenchmarkIndex {
    /// Fetches open-licensed benchmark & metadata signals with graceful degradation if any endpoint is unreachable.
    pub async fn fetch_all() -> Self {
        let mut idx = Self::default();
        let Ok(client) = Client::builder()
            .timeout(Duration::from_secs(20))
            .user_agent(concat!("what-llm-indexer/", env!("CARGO_PKG_VERSION")))
            .build()
        else {
            return idx;
        };

        // 1. OpenRouter active open-weight models list
        if let Ok(resp) = client.get(OPENROUTER_MODELS_URL).send().await {
            if resp.status().is_success() {
                if let Ok(parsed) = resp.json::<OpenRouterResponse>().await {
                    for m in parsed.data {
                        let slug = normalize_model_key(&m.id);
                        let is_vision = m
                            .architecture
                            .as_ref()
                            .is_some_and(|a| a.input_modalities.iter().any(|x| x == "image"));
                        idx.openrouter_vision.insert(slug.clone(), is_vision);
                        // Active OpenRouter presence gives a baseline general signal if no leaderboard row exists.
                        idx.general.entry(slug).or_insert(68.0);
                    }
                }
            }
        }

        // 2. Aider Polyglot Leaderboard YAML (open source coding benchmark)
        if let Ok(resp) = client.get(AIDER_POLYGLOT_URL).send().await {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    if let Ok(entries) = serde_yaml::from_str::<Vec<AiderEntry>>(&text) {
                        for row in entries {
                            let Some(model_name) = row.model else {
                                continue;
                            };
                            let Some(score) = row.pass_rate_2.or(row.pass_rate_1) else {
                                continue;
                            };
                            let key = normalize_model_key(&model_name);
                            let clamped = score.clamp(0.0, 100.0);
                            idx.coding
                                .entry(key)
                                .and_modify(|s| *s = s.max(clamped))
                                .or_insert(clamped);
                        }
                    }
                }
            }
        }

        idx
    }

    pub fn lookup_scores(&self, model_id: &str, params_b: f32) -> BenchmarkScores {
        let key = normalize_model_key(model_id);
        let coding = find_best_match(&self.coding, &key);
        let reasoning = find_best_match(&self.reasoning, &key);
        let mut general = find_best_match(&self.general, &key);

        // Conservative size-based baseline when no exact external benchmark row matched yet
        // (keeps ranking sensible without fabricating extreme scores).
        if coding.is_none() && reasoning.is_none() && general.is_none() {
            let baseline = (45.0 + params_b.max(1.0).ln() * 8.5).clamp(45.0, 82.0);
            general = Some(baseline);
        }

        BenchmarkScores {
            coding,
            reasoning,
            general,
        }
    }

    pub fn is_vision_model(&self, model_id: &str) -> bool {
        let key = normalize_model_key(model_id);
        self.openrouter_vision
            .iter()
            .find(|(k, _)| k.contains(&key) || key.contains(k.as_str()))
            .is_some_and(|(_, &v)| v)
    }
}

fn find_best_match(map: &HashMap<String, f32>, key: &str) -> Option<f32> {
    if let Some(&exact) = map.get(key) {
        return Some(exact);
    }
    let mut best: Option<(usize, f32)> = None;
    for (k, &v) in map {
        if k.contains(key) || key.contains(k.as_str()) {
            let diff = k.len().abs_diff(key.len());
            if best.is_none_or(|(best_diff, _)| diff < best_diff) {
                best = Some((diff, v));
            }
        }
    }
    best.map(|(_, v)| v)
}

pub fn normalize_model_key(raw: &str) -> String {
    let base = raw.rsplit('/').next().unwrap_or(raw);
    let lower = base.to_ascii_lowercase();
    let stripped = lower
        .trim_end_matches("-gguf")
        .trim_end_matches("_gguf")
        .trim_end_matches("-instruct")
        .trim_end_matches("-it")
        .trim_end_matches("-chat");
    stripped
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}
