use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, RANGE};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use tokio::sync::Semaphore;
use tokio::time::sleep;
use what_llm_core::catalog::{quant_quality_retention, ArchitectureSpec, QuantVariant};
use what_llm_core::gguf::{parse_gguf_header, parse_shard_info, GgufError};

const HF_API_BASE: &str = "https://huggingface.co/api/models";
const HF_RESOLVE_BASE: &str = "https://huggingface.co";

#[derive(Debug, Clone, Deserialize)]
pub struct HfModelSummary {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(rename = "lastModified", default)]
    pub last_modified: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct HfClient {
    http: Client,
    token: Option<String>,
    limiter: Arc<Semaphore>,
}

impl HfClient {
    pub fn new(token: Option<String>, max_concurrency: usize) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .user_agent(concat!("what-llm-indexer/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self {
            http,
            token: token.filter(|t| !t.trim().is_empty()),
            limiter: Arc::new(Semaphore::new(max_concurrency.clamp(1, 8))),
        })
    }

    async fn send_with_backoff(&self, build_req: impl Fn() -> reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let _permit = self.limiter.acquire().await?;
        let mut delay = Duration::from_secs(1);

        for attempt in 0..5 {
            let mut req = build_req();
            if let Some(ref tok) = self.token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await?;
            let status = resp.status();
            if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                if attempt == 4 {
                    return Err(anyhow!("Hugging Face returned HTTP {status} after retries"));
                }
                sleep(delay).await;
                delay *= 2;
                continue;
            }
            return Ok(resp);
        }
        Err(anyhow!("Exhausted retry attempts for Hugging Face API"))
    }

    /// Queries trending GGUF repos (overall + per trusted quantizer) and deduplicates by repo ID.
    pub async fn discover_gguf_repos(&self, trusted_quantizers: &[String]) -> Result<Vec<HfModelSummary>> {
        let mut by_id: HashMap<String, HfModelSummary> = HashMap::new();

        // 1. Global trending GGUF models
        let trending_url = format!("{HF_API_BASE}?filter=gguf&sort=trendingScore&direction=-1&limit=100");
        if let Ok(list) = self.fetch_model_list(&trending_url).await {
            for m in list {
                by_id.entry(m.id.clone()).or_insert(m);
            }
        }

        // 2. Top trending/downloaded repos per primary quantizer namespace
        for org in trusted_quantizers.iter().take(5) {
            let url = format!(
                "{HF_API_BASE}?author={org}&filter=gguf&sort=trendingScore&direction=-1&limit=40"
            );
            if let Ok(list) = self.fetch_model_list(&url).await {
                for m in list {
                    by_id.entry(m.id.clone()).or_insert(m);
                }
            }
        }

        let mut models: Vec<HfModelSummary> = by_id.into_values().collect();
        models.sort_by(|a, b| b.downloads.cmp(&a.downloads).then_with(|| b.likes.cmp(&a.likes)));
        Ok(models)
    }

    async fn fetch_model_list(&self, url: &str) -> Result<Vec<HfModelSummary>> {
        let resp = self
            .send_with_backoff(|| self.http.get(url))
            .await
            .with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            return Err(anyhow!("GET {url} returned HTTP {}", resp.status()));
        }
        Ok(resp.json::<Vec<HfModelSummary>>().await?)
    }

    /// Lists GGUF files in a repo, groups shards, selects preferred quants, and parses the GGUF header remotely.
    pub async fn inspect_repo(
        &self,
        repo_id: &str,
        preferred_quants: &[String],
    ) -> Result<Option<(ArchitectureSpec, Vec<QuantVariant>)>> {
        let tree_url = format!("{HF_API_BASE}/{repo_id}/tree/main?recursive=true");
        let resp = self.send_with_backoff(|| self.http.get(&tree_url)).await?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let entries: Vec<HfTreeEntry> = resp.json().await?;

        // Collect all .gguf weight files (skip mmproj / imatrix / draft / mtp auxiliary files).
        let gguf_files: Vec<&HfTreeEntry> = entries
            .iter()
            .filter(|e| e.entry_type == "file")
            .filter(|e| {
                let lower = e.path.to_ascii_lowercase();
                lower.ends_with(".gguf")
                    && !lower.contains("mmproj")
                    && !lower.contains("imatrix")
                    && !lower.contains("vocab")
                    && !lower.contains("draft")
                    && !lower.contains("-mtp")
                    && !lower.contains("_mtp")
            })
            .collect();

        if gguf_files.is_empty() {
            return Ok(None);
        }

        // Group shards by (quant_name, shard_prefix_or_path) so we never mix distinct variants
        // or let tiny sidecar files overwrite full multi-shard weights.
        let mut by_quant: BTreeMap<String, HashMap<String, (String, u64)>> = BTreeMap::new();

        for file in &gguf_files {
            let Some(quant_name) = match_preferred_quant(&file.path, preferred_quants) else {
                continue;
            };
            let size = match file.size {
                Some(s) if s > 0 => s,
                _ => self.fetch_content_length(repo_id, &file.path).await.unwrap_or(0),
            };
            if size == 0 {
                continue;
            }

            let quant_variants = by_quant.entry(quant_name).or_default();
            if let Some(shard) = parse_shard_info(&file.path) {
                let entry = quant_variants
                    .entry(shard.prefix.clone())
                    .or_insert_with(|| (file.path.clone(), 0));
                if shard.index == 1 {
                    entry.0 = file.path.clone();
                }
                entry.1 = entry.1.saturating_add(size);
            } else {
                quant_variants.insert(file.path.clone(), (file.path.clone(), size));
            }
        }

        // For each quant name, pick the largest candidate (preferring full model weights over auxiliary files).
        let mut grouped: BTreeMap<String, (String, u64)> = BTreeMap::new();
        for (quant_name, variants) in by_quant {
            if let Some((_, best)) = variants.into_iter().max_by_key(|(_, (_, sz))| *sz) {
                grouped.insert(quant_name, best);
            }
        }

        // Filter out implausibly small outlier files (< 20% of median/max quant size).
        if let Some(max_size) = grouped.values().map(|(_, s)| *s).max() {
            let min_plausible = max_size / 5;
            grouped.retain(|_, (_, s)| *s >= min_plausible);
        }

        if grouped.is_empty() {
            return Ok(None);
        }

        // Parse GGUF binary header remotely via HTTP Range from the first selected quant.
        let (sample_quant, (sample_file, sample_bytes)) = grouped
            .iter()
            .next()
            .map(|(q, (f, b))| (q.clone(), (f.clone(), *b)))
            .ok_or_else(|| anyhow!("no quant files"))?;

        let size_based_params_b = estimate_params_b_from_quant_bytes(&sample_quant, sample_bytes);
        let arch = self
            .fetch_gguf_architecture(repo_id, &sample_file, size_based_params_b)
            .await?;

        let mut quants: Vec<QuantVariant> = grouped
            .into_iter()
            .map(|(quant_name, (filename, total_bytes))| QuantVariant {
                quality_retention: quant_quality_retention(&quant_name),
                quant_name,
                hf_repo: repo_id.to_string(),
                filename,
                file_size_bytes: total_bytes,
            })
            .collect();

        // Sort largest/highest-quality first
        quants.sort_by_key(|a| std::cmp::Reverse(a.file_size_bytes));

        Ok(Some((arch, quants)))
    }

    async fn fetch_content_length(&self, repo_id: &str, filepath: &str) -> Result<u64> {
        let url = format!("{HF_RESOLVE_BASE}/{repo_id}/resolve/main/{filepath}");
        let resp = self.send_with_backoff(|| self.http.head(&url)).await?;
        let len = resp
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| anyhow!("missing Content-Length for {repo_id}/{filepath}"))?;
        Ok(len)
    }

    async fn fetch_gguf_architecture(
        &self,
        repo_id: &str,
        filepath: &str,
        size_based_params_b: Option<f32>,
    ) -> Result<ArchitectureSpec> {
        let url = format!("{HF_RESOLVE_BASE}/{repo_id}/resolve/main/{filepath}");
        // Escalating HTTP Range sizes: 64 KiB -> 256 KiB -> 1 MiB -> 4 MiB (never downloads weights).
        let ranges = [65_535u64, 262_143, 1_048_575, 4_194_303];

        for end_byte in ranges {
            let range_header = format!("bytes=0-{end_byte}");
            let resp = self
                .send_with_backoff(|| self.http.get(&url).header(RANGE, &range_header))
                .await?;
            if !(resp.status() == StatusCode::PARTIAL_CONTENT || resp.status().is_success()) {
                return Err(anyhow!(
                    "Range GET {url} returned HTTP {}",
                    resp.status()
                ));
            }
            let bytes = resp.bytes().await?;
            match parse_gguf_header(&bytes) {
                Ok(header) => {
                    let fallback_b = infer_params_b_from_name(repo_id).or(size_based_params_b);
                    return header
                        .to_architecture_spec(fallback_b)
                        .with_context(|| format!("extracting architecture from {repo_id}/{filepath}"));
                }
                Err(GgufError::NeedMoreBytes) => continue,
                Err(e) => {
                    return Err(anyhow!("GGUF header parse error for {repo_id}/{filepath}: {e}"));
                }
            }
        }

        Err(anyhow!(
            "GGUF header exceeded 4 MiB range cap for {repo_id}/{filepath}"
        ))
    }
}

fn match_preferred_quant(path: &str, preferred: &[String]) -> Option<String> {
    let upper = path.to_ascii_uppercase();
    // Skip dynamic unsloth variants that duplicate standard quants unless no standard exists?
    // Actually matching preferred quant token cleanly works well; prefer non-XL when both exist.
    for q in preferred {
        let q_up = q.to_ascii_uppercase();
        if upper.contains(&format!("-{q_up}."))
            || upper.contains(&format!(".{q_up}."))
            || upper.contains(&format!("_{q_up}."))
            || upper.contains(&format!("-{q_up}-"))
            || upper.contains(&format!("/{q_up}/"))
            || upper.contains(&format!("-UD-{q_up}."))
            || upper.contains(&format!("-UD-{q_up}-"))
        {
            return Some(q.clone());
        }
    }
    None
}

pub fn estimate_params_b_from_quant_bytes(quant_name: &str, bytes: u64) -> Option<f32> {
    if bytes == 0 {
        return None;
    }
    let q = quant_name.to_ascii_uppercase();
    let bytes_per_param: f64 = if q.contains("Q8_0") {
        1.06
    } else if q.contains("Q6_K") {
        0.82
    } else if q.contains("Q5_K") {
        0.71
    } else if q.contains("Q4_K") {
        0.60
    } else if q.contains("IQ4_XS") {
        0.53
    } else {
        0.65
    };
    Some(((bytes as f64 / bytes_per_param) / 1e9) as f32)
}

pub fn infer_params_b_from_name(repo_id: &str) -> Option<f32> {
    let upper = repo_id.to_ascii_uppercase();
    for token in upper.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
        if let Some(num) = token.strip_suffix('B') {
            if let Ok(v) = num.parse::<f32>() {
                if v > 0.1 && v < 2000.0 {
                    return Some(v);
                }
            }
        }
    }
    None
}
