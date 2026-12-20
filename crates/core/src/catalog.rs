use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use directories::ProjectDirs;
use reqwest::header::{ETAG, IF_NONE_MATCH};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const CURRENT_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_CATALOG_URL: &str =
    "https://github.com/forddyce/what-llm/releases/download/catalog-latest/models.json.zst";

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("HTTP sync error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Unsupported catalog schema version: {0} (expected <= {CURRENT_SCHEMA_VERSION})")]
    UnsupportedSchemaVersion(u32),
    #[error("Remote catalog returned HTTP {0}")]
    UnexpectedStatus(u16),
    #[error("Could not determine OS cache directory")]
    NoCacheDir,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Vision,
    Embedding,
    AudioStt,
    ImageGen,
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Modality::Text => write!(f, "text"),
            Modality::Vision => write!(f, "vision"),
            Modality::Embedding => write!(f, "embedding"),
            Modality::AudioStt => write!(f, "stt"),
            Modality::ImageGen => write!(f, "image"),
        }
    }
}

impl FromStr for Modality {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text" | "llm" | "chat" => Ok(Modality::Text),
            "vision" | "vlm" | "multimodal" => Ok(Modality::Vision),
            "embedding" | "embed" | "embeddings" => Ok(Modality::Embedding),
            "audio_stt" | "audio-stt" | "stt" | "whisper" | "audio" => Ok(Modality::AudioStt),
            "image_gen" | "image-gen" | "image" | "flux" | "diffusion" => Ok(Modality::ImageGen),
            other => Err(format!("unknown modality '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UseCase {
    Coding,
    General,
    Reasoning,
    Agentic,
    FastChat,
    Vision,
    Embedding,
    Stt,
    ImageGen,
}

impl fmt::Display for UseCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UseCase::Coding => write!(f, "coding"),
            UseCase::General => write!(f, "general"),
            UseCase::Reasoning => write!(f, "reasoning"),
            UseCase::Agentic => write!(f, "agentic"),
            UseCase::FastChat => write!(f, "fast-chat"),
            UseCase::Vision => write!(f, "vision"),
            UseCase::Embedding => write!(f, "embedding"),
            UseCase::Stt => write!(f, "stt"),
            UseCase::ImageGen => write!(f, "image"),
        }
    }
}

impl FromStr for UseCase {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "coding" | "code" => Ok(UseCase::Coding),
            "general" | "chat" | "all" => Ok(UseCase::General),
            "reasoning" | "reason" | "math" => Ok(UseCase::Reasoning),
            "agentic" | "agent" | "tools" => Ok(UseCase::Agentic),
            "fast_chat" | "fast-chat" | "fast" => Ok(UseCase::FastChat),
            "vision" | "vlm" | "ocr" => Ok(UseCase::Vision),
            "embedding" | "embed" | "rag" => Ok(UseCase::Embedding),
            "stt" | "whisper" | "audio" | "transcribe" => Ok(UseCase::Stt),
            "image_gen" | "image-gen" | "image" | "flux" => Ok(UseCase::ImageGen),
            other => Err(format!("unknown task/use-case '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Catalog {
    pub schema_version: u32,
    pub generated_at: String, // ISO-8601 UTC
    pub models: Vec<ModelEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub family: String,
    pub modality: Modality,
    pub use_cases: Vec<UseCase>,
    pub license: Option<String>,
    pub release_date: Option<String>, // YYYY-MM-DD
    pub arch: ArchitectureSpec,
    pub benchmarks: BenchmarkScores,
    pub quants: Vec<QuantVariant>,
    pub ollama_tag: Option<String>,
    #[serde(default)]
    pub vllm_repo: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureSpec {
    pub architecture_name: String,
    pub total_params_b: f32,
    pub active_params_b: f32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_context_length: u32,
    pub is_moe: bool,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantVariant {
    pub quant_name: String,
    pub hf_repo: String,
    pub filename: String,
    pub file_size_bytes: u64,
    pub quality_retention: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BenchmarkScores {
    pub coding: Option<f32>,
    pub reasoning: Option<f32>,
    pub general: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogManifest {
    pub schema_version: u32,
    pub generated_at: String,
    pub sha256: String,
    pub download_url: String,
    pub model_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogSource {
    Embedded,
    Cached,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SyncOutcome {
    Updated {
        generated_at: String,
        model_count: usize,
        cache_path: PathBuf,
    },
    NotModified,
}

impl Catalog {
    pub fn from_zstd_bytes(bytes: &[u8]) -> Result<Self, CatalogError> {
        let mut decoder = zstd::stream::read::Decoder::new(bytes)?;
        let mut json_buf = Vec::new();
        decoder.read_to_end(&mut json_buf)?;
        let catalog: Catalog = serde_json::from_slice(&json_buf)?;
        if catalog.schema_version > CURRENT_SCHEMA_VERSION {
            return Err(CatalogError::UnsupportedSchemaVersion(
                catalog.schema_version,
            ));
        }
        Ok(catalog)
    }

    pub fn to_zstd_bytes(&self, level: i32) -> Result<Vec<u8>, CatalogError> {
        let json_bytes = serde_json::to_vec(self)?;
        let compressed = zstd::stream::encode_all(json_bytes.as_slice(), level)?;
        Ok(compressed)
    }

    pub fn load_zstd_file(path: &Path) -> Result<Self, CatalogError> {
        let bytes = fs::read(path)?;
        Self::from_zstd_bytes(&bytes)
    }

    pub fn save_zstd_file(&self, path: &Path) -> Result<Vec<u8>, CatalogError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let compressed = self.to_zstd_bytes(11)?;
        fs::write(path, &compressed)?;
        Ok(compressed)
    }

    pub fn build_manifest(&self, compressed_bytes: &[u8], download_url: String) -> CatalogManifest {
        let mut hasher = Sha256::new();
        hasher.update(compressed_bytes);
        let sha256 = hex::encode(hasher.finalize());
        CatalogManifest {
            schema_version: self.schema_version,
            generated_at: self.generated_at.clone(),
            sha256,
            download_url,
            model_count: self.models.len(),
        }
    }
}

pub fn cache_dir() -> Result<PathBuf, CatalogError> {
    let dirs = ProjectDirs::from("io", "forddyce", "what-llm").ok_or(CatalogError::NoCacheDir)?;
    Ok(dirs.cache_dir().to_path_buf())
}

pub fn cached_catalog_path() -> Result<PathBuf, CatalogError> {
    Ok(cache_dir()?.join("models.json.zst"))
}

pub fn cached_etag_path() -> Result<PathBuf, CatalogError> {
    Ok(cache_dir()?.join("models.etag"))
}

/// Loads whichever catalog is newer between the embedded snapshot and local cache.
pub fn load_best_catalog(embedded_bytes: &[u8]) -> Result<(Catalog, CatalogSource), CatalogError> {
    let embedded = Catalog::from_zstd_bytes(embedded_bytes)?;
    if let Ok(path) = cached_catalog_path() {
        if path.exists() {
            if let Ok(cached) = Catalog::load_zstd_file(&path) {
                if cached.generated_at >= embedded.generated_at {
                    return Ok((cached, CatalogSource::Cached));
                }
            }
        }
    }
    Ok((embedded, CatalogSource::Embedded))
}

/// Synchronizes the catalog from a remote URL using ETag conditional requests.
pub async fn sync_catalog(
    url: &str,
    timeout: Duration,
    force: bool,
) -> Result<SyncOutcome, CatalogError> {
    let dir = cache_dir()?;
    fs::create_dir_all(&dir)?;
    let catalog_path = dir.join("models.json.zst");
    let etag_path = dir.join("models.etag");

    let client = reqwest::Client::builder()
        .timeout(timeout)
        .user_agent(concat!("what-llm/", env!("CARGO_PKG_VERSION")))
        .build()?;

    let mut req = client.get(url);
    if !force && catalog_path.exists() {
        if let Ok(etag) = fs::read_to_string(&etag_path) {
            let trimmed = etag.trim();
            if !trimmed.is_empty() {
                req = req.header(IF_NONE_MATCH, trimmed);
            }
        }
    }

    let resp = req.send().await?;
    if resp.status() == StatusCode::NOT_MODIFIED {
        return Ok(SyncOutcome::NotModified);
    }
    if !resp.status().is_success() {
        return Err(CatalogError::UnexpectedStatus(resp.status().as_u16()));
    }

    let new_etag = resp
        .headers()
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let bytes = resp.bytes().await?;
    // Validate before overwriting local cache.
    let parsed = Catalog::from_zstd_bytes(&bytes)?;

    let tmp_path = dir.join("models.json.zst.tmp");
    fs::write(&tmp_path, &bytes)?;
    fs::rename(&tmp_path, &catalog_path)?;

    if let Some(etag) = new_etag {
        let _ = fs::write(&etag_path, etag);
    }

    Ok(SyncOutcome::Updated {
        generated_at: parsed.generated_at,
        model_count: parsed.models.len(),
        cache_path: catalog_path,
    })
}

/// Standard quality retention factors for common GGUF quantization formats.
pub fn quant_quality_retention(quant_name: &str) -> f32 {
    let q = quant_name.to_ascii_uppercase();
    if q.contains("FP16") || q.contains("F16") || q.contains("BF16") {
        1.00
    } else if q.contains("Q8_0") {
        0.995
    } else if q.contains("Q6_K") {
        0.985
    } else if q.contains("Q5_K_M") {
        0.975
    } else if q.contains("Q5_K_S") || q.contains("Q5_0") {
        0.968
    } else if q.contains("Q4_K_M") {
        0.955
    } else if q.contains("Q4_K_S") || q.contains("Q4_0") || q.contains("Q4_1") {
        0.945
    } else if q.contains("IQ4_NL") {
        0.948
    } else if q.contains("IQ4_XS") {
        0.935
    } else if q.contains("Q3_K_L") {
        0.915
    } else if q.contains("Q3_K_M") {
        0.900
    } else if q.contains("IQ3_M") || q.contains("IQ3_XS") {
        0.885
    } else if q.contains("Q2_K") || q.contains("IQ2") {
        0.820
    } else {
        0.920
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_roundtrip() {
        let cat = Catalog {
            schema_version: CURRENT_SCHEMA_VERSION,
            generated_at: "2026-12-20T00:00:00Z".to_string(),
            models: vec![],
        };
        let bytes = cat.to_zstd_bytes(3).expect("compress");
        let decoded = Catalog::from_zstd_bytes(&bytes).expect("decompress");
        assert_eq!(decoded.schema_version, CURRENT_SCHEMA_VERSION);
        assert_eq!(decoded.generated_at, cat.generated_at);
    }
}
