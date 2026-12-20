mod benchmarks;
mod huggingface;
mod seed;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::Parser;
use serde::Deserialize;
use what_llm_core::catalog::{
    Catalog, Modality, ModelEntry, UseCase, CURRENT_SCHEMA_VERSION, DEFAULT_CATALOG_URL,
};

use crate::benchmarks::BenchmarkIndex;
use crate::huggingface::HfClient;

#[derive(Debug, Parser)]
#[command(
    name = "what-llm-indexer",
    about = "Builds compressed model catalog snapshots from Hugging Face GGUF headers and open benchmarks"
)]
struct Args {
    /// Path to curated model families TOML whitelist
    #[arg(long, default_value = "data/families.toml")]
    families: PathBuf,

    /// Output path for compressed zstd catalog
    #[arg(long, default_value = "data/models.json.zst")]
    output: PathBuf,

    /// Optional output path for manifest.json
    #[arg(long)]
    manifest: Option<PathBuf>,

    /// Public download URL recorded in manifest.json
    #[arg(long, default_value = DEFAULT_CATALOG_URL)]
    download_url: String,

    /// Maximum number of Hugging Face repos to inspect (0 = unlimited per family caps)
    #[arg(long, default_value_t = 0)]
    limit: usize,

    /// Generate only the curated offline seed catalog without hitting external APIs
    #[arg(long)]
    seed_only: bool,

    /// Max concurrent HTTP requests to Hugging Face
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
}

#[derive(Debug, Deserialize)]
struct FamiliesConfig {
    trusted_quantizers: Vec<String>,
    preferred_quants: Vec<String>,
    families: Vec<FamilySpec>,
}

#[derive(Debug, Deserialize)]
struct FamilySpec {
    id: String,
    match_patterns: Vec<String>,
    modality: Modality,
    use_cases: Vec<UseCase>,
    max_models: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let catalog = if args.seed_only {
        eprintln!("Generating curated seed catalog...");
        seed::build_seed_catalog()
    } else {
        build_live_catalog(&args).await?
    };

    let compressed = catalog
        .save_zstd_file(&args.output)
        .with_context(|| format!("writing {}", args.output.display()))?;

    eprintln!(
        "Wrote {} models to {} ({:.1} KiB compressed)",
        catalog.models.len(),
        args.output.display(),
        compressed.len() as f64 / 1024.0
    );

    if let Some(manifest_path) = &args.manifest {
        let manifest = catalog.build_manifest(&compressed, args.download_url.clone());
        if let Some(parent) = manifest_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(manifest_path, serde_json::to_string_pretty(&manifest)?)?;
        eprintln!("Wrote manifest to {}", manifest_path.display());
    }

    Ok(())
}

async fn build_live_catalog(args: &Args) -> Result<Catalog> {
    let config_raw = fs::read_to_string(&args.families)
        .with_context(|| format!("reading {}", args.families.display()))?;
    let config: FamiliesConfig = toml::from_str(&config_raw)
        .with_context(|| format!("parsing {}", args.families.display()))?;

    let hf_token = std::env::var("HF_TOKEN").ok();
    let hf = HfClient::new(hf_token, args.concurrency)?;

    eprintln!("Fetching open benchmark signals (OpenRouter + Aider Polyglot)...");
    let bench_index = BenchmarkIndex::fetch_all().await;

    eprintln!("Discovering active GGUF repos from Hugging Face...");
    let repos = hf.discover_gguf_repos(&config.trusted_quantizers).await?;
    eprintln!("Discovered {} candidate GGUF repos", repos.len());

    let trusted_lower: Vec<String> = config
        .trusted_quantizers
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let mut per_family_count: HashMap<String, usize> = HashMap::new();
    let mut seen_slugs: HashMap<String, ModelEntry> = HashMap::new();
    let mut inspected = 0usize;

    for repo in repos {
        if args.limit > 0 && inspected >= args.limit {
            break;
        }
        let Some((author, repo_name)) = repo.id.split_once('/') else {
            continue;
        };
        if !trusted_lower.contains(&author.to_ascii_lowercase()) {
            continue;
        }
        let repo_lower = repo_name.to_ascii_lowercase();
        let Some(fam) = config.families.iter().find(|f| {
            f.match_patterns
                .iter()
                .any(|pat| repo_lower.contains(&pat.to_ascii_lowercase()))
        }) else {
            continue;
        };

        let count = per_family_count.entry(fam.id.clone()).or_insert(0);
        if *count >= fam.max_models {
            continue;
        }

        let canonical_id = canonical_slug(repo_name);
        if seen_slugs.contains_key(&canonical_id) {
            continue;
        }

        eprintln!("Inspecting GGUF header: {}", repo.id);
        match hf.inspect_repo(&repo.id, &config.preferred_quants).await {
            Ok(Some((arch, quants))) => {
                let mut modality = fam.modality;
                if modality == Modality::Text
                    && (repo_lower.contains("-vl") || bench_index.is_vision_model(&canonical_id))
                {
                    modality = Modality::Vision;
                }
                let benchmarks = bench_index.lookup_scores(&canonical_id, arch.total_params_b);
                let license = repo
                    .tags
                    .iter()
                    .find_map(|t| t.strip_prefix("license:").map(|s| s.to_string()));
                let release_date = repo
                    .last_modified
                    .as_deref()
                    .and_then(|s| s.get(0..10))
                    .map(|s| s.to_string());

                let entry = ModelEntry {
                    id: canonical_id.clone(),
                    name: pretty_name(repo_name),
                    family: fam.id.clone(),
                    modality,
                    use_cases: fam.use_cases.clone(),
                    license,
                    release_date,
                    arch,
                    benchmarks,
                    quants,
                    ollama_tag: infer_ollama_tag(&canonical_id),
                    vllm_repo: None,
                };
                seen_slugs.insert(canonical_id, entry);
                *count += 1;
                inspected += 1;
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("  Skipping {} ({err})", repo.id);
            }
        }
    }

    // Ensure curated multimodal models (embeddings, Whisper STT, Flux) are present for `--stack` mode.
    for mm in seed::curated_multimodal_models() {
        seen_slugs.entry(mm.id.clone()).or_insert(mm);
    }

    let mut models: Vec<ModelEntry> = seen_slugs.into_values().collect();
    models.sort_by(|a, b| a.id.cmp(&b.id));

    Ok(Catalog {
        schema_version: CURRENT_SCHEMA_VERSION,
        generated_at: Utc::now().to_rfc3339(),
        models,
    })
}

fn canonical_slug(repo_name: &str) -> String {
    let lower = repo_name.to_ascii_lowercase();
    let trimmed = lower
        .trim_end_matches("-gguf")
        .trim_end_matches("_gguf")
        .trim_end_matches("-instruct")
        .trim_end_matches("-it");
    trimmed.replace('_', "-")
}

fn pretty_name(repo_name: &str) -> String {
    repo_name
        .trim_end_matches("-GGUF")
        .trim_end_matches("-gguf")
        .trim_end_matches("_GGUF")
        .replace('-', " ")
}

fn infer_ollama_tag(slug: &str) -> Option<String> {
    if slug.starts_with("qwen3-") {
        let size = slug.strip_prefix("qwen3-")?;
        if size.starts_with("30b") {
            return Some("qwen3:30b".to_string());
        }
        return Some(format!("qwen3:{size}"));
    }
    if slug.starts_with("qwen2.5-coder-") {
        let size = slug.strip_prefix("qwen2.5-coder-")?;
        return Some(format!("qwen2.5-coder:{size}"));
    }
    if slug.starts_with("gemma-3-") {
        let size = slug.strip_prefix("gemma-3-")?;
        return Some(format!("gemma3:{size}"));
    }
    if slug.starts_with("llama-3.3-") {
        let size = slug.strip_prefix("llama-3.3-")?;
        return Some(format!("llama3.3:{size}"));
    }
    if slug.starts_with("llama-3.1-") {
        let size = slug.strip_prefix("llama-3.1-")?;
        return Some(format!("llama3.1:{size}"));
    }
    if slug.starts_with("phi-4") {
        return Some("phi4:14b".to_string());
    }
    if slug.starts_with("gpt-oss-") {
        let size = slug.strip_prefix("gpt-oss-")?;
        return Some(format!("gpt-oss:{size}"));
    }
    None
}
