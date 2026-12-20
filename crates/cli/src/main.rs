mod tui;
mod ui;

use std::fs;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use what_llm_core::catalog::{
    cache_dir, load_best_catalog, sync_catalog, Modality, SyncOutcome, UseCase, DEFAULT_CATALOG_URL,
};
use what_llm_core::commands::{generate_commands, RuntimeFilter};
use what_llm_core::fit::{evaluate_stack, recommend_models, FitOptions, KvCacheType};
use what_llm_core::hardware::{detect_hardware, HardwareOverrides};

use crate::tui::{run_tui, TuiInitialConfig};
use crate::ui::{
    print_hardware_summary, print_recommendations_table, print_stack_evaluation, JsonReport,
    JsonStackReport, RecommendationWithCommands, StackComponentWithCommands,
};

const EMBEDDED_CATALOG: &[u8] = include_bytes!("../../../data/models.json.zst");
const AUTO_SYNC_INTERVAL_SECS: u64 = 6 * 60 * 60; // 6 hours

#[derive(Debug, Parser)]
#[command(
    name = "what-llm",
    version,
    about = "Inspect machine hardware and recommend optimal local AI models with ready-to-run commands"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Filter by task (coding, general, reasoning, agentic, fast-chat, vision, embedding, stt, image)
    #[arg(long)]
    task: Option<String>,

    /// Filter by modality (text, vision, embedding, stt, image)
    #[arg(long)]
    modality: Option<String>,

    /// Evaluate a simultaneous multi-model stack (e.g. coding+embedding+stt+image)
    #[arg(long)]
    stack: Option<String>,

    /// Target context window length in tokens
    #[arg(long, default_value_t = 8192)]
    context: u32,

    /// Force KV cache data type (fp16, q8_0, q4_0); omit for automatic VRAM optimization
    #[arg(long)]
    kv_cache: Option<String>,

    /// Runtime commands to display (all, llama-cpp, ollama, vllm)
    #[arg(long, default_value = "all")]
    runtime: String,

    /// Simulate total VRAM in GiB (overrides host GPU VRAM probe)
    #[arg(long)]
    vram: Option<f64>,

    /// Simulate total system RAM in GiB
    #[arg(long)]
    ram: Option<f64>,

    /// Simulate GPU model name (e.g. "RTX 3090", "Apple M1 Max")
    #[arg(long)]
    gpu: Option<String>,

    /// Simulate number of identical GPUs (e.g. --gpu "RTX 3090" --vram 48 --gpu-count 2)
    #[arg(long)]
    gpu_count: Option<usize>,

    /// Override measured RAM bandwidth in GB/s
    #[arg(long)]
    ram_bw: Option<f64>,

    /// Skip the ~1s system RAM bandwidth micro-benchmark
    #[arg(long)]
    no_bench: bool,

    /// Include slower (<10 tok/s) models without heavy ranking penalty
    #[arg(long)]
    allow_slow: bool,

    /// Show all fitting quant variants instead of only the best quant per model
    #[arg(long)]
    all_quants: bool,

    /// Maximum number of model recommendations to show
    #[arg(long, default_value_t = 10)]
    limit: usize,

    /// Launch the interactive full-screen terminal UI (ratatui)
    #[arg(long)]
    tui: bool,

    /// Only inspect and display host hardware + bandwidth benchmark
    #[arg(long)]
    hardware_only: bool,

    /// Output machine-readable JSON for scripts and agents
    #[arg(long)]
    json: bool,

    /// Offline mode: never contact remote endpoints for catalog updates
    #[arg(long)]
    offline: bool,

    /// Override remote catalog download URL
    #[arg(long, default_value = DEFAULT_CATALOG_URL)]
    catalog_url: String,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch the interactive full-screen terminal UI
    Tui,
    /// Force-refresh the local model catalog cache from GitHub Releases
    Update {
        /// Optional custom catalog URL
        #[arg(long, default_value = DEFAULT_CATALOG_URL)]
        url: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let launch_tui = cli.tui || matches!(cli.command, Some(Commands::Tui));

    if let Some(Commands::Update { url }) = cli.command {
        return run_update(&url).await;
    }

    let runtime_filter = RuntimeFilter::from_str(&cli.runtime).map_err(|e| anyhow!(e))?;
    let task_filter = cli
        .task
        .as_deref()
        .map(UseCase::from_str)
        .transpose()
        .map_err(|e| anyhow!(e))?;
    let modality_filter = cli
        .modality
        .as_deref()
        .map(Modality::from_str)
        .transpose()
        .map_err(|e| anyhow!(e))?;
    let kv_override = cli
        .kv_cache
        .as_deref()
        .map(KvCacheType::from_str)
        .transpose()
        .map_err(|e| anyhow!(e))?;

    let overrides = HardwareOverrides {
        vram_gb: cli.vram,
        ram_gb: cli.ram,
        gpu_name: cli.gpu.clone(),
        gpu_count: cli.gpu_count,
        ram_bandwidth_gb_s: cli.ram_bw,
        run_benchmark: !cli.no_bench,
    };

    // Kick off bounded async catalog sync concurrently with hardware detection & RAM benchmark
    // only when online and past the auto-sync cooldown window.
    let should_auto_sync = !cli.offline && !cli.hardware_only && should_attempt_auto_sync();
    let sync_handle = if should_auto_sync {
        let url = cli.catalog_url.clone();
        Some(tokio::spawn(async move {
            mark_sync_attempt();
            let _ = sync_catalog(&url, Duration::from_millis(2500), false).await;
        }))
    } else {
        None
    };

    // Run hardware probe (+ optional ~800ms RAM benchmark) on blocking thread pool.
    let hw = tokio::task::spawn_blocking(move || detect_hardware(&overrides))
        .await
        .context("hardware detection task failed")?;

    if cli.hardware_only {
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&hw)?);
        } else {
            print_hardware_summary(&hw);
        }
        return Ok(());
    }

    if let Some(handle) = sync_handle {
        // Bounded wait so CLI stays snappy even on flaky networks.
        let _ = tokio::time::timeout(Duration::from_millis(1500), handle).await;
    }

    let (catalog, source) = load_best_catalog(EMBEDDED_CATALOG)
        .context("failed to load embedded or cached model catalog")?;

    if launch_tui {
        let initial_stack = cli
            .stack
            .as_deref()
            .map(parse_stack_slots)
            .transpose()?;
        let cfg = TuiInitialConfig {
            context_length: cli.context,
            task: task_filter,
            modality: modality_filter,
            kv_cache: kv_override,
            runtime: runtime_filter,
            allow_slow: cli.allow_slow,
            all_quants: cli.all_quants,
            initial_stack,
        };
        if let Some(printed) = run_tui(catalog, source, hw, cfg)? {
            print!("{printed}");
        }
        return Ok(());
    }

    let opts = FitOptions {
        context_length: cli.context,
        task: task_filter,
        modality: modality_filter,
        kv_cache: kv_override,
        allow_slow: cli.allow_slow,
        tensor_parallel: runtime_filter == RuntimeFilter::Vllm,
        all_quants: cli.all_quants,
    };

    if let Some(stack_raw) = &cli.stack {
        let slots = parse_stack_slots(stack_raw)?;
        let eval = evaluate_stack(&catalog, &hw, &slots, &opts);
        if cli.json {
            let report = JsonStackReport {
                hardware: hw.clone(),
                catalog_source: source,
                catalog_generated_at: catalog.generated_at,
                verdict: eval.verdict,
                total_vram_used_bytes: eval.total_vram_used_bytes,
                total_ram_used_bytes: eval.total_ram_used_bytes,
                usable_vram_bytes: eval.usable_vram_bytes,
                usable_ram_bytes: eval.usable_ram_bytes,
                components: eval
                    .components
                    .into_iter()
                    .map(|c| {
                        let cmds = c
                            .assessment
                            .as_ref()
                            .map(|f| generate_commands(f, &hw, runtime_filter));
                        StackComponentWithCommands {
                            role: c.role.to_string(),
                            fit: c.assessment,
                            commands: cmds,
                            note: c.note,
                        }
                    })
                    .collect(),
                notes: eval.notes,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print_hardware_summary(&hw);
            print_stack_evaluation(&eval, &hw, runtime_filter);
        }
        return Ok(());
    }

    let mut recs = recommend_models(&catalog, &hw, &opts);
    recs.truncate(cli.limit);

    if cli.json {
        let items = recs
            .into_iter()
            .map(|fit| {
                let commands = generate_commands(&fit, &hw, runtime_filter);
                RecommendationWithCommands { fit, commands }
            })
            .collect();
        let report = JsonReport {
            hardware: hw,
            catalog_source: source,
            catalog_generated_at: catalog.generated_at,
            recommendations: items,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_hardware_summary(&hw);
        print_recommendations_table(
            &recs,
            &hw,
            runtime_filter,
            cli.context,
            source,
            &catalog.generated_at,
        );
    }

    Ok(())
}

async fn run_update(url: &str) -> Result<()> {
    println!("Checking for catalog updates at {url} ...");
    match sync_catalog(url, Duration::from_secs(15), true).await {
        Ok(SyncOutcome::Updated {
            generated_at,
            model_count,
            cache_path,
        }) => {
            mark_sync_attempt();
            println!(
                "Catalog updated: {model_count} models (generated {generated_at}) -> {}",
                cache_path.display()
            );
            Ok(())
        }
        Ok(SyncOutcome::NotModified) => {
            mark_sync_attempt();
            println!("Local catalog cache is already up to date.");
            Ok(())
        }
        Err(err) => Err(anyhow!("Failed to update catalog: {err}")),
    }
}

fn parse_stack_slots(raw: &str) -> Result<Vec<UseCase>> {
    let mut slots = Vec::new();
    for part in raw.split(['+', ',']) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let role = UseCase::from_str(trimmed).map_err(|e| anyhow!(e))?;
        slots.push(role);
    }
    if slots.is_empty() {
        return Err(anyhow!(
            "empty --stack specification (example: --stack coding+embedding+stt+image)"
        ));
    }
    Ok(slots)
}

fn should_attempt_auto_sync() -> bool {
    let Ok(dir) = cache_dir() else {
        return false;
    };
    let stamp_path = dir.join("last_sync_check");
    let Ok(raw) = fs::read_to_string(stamp_path) else {
        return true;
    };
    let Ok(last_ts) = raw.trim().parse::<u64>() else {
        return true;
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    now.saturating_sub(last_ts) >= AUTO_SYNC_INTERVAL_SECS
}

fn mark_sync_attempt() {
    if let Ok(dir) = cache_dir() {
        let _ = fs::create_dir_all(&dir);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = fs::write(dir.join("last_sync_check"), now.to_string());
    }
}
