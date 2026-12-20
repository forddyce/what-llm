use comfy_table::presets::UTF8_FULL_CONDENSED;
use comfy_table::{Attribute, Cell, Color, ContentArrangement, Table};
use serde::Serialize;
use what_llm_core::catalog::{CatalogSource, Modality};
use what_llm_core::commands::{generate_commands, GeneratedCommands, RuntimeFilter};
use what_llm_core::fit::{FitAssessment, FitTier, StackEvaluation, StackVerdict};
use what_llm_core::hardware::HardwareProfile;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Serialize)]
pub struct RecommendationWithCommands {
    pub fit: FitAssessment,
    pub commands: GeneratedCommands,
}

#[derive(Debug, Serialize)]
pub struct JsonReport {
    pub hardware: HardwareProfile,
    pub catalog_source: CatalogSource,
    pub catalog_generated_at: String,
    pub recommendations: Vec<RecommendationWithCommands>,
}

#[derive(Debug, Serialize)]
pub struct StackComponentWithCommands {
    pub role: String,
    pub fit: Option<FitAssessment>,
    pub commands: Option<GeneratedCommands>,
    pub note: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct JsonStackReport {
    pub hardware: HardwareProfile,
    pub catalog_source: CatalogSource,
    pub catalog_generated_at: String,
    pub verdict: StackVerdict,
    pub total_vram_used_bytes: u64,
    pub total_ram_used_bytes: u64,
    pub usable_vram_bytes: u64,
    pub usable_ram_bytes: u64,
    pub components: Vec<StackComponentWithCommands>,
    pub notes: Vec<String>,
}

pub fn format_gib(bytes: u64) -> String {
    let g = bytes as f64 / GIB;
    if g >= 10.0 {
        format!("{g:.1} GiB")
    } else if g >= 0.1 {
        format!("{g:.2} GiB")
    } else {
        format!("{:.0} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn print_hardware_summary(hw: &HardwareProfile) {
    println!("=== Hardware Profile ({}/{}) ===", hw.os, hw.arch);

    let mut simd = Vec::new();
    if hw.cpu.has_avx512 {
        simd.push("AVX-512");
    } else if hw.cpu.has_avx2 {
        simd.push("AVX2");
    }
    if hw.cpu.has_neon {
        simd.push("NEON");
    }
    let simd_str = if simd.is_empty() {
        String::new()
    } else {
        format!(" [{}]", simd.join(", "))
    };
    println!(
        "CPU: {} ({}P / {}L cores){}",
        hw.cpu.brand, hw.cpu.physical_cores, hw.cpu.logical_cores, simd_str
    );

    let bw_src = if hw.ram_bandwidth_measured {
        "measured"
    } else {
        "estimated"
    };
    println!(
        "RAM: {} total ({} usable) | Bandwidth: {:.1} GB/s ({})",
        format_gib(hw.ram_total_bytes),
        if hw.is_unified_memory {
            "unified".to_string()
        } else {
            format_gib(hw.usable_ram_bytes())
        },
        hw.ram_bandwidth_gb_s,
        bw_src
    );

    if hw.gpus.is_empty() {
        println!("GPU: None detected (CPU/RAM-only mode)");
    } else {
        for (i, gpu) in hw.gpus.iter().enumerate() {
            let free_str = gpu
                .vram_free_bytes
                .map(|f| format!(", {} free", format_gib(f)))
                .unwrap_or_default();
            println!(
                "GPU #{}: {} | {} ({}{}) | {:.0} GB/s",
                i,
                gpu.name,
                format_gib(gpu.vram_total_bytes),
                gpu.backend,
                free_str,
                gpu.bandwidth_gb_s
            );
        }
        println!(
            "VRAM Budget: {} usable{}",
            format_gib(hw.usable_vram_bytes()),
            if hw.gpu_count() > 1 {
                format!(
                    " across {} GPUs (layer-split ~{:.0} GB/s, tensor-parallel ~{:.0} GB/s)",
                    hw.gpu_count(),
                    hw.effective_gpu_bandwidth_gb_s(false),
                    hw.effective_gpu_bandwidth_gb_s(true)
                )
            } else {
                String::new()
            }
        );
    }

    for warn in &hw.warnings {
        println!("  [warn] {warn}");
    }
    println!();
}

fn configured_table() -> Table {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic);
    if let Some(cols) = std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|&c| c >= 60)
    {
        table.set_width(cols);
    }
    table
}

pub fn print_recommendations_table(
    recs: &[FitAssessment],
    hw: &HardwareProfile,
    runtime: RuntimeFilter,
    context_length: u32,
    source: CatalogSource,
    generated_at: &str,
) {
    println!(
        "=== Top Recommendations (context: {}, catalog: {:?} @ {}) ===",
        context_length,
        source,
        generated_at.get(0..10).unwrap_or(generated_at)
    );

    if recs.is_empty() {
        println!("No models fit the current hardware and filter constraints.");
        println!("Tip: try lowering --context, allowing slower models (--allow-slow), or checking --hardware-only.");
        return;
    }

    let mut table = configured_table();
    table.set_header(vec![
            "#",
            "Model",
            "Type",
            "Quant",
            "Fit",
            "VRAM / RAM",
            "KV",
            "Est. Speed",
            "Score",
        ]);

    for (idx, fit) in recs.iter().enumerate() {
        let tier_cell = match fit.tier {
            FitTier::FullGpu => Cell::new(fit.tier.to_string()).fg(Color::Green),
            FitTier::MoeOffload => Cell::new(fit.tier.to_string()).fg(Color::Cyan),
            FitTier::PartialOffload => Cell::new(format!(
                "Partial ({}/{})",
                fit.gpu_layers, fit.total_layers
            ))
            .fg(Color::Yellow),
            FitTier::CpuOnly => Cell::new("CPU Only").fg(Color::DarkYellow),
            FitTier::DoesNotFit => Cell::new("No Fit").fg(Color::Red),
        };

        let mem_str = if fit.ram_used_bytes == 0 {
            format_gib(fit.vram_used_bytes)
        } else if fit.vram_used_bytes == 0 {
            format!("0 / {}", format_gib(fit.ram_used_bytes))
        } else {
            format!(
                "{} / {}",
                format_gib(fit.vram_used_bytes),
                format_gib(fit.ram_used_bytes)
            )
        };

        let kv_str = if matches!(fit.modality, Modality::Text | Modality::Vision) {
            format!("{} ({})", fit.kv_cache_type, format_gib(fit.kv_cache_bytes))
        } else {
            "-".to_string()
        };

        table.add_row(vec![
            Cell::new(idx + 1),
            Cell::new(&fit.model_name).add_attribute(Attribute::Bold),
            Cell::new(fit.modality.to_string()),
            Cell::new(&fit.quant_name),
            tier_cell,
            Cell::new(mem_str),
            Cell::new(kv_str),
            Cell::new(&fit.performance_label),
            Cell::new(format!("{:.1}", fit.score)),
        ]);
    }

    println!("{table}");
    println!();
    println!("=== Ready-to-Run Commands (Top {}) ===", recs.len().min(3));

    for (idx, fit) in recs.iter().take(3).enumerate() {
        println!(
            "\n{}. {} [{}] — {} ({}, total {})",
            idx + 1,
            fit.model_name,
            fit.quant_name,
            fit.tier,
            fit.performance_label,
            format_gib(fit.total_bytes)
        );
        if let Some(note) = &fit.optimization_note {
            println!("   [auto-tuned] {note}");
        }
        for w in &fit.warnings {
            println!("   [warn] {w}");
        }

        let cmds = generate_commands(fit, hw, runtime);
        if let Some(c) = cmds.llama_server {
            println!("   llama.cpp : {c}");
        }
        if let Some(c) = cmds.ollama {
            println!("   ollama    : {c}");
        }
        if let Some(c) = cmds.vllm {
            println!("   vllm      : {c}");
        }
        if let Some(c) = cmds.specialized {
            println!("   runtime   : {c}");
        }
    }
}

pub fn print_stack_evaluation(
    eval: &StackEvaluation,
    hw: &HardwareProfile,
    runtime: RuntimeFilter,
) {
    println!("=== Multi-Model Stack Evaluation ===");
    println!("Verdict     : {}", eval.verdict);
    println!(
        "VRAM Usage  : {} / {} usable ({} remaining)",
        format_gib(eval.total_vram_used_bytes),
        format_gib(eval.usable_vram_bytes),
        format_gib(
            eval.usable_vram_bytes
                .saturating_sub(eval.total_vram_used_bytes)
        )
    );
    if !hw.is_unified_memory {
        println!(
            "RAM Usage   : {} / {} usable",
            format_gib(eval.total_ram_used_bytes),
            format_gib(eval.usable_ram_bytes)
        );
    }

    let mut table = configured_table();
    table.set_header(vec![
            "Role",
            "Selected Model",
            "Quant",
            "Fit",
            "VRAM",
            "RAM",
            "Est. Perf",
            "Notes",
        ]);

    for comp in &eval.components {
        if let Some(fit) = &comp.assessment {
            let note = comp
                .note
                .clone()
                .or_else(|| fit.optimization_note.clone())
                .unwrap_or_default();
            table.add_row(vec![
                Cell::new(comp.role.to_string()).add_attribute(Attribute::Bold),
                Cell::new(&fit.model_name),
                Cell::new(&fit.quant_name),
                Cell::new(fit.tier.to_string()),
                Cell::new(format_gib(fit.vram_used_bytes)),
                Cell::new(format_gib(fit.ram_used_bytes)),
                Cell::new(&fit.performance_label),
                Cell::new(note),
            ]);
        } else {
            table.add_row(vec![
                Cell::new(comp.role.to_string()).add_attribute(Attribute::Bold),
                Cell::new("—"),
                Cell::new("—"),
                Cell::new("Does Not Fit").fg(Color::Red),
                Cell::new("-"),
                Cell::new("-"),
                Cell::new("-"),
                Cell::new(comp.note.as_deref().unwrap_or("")),
            ]);
        }
    }

    println!("{table}");
    for note in &eval.notes {
        println!("  [note] {note}");
    }

    println!("\n=== Stack Launch Commands ===");
    for comp in &eval.components {
        if let Some(fit) = &comp.assessment {
            println!("\n[{}] {} ({})", comp.role, fit.model_name, fit.quant_name);
            let cmds = generate_commands(fit, hw, runtime);
            if let Some(c) = cmds.llama_server {
                println!("  llama.cpp : {c}");
            }
            if let Some(c) = cmds.ollama {
                println!("  ollama    : {c}");
            }
            if let Some(c) = cmds.vllm {
                println!("  vllm      : {c}");
            }
            if let Some(c) = cmds.specialized {
                println!("  runtime   : {c}");
            }
        }
    }
}
