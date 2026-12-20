use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::catalog::{ArchitectureSpec, Catalog, Modality, ModelEntry, QuantVariant, UseCase};
use crate::hardware::HardwareProfile;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    Fp16,
    Q8_0,
    Q4_0,
}

impl KvCacheType {
    pub fn bytes_per_elem(self) -> f64 {
        match self {
            KvCacheType::Fp16 => 2.0,
            KvCacheType::Q8_0 => 1.0,
            KvCacheType::Q4_0 => 0.5,
        }
    }

    pub fn llama_arg(self) -> &'static str {
        match self {
            KvCacheType::Fp16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        }
    }

    pub fn ollama_arg(self) -> &'static str {
        match self {
            KvCacheType::Fp16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        }
    }
}

impl fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.llama_arg())
    }
}

impl FromStr for KvCacheType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(KvCacheType::Fp16),
            "q8_0" | "q8" => Ok(KvCacheType::Q8_0),
            "q4_0" | "q4" => Ok(KvCacheType::Q4_0),
            other => Err(format!(
                "invalid kv cache type '{other}' (expected fp16, q8_0, or q4_0)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitTier {
    DoesNotFit = 0,
    CpuOnly = 1,
    PartialOffload = 2,
    MoeOffload = 3,
    FullGpu = 4,
}

impl fmt::Display for FitTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitTier::FullGpu => write!(f, "Full GPU"),
            FitTier::MoeOffload => write!(f, "MoE Offload"),
            FitTier::PartialOffload => write!(f, "Partial Offload"),
            FitTier::CpuOnly => write!(f, "CPU Only"),
            FitTier::DoesNotFit => write!(f, "Does Not Fit"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FitOptions {
    pub context_length: u32,
    pub task: Option<UseCase>,
    pub modality: Option<Modality>,
    pub kv_cache: Option<KvCacheType>,
    pub allow_slow: bool,
    pub tensor_parallel: bool,
    pub all_quants: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            context_length: 8192,
            task: None,
            modality: None,
            kv_cache: None,
            allow_slow: false,
            tensor_parallel: false,
            all_quants: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitAssessment {
    pub model_id: String,
    pub model_name: String,
    pub family: String,
    pub modality: Modality,
    pub quant_name: String,
    pub hf_repo: String,
    pub filename: String,
    pub ollama_tag: Option<String>,
    pub vllm_repo: Option<String>,
    pub effective_context: u32,
    pub kv_cache_type: KvCacheType,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub overhead_bytes: u64,
    pub total_bytes: u64,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    pub tier: FitTier,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub estimated_tok_s: f64,
    pub performance_label: String,
    pub score: f64,
    pub is_moe: bool,
    pub optimization_note: Option<String>,
    pub warnings: Vec<String>,
}

/// Exact KV-cache size in bytes:
/// `2 * num_layers * num_kv_heads * head_dim * bytes_per_kv_elem * context_length`
pub fn kv_cache_bytes(
    arch: &ArchitectureSpec,
    context_length: u32,
    kv_type: KvCacheType,
    modality: Modality,
) -> u64 {
    match modality {
        Modality::Embedding | Modality::AudioStt | Modality::ImageGen => 0,
        Modality::Text | Modality::Vision => {
            let elements = 2u128
                * arch.num_layers as u128
                * arch.num_kv_heads as u128
                * arch.head_dim as u128
                * context_length as u128;
            let bytes = (elements as f64) * kv_type.bytes_per_elem();
            bytes.round() as u64
        }
    }
}

/// Conservative runtime / compute activation overhead in bytes.
pub fn runtime_overhead_bytes(arch: &ArchitectureSpec, modality: Modality) -> u64 {
    match modality {
        Modality::Embedding => 256 * MIB,
        Modality::AudioStt => 384 * MIB,
        Modality::ImageGen => 1536 * MIB,
        Modality::Text => {
            let base = 512 * MIB;
            let compute = (arch.hidden_size as u64 * 128 * 1024).clamp(256 * MIB, 1024 * MIB);
            base + compute
        }
        Modality::Vision => {
            let base = 512 * MIB;
            let compute = (arch.hidden_size as u64 * 128 * 1024).clamp(256 * MIB, 1024 * MIB);
            // Vision projector (mmproj) + image patch buffers
            let vision_extra = 512 * MIB;
            base + compute + vision_extra
        }
    }
}

/// Evaluates a single `(ModelEntry, QuantVariant)` against explicit VRAM/RAM budgets.
pub fn evaluate_variant_with_budget(
    model: &ModelEntry,
    quant: &QuantVariant,
    hw: &HardwareProfile,
    usable_vram: u64,
    usable_ram: u64,
    opts: &FitOptions,
) -> FitAssessment {
    let effective_context = match model.modality {
        Modality::Text | Modality::Vision => opts.context_length.min(model.arch.max_context_length.max(512)),
        Modality::Embedding => opts.context_length.min(model.arch.max_context_length.max(512)),
        Modality::AudioStt | Modality::ImageGen => 0,
    };

    if let Some(forced_kv) = opts.kv_cache {
        return evaluate_single_kv(
            model,
            quant,
            hw,
            usable_vram,
            usable_ram,
            effective_context,
            forced_kv,
            opts,
            None,
        );
    }

    // Auto KV-cache selection: prefer fp16, downgrade to q8_0 -> q4_0 if doing so improves FitTier.
    let fp16 = evaluate_single_kv(
        model,
        quant,
        hw,
        usable_vram,
        usable_ram,
        effective_context,
        KvCacheType::Fp16,
        opts,
        None,
    );

    if !matches!(model.modality, Modality::Text | Modality::Vision) || fp16.tier == FitTier::FullGpu
    {
        return fp16;
    }

    let q8 = evaluate_single_kv(
        model,
        quant,
        hw,
        usable_vram,
        usable_ram,
        effective_context,
        KvCacheType::Q8_0,
        opts,
        None,
    );
    if q8.tier > fp16.tier {
        let saved_gib = fp16.kv_cache_bytes.saturating_sub(q8.kv_cache_bytes) as f64 / GIB as f64;
        let note = format!(
            "Auto-selected q8_0 KV cache (saves {:.2} GiB) to upgrade fit from {} to {}",
            saved_gib, fp16.tier, q8.tier
        );
        return evaluate_single_kv(
            model,
            quant,
            hw,
            usable_vram,
            usable_ram,
            effective_context,
            KvCacheType::Q8_0,
            opts,
            Some(note),
        );
    }

    let q4 = evaluate_single_kv(
        model,
        quant,
        hw,
        usable_vram,
        usable_ram,
        effective_context,
        KvCacheType::Q4_0,
        opts,
        None,
    );
    if q4.tier > q8.tier && q4.tier > fp16.tier {
        let saved_gib = fp16.kv_cache_bytes.saturating_sub(q4.kv_cache_bytes) as f64 / GIB as f64;
        let note = format!(
            "Auto-selected q4_0 KV cache (saves {:.2} GiB) to upgrade fit from {} to {}",
            saved_gib, fp16.tier, q4.tier
        );
        return evaluate_single_kv(
            model,
            quant,
            hw,
            usable_vram,
            usable_ram,
            effective_context,
            KvCacheType::Q4_0,
            opts,
            Some(note),
        );
    }

    fp16
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_kv(
    model: &ModelEntry,
    quant: &QuantVariant,
    hw: &HardwareProfile,
    usable_vram: u64,
    usable_ram: u64,
    effective_context: u32,
    kv_type: KvCacheType,
    opts: &FitOptions,
    optimization_note: Option<String>,
) -> FitAssessment {
    let weights_bytes = quant.file_size_bytes;
    let kv_bytes = kv_cache_bytes(&model.arch, effective_context, kv_type, model.modality);
    let overhead_bytes = runtime_overhead_bytes(&model.arch, model.modality);
    let total_bytes = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(overhead_bytes);

    let total_layers = model.arch.num_layers.max(1);
    let mut warnings = Vec::new();

    if matches!(model.modality, Modality::Text | Modality::Vision)
        && opts.context_length > model.arch.max_context_length
    {
        warnings.push(format!(
            "Requested context {} clamped to model max {}",
            opts.context_length, model.arch.max_context_length
        ));
    }

    let total_available = usable_vram.saturating_add(usable_ram);

    let (tier, gpu_layers, vram_used_bytes, ram_used_bytes) = if usable_vram > 0
        && total_bytes <= usable_vram
    {
        (FitTier::FullGpu, 999, total_bytes, 0)
    } else if total_bytes > total_available {
        (FitTier::DoesNotFit, 0, 0, 0)
    } else if usable_vram > kv_bytes.saturating_add(overhead_bytes) && !hw.is_unified_memory {
        if model.arch.is_moe && matches!(model.modality, Modality::Text | Modality::Vision) {
            // MoE offload: attention + KV + shared experts stay in VRAM, routed experts spill to RAM.
            let vram_for_weights = usable_vram.saturating_sub(kv_bytes + overhead_bytes);
            let bytes_per_layer = (weights_bytes as f64 / total_layers as f64).max(1.0);
            let ngl = ((vram_for_weights as f64) / bytes_per_layer).floor() as u32;
            let ngl = ngl.min(total_layers);
            let vram_used = usable_vram.min(total_bytes);
            let ram_used = total_bytes.saturating_sub(vram_used);
            (FitTier::MoeOffload, ngl, vram_used, ram_used)
        } else if matches!(model.modality, Modality::Text | Modality::Vision) {
            let vram_for_weights = usable_vram.saturating_sub(kv_bytes + overhead_bytes);
            let bytes_per_layer = (weights_bytes as f64 / total_layers as f64).max(1.0);
            let ngl = ((vram_for_weights as f64) / bytes_per_layer).floor() as u32;
            let ngl = ngl.min(total_layers);
            if ngl == 0 {
                (FitTier::CpuOnly, 0, 0, total_bytes)
            } else {
                let offloaded_weight_bytes =
                    ((ngl as f64 / total_layers as f64) * weights_bytes as f64) as u64;
                let vram_used = offloaded_weight_bytes
                    .saturating_add(kv_bytes)
                    .saturating_add(overhead_bytes)
                    .min(usable_vram);
                let ram_used = total_bytes.saturating_sub(vram_used);
                let offload_ratio = ngl as f64 / total_layers as f64;
                if offload_ratio < 0.80 {
                    warnings.push(format!(
                        "Bandwidth cliff: only {ngl}/{total_layers} layers ({:.0}%) fit in VRAM; remaining layers run over system RAM.",
                        offload_ratio * 100.0
                    ));
                }
                (FitTier::PartialOffload, ngl, vram_used, ram_used)
            }
        } else {
            // Non-LLM modality spilling over VRAM -> CPU/RAM offload
            let vram_used = usable_vram.min(total_bytes);
            let ram_used = total_bytes.saturating_sub(vram_used);
            warnings.push(
                "Model exceeds VRAM; running with system RAM offload will be significantly slower."
                    .to_string(),
            );
            (FitTier::PartialOffload, 0, vram_used, ram_used)
        }
    } else if !hw.is_unified_memory && total_bytes <= usable_ram {
        (FitTier::CpuOnly, 0, 0, total_bytes)
    } else {
        (FitTier::DoesNotFit, 0, 0, 0)
    };

    let (estimated_tok_s, performance_label) = estimate_performance(
        model,
        quant,
        hw,
        tier,
        gpu_layers,
        total_layers,
        vram_used_bytes,
        ram_used_bytes,
        kv_bytes,
        opts.tensor_parallel,
    );

    if matches!(model.modality, Modality::Text | Modality::Vision)
        && tier != FitTier::DoesNotFit
        && estimated_tok_s < 10.0
    {
        warnings.push(format!(
            "Slow generation speed (~{estimated_tok_s:.1} tok/s)."
        ));
    }

    let score = compute_rank_score(model, quant, tier, estimated_tok_s, opts);

    FitAssessment {
        model_id: model.id.clone(),
        model_name: model.name.clone(),
        family: model.family.clone(),
        modality: model.modality,
        quant_name: quant.quant_name.clone(),
        hf_repo: quant.hf_repo.clone(),
        filename: quant.filename.clone(),
        ollama_tag: model.ollama_tag.clone(),
        vllm_repo: model.vllm_repo.clone(),
        effective_context,
        kv_cache_type: kv_type,
        weights_bytes,
        kv_cache_bytes: kv_bytes,
        overhead_bytes,
        total_bytes,
        vram_used_bytes,
        ram_used_bytes,
        tier,
        gpu_layers,
        total_layers,
        estimated_tok_s,
        performance_label,
        score,
        is_moe: model.arch.is_moe,
        optimization_note,
        warnings,
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_performance(
    model: &ModelEntry,
    quant: &QuantVariant,
    hw: &HardwareProfile,
    tier: FitTier,
    gpu_layers: u32,
    total_layers: u32,
    vram_used_bytes: u64,
    ram_used_bytes: u64,
    kv_bytes: u64,
    tensor_parallel: bool,
) -> (f64, String) {
    if tier == FitTier::DoesNotFit {
        return (0.0, "N/A".to_string());
    }

    let gpu_bw = hw.effective_gpu_bandwidth_gb_s(tensor_parallel);
    let ram_bw = hw.ram_bandwidth_gb_s.max(5.0);

    let active_ratio = if model.arch.is_moe && model.arch.total_params_b > 0.0 {
        (model.arch.active_params_b / model.arch.total_params_b).clamp(0.05, 1.0) as f64
    } else {
        1.0
    };
    let active_weight_gb = (quant.file_size_bytes as f64 / 1e9) * active_ratio;
    // Mid-context KV read traffic per generated token (~50% of allocated KV cache).
    let kv_read_gb = (kv_bytes as f64 / 1e9) * 0.5;
    let total_read_gb = (active_weight_gb + kv_read_gb).max(0.05);

    match model.modality {
        Modality::Text | Modality::Vision => {
            let gpu_eff = if hw.is_unified_memory { 0.62 } else { 0.72 };
            let cpu_eff = if hw.cpu.has_avx512 {
                0.68
            } else if hw.cpu.has_avx2 || hw.cpu.has_neon {
                0.65
            } else {
                0.48
            };

            let tok_s = match tier {
                FitTier::FullGpu => (gpu_bw / total_read_gb) * gpu_eff,
                FitTier::CpuOnly => (ram_bw / total_read_gb) * cpu_eff,
                FitTier::MoeOffload => {
                    // Shared attention + KV live in VRAM; routed experts split across VRAM and RAM.
                    let total_mem = (vram_used_bytes + ram_used_bytes).max(1) as f64;
                    // Attention + shared weights (~25% of active compute) stay in VRAM when kv + overhead fit.
                    let raw_vram_frac = (vram_used_bytes as f64 / total_mem).clamp(0.0, 1.0);
                    let active_vram_frac = (0.25 + 0.75 * raw_vram_frac).clamp(0.25, 0.98);
                    let active_ram_frac = 1.0 - active_vram_frac;
                    let eff_bw = 1.0
                        / (active_vram_frac / (gpu_bw.max(1.0) * gpu_eff)
                            + active_ram_frac / (ram_bw * cpu_eff));
                    eff_bw / total_read_gb
                }
                FitTier::PartialOffload => {
                    let gpu_frac = (gpu_layers as f64 / total_layers.max(1) as f64).clamp(0.0, 1.0);
                    let ram_frac = 1.0 - gpu_frac;
                    let eff_bw = 1.0
                        / (gpu_frac / (gpu_bw.max(1.0) * gpu_eff) + ram_frac / (ram_bw * cpu_eff));
                    eff_bw / total_read_gb
                }
                FitTier::DoesNotFit => 0.0,
            };
            (tok_s, format!("{tok_s:.1} tok/s"))
        }
        Modality::Embedding => {
            let bw = if tier == FitTier::FullGpu {
                gpu_bw * 0.75
            } else {
                ram_bw * 0.60
            };
            let chunks_per_sec = (bw / active_weight_gb.max(0.05) * 4.0).clamp(5.0, 2500.0);
            (chunks_per_sec, format!("~{chunks_per_sec:.0} chunks/s"))
        }
        Modality::AudioStt => {
            // Whisper realtime factor (RTF > 1x means faster than realtime audio).
            let bw = if tier == FitTier::FullGpu {
                gpu_bw * 0.65
            } else {
                ram_bw * 0.50
            };
            let rtf = (bw / (active_weight_gb.max(0.2) * 18.0)).clamp(0.5, 80.0);
            (rtf * 10.0, format!("~{rtf:.1}x realtime"))
        }
        Modality::ImageGen => {
            // Approximate seconds per 1024x1024 image (4-step distilled / 20-step dev blended estimate).
            let bw = if tier == FitTier::FullGpu {
                gpu_bw * 0.65
            } else {
                ram_bw * 0.35
            };
            let steps = if model.id.contains("schnell") { 4.0 } else { 20.0 };
            let secs = ((active_weight_gb * steps * 22.0) / bw.max(10.0)).clamp(1.0, 600.0);
            let pseudo_speed = (100.0 / secs).max(1.0);
            (pseudo_speed, format!("~{secs:.1} s/img"))
        }
    }
}

fn compute_rank_score(
    model: &ModelEntry,
    quant: &QuantVariant,
    tier: FitTier,
    estimated_tok_s: f64,
    opts: &FitOptions,
) -> f64 {
    if tier == FitTier::DoesNotFit {
        return 0.0;
    }

    let base_quality = match opts.task {
        Some(UseCase::Coding) | Some(UseCase::Agentic) => model
            .benchmarks
            .coding
            .or(model.benchmarks.general)
            .or(model.benchmarks.reasoning)
            .unwrap_or(55.0) as f64,
        Some(UseCase::Reasoning) => model
            .benchmarks
            .reasoning
            .or(model.benchmarks.general)
            .or(model.benchmarks.coding)
            .unwrap_or(55.0) as f64,
        _ => {
            let mut sum = 0.0f64;
            let mut count = 0.0f64;
            if let Some(g) = model.benchmarks.general {
                sum += g as f64 * 1.2;
                count += 1.2;
            }
            if let Some(c) = model.benchmarks.coding {
                sum += c as f64;
                count += 1.0;
            }
            if let Some(r) = model.benchmarks.reasoning {
                sum += r as f64;
                count += 1.0;
            }
            if count > 0.0 {
                sum / count
            } else {
                55.0
            }
        }
    };

    let quality = base_quality * quant.quality_retention as f64;

    let tier_bonus = match tier {
        FitTier::FullGpu => 18.0,
        FitTier::MoeOffload => 10.0,
        FitTier::PartialOffload => 2.0,
        FitTier::CpuOnly => -4.0,
        FitTier::DoesNotFit => -100.0,
    };

    let speed_adjustment = if matches!(model.modality, Modality::Text | Modality::Vision) {
        if estimated_tok_s < 10.0 {
            if opts.allow_slow {
                -5.0
            } else {
                // Heavily penalize sub-10 tok/s unless `--allow-slow`
                -30.0 - (10.0 - estimated_tok_s) * 2.0
            }
        } else {
            // Smooth log bonus for interactive responsiveness (10 -> 0, 30 -> +6.6, 80 -> +12.5)
            ((estimated_tok_s / 10.0).ln() * 6.0).min(15.0)
        }
    } else {
        5.0
    };

    let recency_boost = model
        .release_date
        .as_deref()
        .and_then(|d| d.get(0..4))
        .and_then(|y| y.parse::<i32>().ok())
        .map(|year| ((year - 2023).clamp(0, 4) as f64) * 1.2)
        .unwrap_or(0.0);

    (quality + tier_bonus + speed_adjustment + recency_boost).max(0.0)
}

/// Evaluates all matching models in the catalog and returns them sorted best-first.
pub fn recommend_models(
    catalog: &Catalog,
    hw: &HardwareProfile,
    opts: &FitOptions,
) -> Vec<FitAssessment> {
    let usable_vram = hw.usable_vram_bytes();
    let usable_ram = hw.usable_ram_bytes();

    let mut results = Vec::new();

    for model in &catalog.models {
        if let Some(mod_filter) = opts.modality {
            if model.modality != mod_filter {
                continue;
            }
        } else if opts.task.is_none() {
            // Default view focuses on Text & Vision LLMs unless a non-LLM task/modality is requested.
            if !matches!(model.modality, Modality::Text | Modality::Vision) {
                continue;
            }
        }

        if let Some(task) = opts.task {
            let matches_task = model.use_cases.contains(&task)
                || (task == UseCase::General
                    && matches!(model.modality, Modality::Text | Modality::Vision))
                || (task == UseCase::Embedding && model.modality == Modality::Embedding)
                || (task == UseCase::Stt && model.modality == Modality::AudioStt)
                || (task == UseCase::ImageGen && model.modality == Modality::ImageGen)
                || (task == UseCase::Vision && model.modality == Modality::Vision);
            if !matches_task {
                continue;
            }
        }

        let mut variant_assessments: Vec<FitAssessment> = model
            .quants
            .iter()
            .map(|q| evaluate_variant_with_budget(model, q, hw, usable_vram, usable_ram, opts))
            .filter(|a| a.tier != FitTier::DoesNotFit)
            .collect();

        if variant_assessments.is_empty() {
            continue;
        }

        variant_assessments.sort_by(|a, b| b.score.total_cmp(&a.score));

        if opts.all_quants {
            results.extend(variant_assessments);
        } else if let Some(best) = variant_assessments.into_iter().next() {
            results.push(best);
        }
    }

    results.sort_by(|a, b| b.score.total_cmp(&a.score));
    results
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackVerdict {
    FitsAllInVram,
    FitsWithOffload,
    FitsWithSwapping,
    DoesNotFit,
}

impl fmt::Display for StackVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StackVerdict::FitsAllInVram => write!(f, "Fits Simultaneously in VRAM"),
            StackVerdict::FitsWithOffload => write!(f, "Fits Simultaneously (VRAM + RAM Offload)"),
            StackVerdict::FitsWithSwapping => write!(f, "Fits With On-Demand Swapping"),
            StackVerdict::DoesNotFit => write!(f, "Does Not Fit"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackComponentResult {
    pub role: UseCase,
    pub assessment: Option<FitAssessment>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackEvaluation {
    pub verdict: StackVerdict,
    pub total_vram_used_bytes: u64,
    pub total_ram_used_bytes: u64,
    pub usable_vram_bytes: u64,
    pub usable_ram_bytes: u64,
    pub components: Vec<StackComponentResult>,
    pub notes: Vec<String>,
}

/// Evaluates whether a multi-model stack (e.g. `coding+embedding+stt+image`) can run simultaneously.
pub fn evaluate_stack(
    catalog: &Catalog,
    hw: &HardwareProfile,
    slots: &[UseCase],
    base_opts: &FitOptions,
) -> StackEvaluation {
    let usable_vram = hw.usable_vram_bytes();
    let usable_ram = hw.usable_ram_bytes();

    // Order allocation: lightweight always-on models (Embedding, STT) first, then primary LLMs, then ImageGen.
    let mut indexed_slots: Vec<(usize, UseCase)> = slots.iter().copied().enumerate().collect();
    indexed_slots.sort_by_key(|(_, role)| match role {
        UseCase::Embedding => 0,
        UseCase::Stt => 1,
        UseCase::FastChat => 2,
        UseCase::Coding | UseCase::General | UseCase::Reasoning | UseCase::Agentic | UseCase::Vision => 3,
        UseCase::ImageGen => 4,
    });

    let mut rem_vram = usable_vram;
    let mut rem_ram = usable_ram;
    let mut placed: Vec<(usize, StackComponentResult)> = Vec::with_capacity(slots.len());
    let mut notes = Vec::new();
    let mut any_missing = false;
    let mut any_swapped = false;
    let mut any_offload = false;

    for (orig_idx, role) in indexed_slots {
        let mut slot_opts = base_opts.clone();
        slot_opts.task = Some(role);
        slot_opts.modality = match role {
            UseCase::Embedding => Some(Modality::Embedding),
            UseCase::Stt => Some(Modality::AudioStt),
            UseCase::ImageGen => Some(Modality::ImageGen),
            UseCase::Vision => Some(Modality::Vision),
            _ => None,
        };

        let best = pick_best_for_budget(catalog, hw, rem_vram, rem_ram, &slot_opts);
        if let Some(fit) = best {
            rem_vram = rem_vram.saturating_sub(fit.vram_used_bytes);
            rem_ram = rem_ram.saturating_sub(fit.ram_used_bytes);
            if fit.tier != FitTier::FullGpu {
                any_offload = true;
            }
            placed.push((
                orig_idx,
                StackComponentResult {
                    role,
                    assessment: Some(fit),
                    note: None,
                },
            ));
        } else {
            // Check if it fits individually (on-demand swapping, common for Flux alongside a coding LLM).
            let solo = pick_best_for_budget(catalog, hw, usable_vram, usable_ram, &slot_opts);
            if let Some(solo_fit) = solo {
                any_swapped = true;
                let msg = format!(
                    "{} ({}) fits standalone ({:.1} GiB) but requires swapping/unloading other models first.",
                    solo_fit.model_name,
                    solo_fit.quant_name,
                    solo_fit.total_bytes as f64 / GIB as f64
                );
                notes.push(msg.clone());
                placed.push((
                    orig_idx,
                    StackComponentResult {
                        role,
                        assessment: Some(solo_fit),
                        note: Some("Requires on-demand VRAM swap".to_string()),
                    },
                ));
            } else {
                any_missing = true;
                notes.push(format!(
                    "No catalog model for role '{role}' fits within total machine memory."
                ));
                placed.push((
                    orig_idx,
                    StackComponentResult {
                        role,
                        assessment: None,
                        note: Some("Does not fit on this machine".to_string()),
                    },
                ));
            }
        }
    }

    placed.sort_by_key(|(idx, _)| *idx);
    let components: Vec<StackComponentResult> = placed.into_iter().map(|(_, c)| c).collect();

    let total_vram_used_bytes = usable_vram.saturating_sub(rem_vram);
    let total_ram_used_bytes = usable_ram.saturating_sub(rem_ram);

    let verdict = if any_missing {
        StackVerdict::DoesNotFit
    } else if any_swapped {
        StackVerdict::FitsWithSwapping
    } else if any_offload {
        StackVerdict::FitsWithOffload
    } else {
        StackVerdict::FitsAllInVram
    };

    StackEvaluation {
        verdict,
        total_vram_used_bytes,
        total_ram_used_bytes,
        usable_vram_bytes: usable_vram,
        usable_ram_bytes: usable_ram,
        components,
        notes,
    }
}

fn pick_best_for_budget(
    catalog: &Catalog,
    hw: &HardwareProfile,
    rem_vram: u64,
    rem_ram: u64,
    opts: &FitOptions,
) -> Option<FitAssessment> {
    let mut candidates = Vec::new();
    for model in &catalog.models {
        if let Some(m) = opts.modality {
            if model.modality != m {
                continue;
            }
        } else if !matches!(model.modality, Modality::Text | Modality::Vision) {
            continue;
        }
        if let Some(task) = opts.task {
            let ok = model.use_cases.contains(&task)
                || (task == UseCase::General
                    && matches!(model.modality, Modality::Text | Modality::Vision))
                || (task == UseCase::Embedding && model.modality == Modality::Embedding)
                || (task == UseCase::Stt && model.modality == Modality::AudioStt)
                || (task == UseCase::ImageGen && model.modality == Modality::ImageGen)
                || (task == UseCase::Vision && model.modality == Modality::Vision);
            if !ok {
                continue;
            }
        }

        for q in &model.quants {
            let fit = evaluate_variant_with_budget(model, q, hw, rem_vram, rem_ram, opts);
            if fit.tier != FitTier::DoesNotFit {
                candidates.push(fit);
            }
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::BenchmarkScores;
    use crate::hardware::{detect_hardware, HardwareOverrides};

    fn sample_dense_8b() -> (ModelEntry, QuantVariant) {
        // Llama-3 8B style GQA: 32 layers, 8 KV heads, 128 head_dim
        let model = ModelEntry {
            id: "llama3-8b".to_string(),
            name: "Llama 3.1 8B".to_string(),
            family: "llama".to_string(),
            modality: Modality::Text,
            use_cases: vec![UseCase::General, UseCase::FastChat],
            license: Some("llama3.1".to_string()),
            release_date: Some("2024-07-23".to_string()),
            arch: ArchitectureSpec {
                architecture_name: "llama".to_string(),
                total_params_b: 8.0,
                active_params_b: 8.0,
                num_layers: 32,
                hidden_size: 4096,
                num_attention_heads: 32,
                num_kv_heads: 8,
                head_dim: 128,
                max_context_length: 131072,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
            },
            benchmarks: BenchmarkScores {
                coding: Some(55.0),
                reasoning: Some(58.0),
                general: Some(68.0),
            },
            quants: vec![],
            ollama_tag: Some("llama3.1:8b".to_string()),
            vllm_repo: Some("meta-llama/Llama-3.1-8B-Instruct".to_string()),
        };
        let quant = QuantVariant {
            quant_name: "Q4_K_M".to_string(),
            hf_repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF".to_string(),
            filename: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".to_string(),
            file_size_bytes: 4_920_000_000,
            quality_retention: 0.955,
        };
        (model, quant)
    }

    fn sample_dense_32b() -> (ModelEntry, QuantVariant) {
        // Qwen3 32B style GQA: 64 layers, 8 KV heads, 128 head_dim
        let model = ModelEntry {
            id: "qwen3-32b".to_string(),
            name: "Qwen3 32B".to_string(),
            family: "qwen3".to_string(),
            modality: Modality::Text,
            use_cases: vec![UseCase::Coding, UseCase::Reasoning, UseCase::General],
            license: Some("apache-2.0".to_string()),
            release_date: Some("2025-04-29".to_string()),
            arch: ArchitectureSpec {
                architecture_name: "qwen3".to_string(),
                total_params_b: 32.8,
                active_params_b: 32.8,
                num_layers: 64,
                hidden_size: 5120,
                num_attention_heads: 64,
                num_kv_heads: 8,
                head_dim: 128,
                max_context_length: 40960,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
            },
            benchmarks: BenchmarkScores {
                coding: Some(78.0),
                reasoning: Some(80.0),
                general: Some(82.0),
            },
            quants: vec![],
            ollama_tag: Some("qwen3:32b".to_string()),
            vllm_repo: Some("Qwen/Qwen3-32B".to_string()),
        };
        let quant = QuantVariant {
            quant_name: "Q4_K_M".to_string(),
            hf_repo: "unsloth/Qwen3-32B-GGUF".to_string(),
            filename: "Qwen3-32B-Q4_K_M.gguf".to_string(),
            file_size_bytes: 19_800_000_000,
            quality_retention: 0.955,
        };
        (model, quant)
    }

    fn sample_moe_30b_a3b() -> (ModelEntry, QuantVariant) {
        let model = ModelEntry {
            id: "qwen3-30b-a3b".to_string(),
            name: "Qwen3 30B-A3B".to_string(),
            family: "qwen3".to_string(),
            modality: Modality::Text,
            use_cases: vec![UseCase::Coding, UseCase::FastChat, UseCase::General],
            license: Some("apache-2.0".to_string()),
            release_date: Some("2025-04-29".to_string()),
            arch: ArchitectureSpec {
                architecture_name: "qwen3moe".to_string(),
                total_params_b: 30.5,
                active_params_b: 3.3,
                num_layers: 48,
                hidden_size: 2048,
                num_attention_heads: 32,
                num_kv_heads: 4,
                head_dim: 128,
                max_context_length: 40960,
                is_moe: true,
                expert_count: Some(128),
                expert_used_count: Some(8),
            },
            benchmarks: BenchmarkScores {
                coding: Some(72.0),
                reasoning: Some(74.0),
                general: Some(76.0),
            },
            quants: vec![],
            ollama_tag: Some("qwen3:30b".to_string()),
            vllm_repo: Some("Qwen/Qwen3-30B-A3B".to_string()),
        };
        let quant = QuantVariant {
            quant_name: "Q4_K_M".to_string(),
            hf_repo: "unsloth/Qwen3-30B-A3B-GGUF".to_string(),
            filename: "Qwen3-30B-A3B-Q4_K_M.gguf".to_string(),
            file_size_bytes: 18_560_000_000,
            quality_retention: 0.955,
        };
        (model, quant)
    }

    #[test]
    fn exact_kv_cache_sizing_for_8b_and_32b_gqa() {
        let (m8, _) = sample_dense_8b();
        // 2 * 32 * 8 * 128 * 2 bytes * 8192 = 1,073,741,824 bytes = 1 GiB
        assert_eq!(
            kv_cache_bytes(&m8.arch, 8192, KvCacheType::Fp16, Modality::Text),
            GIB
        );
        assert_eq!(
            kv_cache_bytes(&m8.arch, 8192, KvCacheType::Q8_0, Modality::Text),
            GIB / 2
        );
        assert_eq!(
            kv_cache_bytes(&m8.arch, 8192, KvCacheType::Q4_0, Modality::Text),
            GIB / 4
        );
        // At 32K context: 4 GiB fp16
        assert_eq!(
            kv_cache_bytes(&m8.arch, 32768, KvCacheType::Fp16, Modality::Text),
            4 * GIB
        );

        let (m32, _) = sample_dense_32b();
        // 2 * 64 * 8 * 128 * 2 * 32768 = 8 GiB fp16, 4 GiB q8_0, 2 GiB q4_0
        assert_eq!(
            kv_cache_bytes(&m32.arch, 32768, KvCacheType::Fp16, Modality::Text),
            8 * GIB
        );
        assert_eq!(
            kv_cache_bytes(&m32.arch, 32768, KvCacheType::Q8_0, Modality::Text),
            4 * GIB
        );
        assert_eq!(
            kv_cache_bytes(&m32.arch, 32768, KvCacheType::Q4_0, Modality::Text),
            2 * GIB
        );
    }

    #[test]
    fn moe_active_params_yield_faster_speed_than_same_size_dense() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 3090".to_string()),
            vram_gb: Some(24.0),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        let (dense, dense_q) = sample_dense_32b();
        let (moe, moe_q) = sample_moe_30b_a3b();
        let opts = FitOptions {
            context_length: 8192,
            ..Default::default()
        };

        let dense_fit = evaluate_variant_with_budget(
            &dense,
            &dense_q,
            &hw,
            hw.usable_vram_bytes(),
            hw.usable_ram_bytes(),
            &opts,
        );
        let moe_fit = evaluate_variant_with_budget(
            &moe,
            &moe_q,
            &hw,
            hw.usable_vram_bytes(),
            hw.usable_ram_bytes(),
            &opts,
        );

        assert_eq!(dense_fit.tier, FitTier::FullGpu);
        assert_eq!(moe_fit.tier, FitTier::FullGpu);
        assert!(
            moe_fit.estimated_tok_s > dense_fit.estimated_tok_s * 3.0,
            "MoE ({:.1} tok/s) should be >3x faster than dense 32B ({:.1} tok/s)",
            moe_fit.estimated_tok_s,
            dense_fit.estimated_tok_s
        );
    }

    #[test]
    fn auto_kv_quantization_promotes_32b_to_full_gpu_on_24gb_vram() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 4090".to_string()),
            vram_gb: Some(24.0),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        let (m32, q32) = sample_dense_32b();
        // Usable VRAM = 24 * 0.90 = 21.6 GiB.
        // Weights ~18.44 GiB + overhead ~1.125 GiB = 19.56 GiB.
        // At 16K context: fp16 KV = 4 GiB (total 23.56 GiB -> PartialOffload),
        // q8_0 KV = 2 GiB (total 21.56 GiB -> FullGpu!).
        let opts = FitOptions {
            context_length: 16384,
            ..Default::default()
        };
        let fit = evaluate_variant_with_budget(
            &m32,
            &q32,
            &hw,
            hw.usable_vram_bytes(),
            hw.usable_ram_bytes(),
            &opts,
        );
        assert_eq!(fit.tier, FitTier::FullGpu);
        assert!(
            matches!(fit.kv_cache_type, KvCacheType::Q8_0 | KvCacheType::Q4_0),
            "expected quantized KV cache, got {:?}",
            fit.kv_cache_type
        );
        assert!(fit.optimization_note.is_some());
    }

    #[test]
    fn stack_evaluation_budgets_vram_across_coding_and_embedding() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 4090".to_string()),
            vram_gb: Some(24.0),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        let (mut m32, q32) = sample_dense_32b();
        m32.quants = vec![q32];
        let embed = ModelEntry {
            id: "nomic-embed".to_string(),
            name: "Nomic Embed".to_string(),
            family: "embedding".to_string(),
            modality: Modality::Embedding,
            use_cases: vec![UseCase::Embedding],
            license: Some("apache-2.0".to_string()),
            release_date: Some("2024-02-10".to_string()),
            arch: ArchitectureSpec {
                architecture_name: "nomic-bert".to_string(),
                total_params_b: 0.137,
                active_params_b: 0.137,
                num_layers: 12,
                hidden_size: 768,
                num_attention_heads: 12,
                num_kv_heads: 12,
                head_dim: 64,
                max_context_length: 8192,
                is_moe: false,
                expert_count: None,
                expert_used_count: None,
            },
            benchmarks: BenchmarkScores {
                coding: None,
                reasoning: None,
                general: Some(66.0),
            },
            quants: vec![QuantVariant {
                quant_name: "Q8_0".to_string(),
                hf_repo: "nomic-ai/nomic-embed-text-v1.5-GGUF".to_string(),
                filename: "nomic-embed-text-v1.5.Q8_0.gguf".to_string(),
                file_size_bytes: 146 * MIB,
                quality_retention: 0.995,
            }],
            ollama_tag: Some("nomic-embed-text".to_string()),
            vllm_repo: None,
        };
        let catalog = Catalog {
            schema_version: 1,
            generated_at: "2026-12-20T00:00:00Z".to_string(),
            models: vec![m32, embed],
        };
        let opts = FitOptions {
            context_length: 8192,
            ..Default::default()
        };
        let eval = evaluate_stack(&catalog, &hw, &[UseCase::Coding, UseCase::Embedding], &opts);
        assert_eq!(eval.verdict, StackVerdict::FitsAllInVram);
        assert_eq!(eval.components.len(), 2);
        assert!(eval.total_vram_used_bytes <= eval.usable_vram_bytes);
    }
}
