use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::catalog::Modality;
use crate::fit::{FitAssessment, FitTier, KvCacheType};
use crate::hardware::{GpuBackend, HardwareProfile};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeFilter {
    All,
    LlamaCpp,
    Ollama,
    Vllm,
}

impl fmt::Display for RuntimeFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RuntimeFilter::All => write!(f, "all"),
            RuntimeFilter::LlamaCpp => write!(f, "llama-cpp"),
            RuntimeFilter::Ollama => write!(f, "ollama"),
            RuntimeFilter::Vllm => write!(f, "vllm"),
        }
    }
}

impl FromStr for RuntimeFilter {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(RuntimeFilter::All),
            "llama-cpp" | "llama.cpp" | "llama-server" | "llamacpp" => Ok(RuntimeFilter::LlamaCpp),
            "ollama" => Ok(RuntimeFilter::Ollama),
            "vllm" => Ok(RuntimeFilter::Vllm),
            other => Err(format!(
                "unknown runtime '{other}' (expected all, llama-cpp, ollama, or vllm)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedCommands {
    pub llama_server: Option<String>,
    pub ollama: Option<String>,
    pub vllm: Option<String>,
    pub specialized: Option<String>,
}

/// Generates pre-tuned, copy-pasteable runtime commands for a fitted model.
pub fn generate_commands(
    fit: &FitAssessment,
    hw: &HardwareProfile,
    runtime: RuntimeFilter,
) -> GeneratedCommands {
    let mut cmds = GeneratedCommands {
        llama_server: None,
        ollama: None,
        vllm: None,
        specialized: None,
    };

    if fit.tier == FitTier::DoesNotFit {
        return cmds;
    }

    match fit.modality {
        Modality::Text | Modality::Vision => {
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::LlamaCpp) {
                cmds.llama_server = Some(build_llama_server_cmd(fit, hw));
            }
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::Ollama) {
                cmds.ollama = build_ollama_cmd(fit);
            }
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::Vllm) {
                cmds.vllm = build_vllm_cmd(fit, hw);
            }
        }
        Modality::Embedding => {
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::LlamaCpp) {
                let ngl = if fit.tier == FitTier::FullGpu { 999 } else { 0 };
                cmds.llama_server = Some(format!(
                    "llama-server -hf {}:{} --embeddings -ngl {} --port 8081",
                    fit.hf_repo, fit.quant_name, ngl
                ));
            }
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::Ollama) {
                if let Some(tag) = &fit.ollama_tag {
                    cmds.ollama = Some(format!("ollama pull {tag} && ollama run {tag}"));
                }
            }
            if matches!(runtime, RuntimeFilter::All | RuntimeFilter::Vllm) {
                cmds.vllm = build_vllm_cmd(fit, hw);
            }
        }
        Modality::AudioStt => {
            let gpu_flag = if fit.tier == FitTier::CpuOnly {
                " --no-gpu"
            } else {
                ""
            };
            cmds.specialized = Some(format!(
                "whisper-server -m {}{} --port 8082  # hf://{}/{}",
                fit.filename, gpu_flag, fit.hf_repo, fit.filename
            ));
        }
        Modality::ImageGen => {
            let offload = if matches!(fit.tier, FitTier::PartialOffload | FitTier::CpuOnly) {
                " --offload-to-cpu"
            } else {
                ""
            };
            let steps = if fit.model_id.contains("schnell") {
                4
            } else {
                20
            };
            cmds.specialized = Some(format!(
                "sd-cli --diffusion-model {}{} -W 1024 -H 1024 --steps {} -p \"a studio photo\"  # hf://{}/{}",
                fit.filename, offload, steps, fit.hf_repo, fit.filename
            ));
        }
    }

    cmds
}

fn build_llama_server_cmd(fit: &FitAssessment, hw: &HardwareProfile) -> String {
    let mut parts = vec![
        "llama-server".to_string(),
        format!("-hf {}:{}", fit.hf_repo, fit.quant_name),
        format!("-c {}", fit.effective_context),
        format!("-ngl {}", fit.gpu_layers),
        "--flash-attn on".to_string(),
    ];

    if fit.kv_cache_type != KvCacheType::Fp16 {
        let kv = fit.kv_cache_type.llama_arg();
        parts.push(format!("-ctk {kv} -ctv {kv}"));
    }

    if fit.tier == FitTier::MoeOffload {
        // Offload routed MoE experts to CPU RAM while keeping attention + KV cache in VRAM.
        parts.push("-ot \".ffn_.*_exps.=CPU\"".to_string());
    }

    if let Some(split) = hw.llama_tensor_split_arg() {
        if fit.tier != FitTier::CpuOnly {
            parts.push(format!("--tensor-split {split}"));
        }
    }

    parts.join(" ")
}

fn build_ollama_cmd(fit: &FitAssessment) -> Option<String> {
    let tag = fit.ollama_tag.as_deref()?;
    let mut env_prefix = Vec::new();
    if fit.kv_cache_type != KvCacheType::Fp16 {
        env_prefix.push("OLLAMA_FLASH_ATTENTION=1".to_string());
        env_prefix.push(format!(
            "OLLAMA_KV_CACHE_TYPE={}",
            fit.kv_cache_type.ollama_arg()
        ));
    }
    if fit.effective_context > 4096 {
        env_prefix.push(format!("OLLAMA_CONTEXT_LENGTH={}", fit.effective_context));
    }
    if env_prefix.is_empty() {
        Some(format!("ollama run {tag}"))
    } else {
        Some(format!("{} ollama run {tag}", env_prefix.join(" ")))
    }
}

fn build_vllm_cmd(fit: &FitAssessment, hw: &HardwareProfile) -> Option<String> {
    let repo = fit.vllm_repo.as_deref()?;
    // vLLM targets CUDA/ROCm GPU deployments running fully in VRAM.
    if fit.tier != FitTier::FullGpu {
        return None;
    }
    if !matches!(
        hw.primary_backend(),
        Some(GpuBackend::Cuda) | Some(GpuBackend::Rocm)
    ) {
        return None;
    }

    let mut parts = vec![format!("vllm serve {repo}")];
    if fit.modality != Modality::Embedding {
        parts.push(format!("--max-model-len {}", fit.effective_context));
    }
    if hw.gpu_count() > 1 {
        parts.push(format!("--tensor-parallel-size {}", hw.gpu_count()));
    }
    if fit.kv_cache_type != KvCacheType::Fp16 {
        parts.push("--kv-cache-dtype fp8".to_string());
    }
    parts.push("--gpu-memory-utilization 0.90".to_string());

    Some(parts.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{detect_hardware, HardwareOverrides};

    #[test]
    fn generates_llama_ollama_and_vllm_for_multi_gpu_cuda() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 3090".to_string()),
            vram_gb: Some(48.0),
            gpu_count: Some(2),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        let fit = FitAssessment {
            model_id: "qwen3-32b".to_string(),
            model_name: "Qwen3 32B".to_string(),
            family: "qwen3".to_string(),
            modality: Modality::Text,
            quant_name: "Q4_K_M".to_string(),
            hf_repo: "unsloth/Qwen3-32B-GGUF".to_string(),
            filename: "Qwen3-32B-Q4_K_M.gguf".to_string(),
            ollama_tag: Some("qwen3:32b".to_string()),
            vllm_repo: Some("Qwen/Qwen3-32B".to_string()),
            effective_context: 16384,
            kv_cache_type: KvCacheType::Q8_0,
            weights_bytes: 19_800_000_000,
            kv_cache_bytes: 2_147_483_648,
            overhead_bytes: 1_073_741_824,
            total_bytes: 23_021_225_472,
            vram_used_bytes: 23_021_225_472,
            ram_used_bytes: 0,
            tier: FitTier::FullGpu,
            gpu_layers: 999,
            total_layers: 64,
            estimated_tok_s: 32.0,
            performance_label: "32.0 tok/s".to_string(),
            score: 90.0,
            is_moe: false,
            optimization_note: None,
            warnings: vec![],
        };

        let cmds = generate_commands(&fit, &hw, RuntimeFilter::All);
        let llama = cmds.llama_server.expect("llama cmd");
        assert!(llama.contains("-ctk q8_0 -ctv q8_0"));
        assert!(llama.contains("--tensor-split 24,24"));

        let ollama = cmds.ollama.expect("ollama cmd");
        assert!(ollama.contains("OLLAMA_KV_CACHE_TYPE=q8_0"));
        assert!(ollama.contains("ollama run qwen3:32b"));

        let vllm = cmds.vllm.expect("vllm cmd");
        assert!(vllm.contains("--tensor-parallel-size 2"));
        assert!(vllm.contains("--kv-cache-dtype fp8"));
    }
}
