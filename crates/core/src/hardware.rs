use std::fmt;
use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::System;

use crate::bench::{
    estimate_default_ram_bandwidth_gb_s, fallback_gpu_bandwidth_gb_s, lookup_gpu_specs,
    measure_ram_bandwidth_gb_s,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Unknown,
}

impl fmt::Display for GpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuBackend::Cuda => write!(f, "CUDA"),
            GpuBackend::Rocm => write!(f, "ROCm"),
            GpuBackend::Metal => write!(f, "Metal"),
            GpuBackend::Vulkan => write!(f, "Vulkan"),
            GpuBackend::Unknown => write!(f, "Unknown"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub has_neon: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub name: String,
    pub vendor: GpuVendor,
    pub backend: GpuBackend,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: Option<u64>,
    pub bandwidth_gb_s: f64,
    pub is_unified_memory: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub ram_bandwidth_gb_s: f64,
    pub ram_bandwidth_measured: bool,
    pub gpus: Vec<GpuDevice>,
    pub is_unified_memory: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct HardwareOverrides {
    /// Total VRAM override in GiB (or per-GPU if `gpu_count` > 1 and `--vram` is total? We treat `--vram` as total VRAM across GPUs, matching common usage like `--vram 48 --gpu-count 2`).
    pub vram_gb: Option<f64>,
    pub ram_gb: Option<f64>,
    pub gpu_name: Option<String>,
    pub gpu_count: Option<usize>,
    pub ram_bandwidth_gb_s: Option<f64>,
    pub run_benchmark: bool,
}

impl HardwareProfile {
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_total_bytes).sum()
    }

    pub fn gpu_count(&self) -> usize {
        self.gpus.len()
    }

    pub fn primary_backend(&self) -> Option<GpuBackend> {
        self.gpus.first().map(|g| g.backend)
    }

    /// Usable VRAM after OS/display headroom (or macOS 75% wired limit for Apple Silicon).
    pub fn usable_vram_bytes(&self) -> u64 {
        if self.gpus.is_empty() {
            return 0;
        }
        if self.is_unified_memory {
            // Apple Silicon default macOS Metal wired memory limit (~75% of total unified memory).
            return ((self.ram_total_bytes as f64) * 0.75) as u64;
        }

        self.gpus
            .iter()
            .enumerate()
            .map(|(idx, gpu)| {
                // Primary GPU reserves 10% for OS/compositor; secondary GPUs reserve 5%.
                let keep_ratio = if idx == 0 { 0.90 } else { 0.95 };
                (gpu.vram_total_bytes as f64 * keep_ratio) as u64
            })
            .sum()
    }

    /// Usable system RAM outside of unified memory (0 on Apple Silicon so we never double-count).
    pub fn usable_ram_bytes(&self) -> u64 {
        if self.is_unified_memory {
            return 0;
        }
        let reserve = (2 * GIB).max((self.ram_total_bytes as f64 * 0.15) as u64);
        self.ram_total_bytes.saturating_sub(reserve)
    }

    /// Effective GPU memory bandwidth (GB/s) accounting for multi-GPU split mode.
    /// - `tensor_parallel = false`: layer-split (llama.cpp default) -> harmonic mean across GPUs * 0.94
    /// - `tensor_parallel = true`: tensor-parallel (vLLM / row-split) -> aggregate bandwidth * interconnect efficiency
    pub fn effective_gpu_bandwidth_gb_s(&self, tensor_parallel: bool) -> f64 {
        if self.gpus.is_empty() {
            return 0.0;
        }
        if self.gpus.len() == 1 {
            return self.gpus[0].bandwidth_gb_s;
        }

        let total_vram: f64 = self.gpus.iter().map(|g| g.vram_total_bytes as f64).sum();
        if total_vram <= 0.0 {
            return self.gpus[0].bandwidth_gb_s;
        }

        if tensor_parallel {
            let sum_bw: f64 = self.gpus.iter().map(|g| g.bandwidth_gb_s).sum();
            let efficiency = match self.gpus.len() {
                2 => 0.84,
                3..=4 => 0.76,
                _ => 0.68,
            };
            sum_bw * efficiency
        } else {
            // In layer-split, each GPU processes a fraction of layers proportional to its VRAM.
            // Time per token = sum_i (frac_i / bw_i), so effective bandwidth is the VRAM-weighted harmonic mean.
            let inv_bw: f64 = self
                .gpus
                .iter()
                .map(|g| (g.vram_total_bytes as f64 / total_vram) / g.bandwidth_gb_s.max(1.0))
                .sum();
            (1.0 / inv_bw) * 0.94
        }
    }

    /// Per-GPU proportional split string for `llama-server --tensor-split` (e.g. `"24,24"`).
    pub fn llama_tensor_split_arg(&self) -> Option<String> {
        if self.gpus.len() < 2 {
            return None;
        }
        let parts: Vec<String> = self
            .gpus
            .iter()
            .map(|g| {
                let gb = (g.vram_total_bytes as f64 / GIB as f64).round().max(1.0) as u64;
                gb.to_string()
            })
            .collect();
        Some(parts.join(","))
    }
}

/// Detects host hardware safely (never panics on missing binaries) and applies any CLI overrides.
pub fn detect_hardware(overrides: &HardwareOverrides) -> HardwareProfile {
    let mut sys = System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());

    let logical_cores = sys.cpus().len().max(1);
    let physical_cores = sys.physical_core_count().unwrap_or(logical_cores).max(1);
    let (has_avx2, has_avx512, has_neon) = detect_cpu_simd_flags();

    let cpu = CpuInfo {
        brand: cpu_brand.clone(),
        physical_cores,
        logical_cores,
        has_avx2,
        has_avx512,
        has_neon,
    };

    let mut ram_total_bytes = sys.total_memory();
    let mut ram_available_bytes = sys.available_memory();
    if ram_available_bytes == 0 {
        ram_available_bytes = (ram_total_bytes as f64 * 0.75) as u64;
    }

    let mut warnings = Vec::new();
    let mut gpus: Vec<GpuDevice> = Vec::new();

    // If user passed explicit GPU/VRAM simulation overrides, build synthetic GPU profile cleanly
    // instead of leaking host GPUs into the simulated machine.
    let simulating_gpu = overrides.vram_gb.is_some()
        || overrides.gpu_name.is_some()
        || overrides.gpu_count.is_some();

    if let Some(ram_gb) = overrides.ram_gb {
        ram_total_bytes = (ram_gb.max(1.0) * GIB as f64) as u64;
        ram_available_bytes = (ram_total_bytes as f64 * 0.85) as u64;
    }

    if simulating_gpu {
        let count = overrides.gpu_count.unwrap_or(1);
        let name = overrides
            .gpu_name
            .clone()
            .unwrap_or_else(|| "Simulated GPU".to_string());
        let matched = lookup_gpu_specs(&name);

        let is_unified = matched.is_some_and(|m| m.is_unified_memory);
        let total_vram_bytes = if let Some(vram_gb) = overrides.vram_gb {
            (vram_gb.max(0.0) * GIB as f64) as u64
        } else if is_unified {
            ram_total_bytes
        } else {
            // Reasonable default if user passed only `--gpu "RTX 4080"` without `--vram`
            infer_default_vram_bytes(&name).unwrap_or(16 * GIB) * count as u64
        };

        if total_vram_bytes > 0 && count > 0 {
            let per_gpu_bytes = if is_unified {
                total_vram_bytes
            } else {
                total_vram_bytes / count as u64
            };
            let vendor = matched
                .map(|m| m.vendor)
                .unwrap_or_else(|| infer_vendor(&name));
            let backend = matched
                .map(|m| m.backend)
                .unwrap_or_else(|| default_backend_for_vendor(vendor));
            let bandwidth_gb_s = matched
                .map(|m| m.bandwidth_gb_s)
                .unwrap_or_else(|| fallback_gpu_bandwidth_gb_s(per_gpu_bytes, vendor));

            let actual_count = if is_unified { 1 } else { count };
            for _ in 0..actual_count {
                gpus.push(GpuDevice {
                    name: name.clone(),
                    vendor,
                    backend,
                    vram_total_bytes: per_gpu_bytes,
                    vram_free_bytes: None,
                    bandwidth_gb_s,
                    is_unified_memory: is_unified,
                });
            }
            if is_unified && overrides.ram_gb.is_none() {
                ram_total_bytes = total_vram_bytes;
                ram_available_bytes = (total_vram_bytes as f64 * 0.80) as u64;
            }
        }
    } else {
        gpus = probe_host_gpus(&cpu_brand, ram_total_bytes, &mut warnings);
    }

    let is_unified_memory = !gpus.is_empty() && gpus.iter().all(|g| g.is_unified_memory);

    let (ram_bandwidth_gb_s, ram_bandwidth_measured) = if let Some(bw) = overrides.ram_bandwidth_gb_s
    {
        (bw.max(1.0), false)
    } else if overrides.run_benchmark && !simulating_gpu && overrides.ram_gb.is_none() {
        let measured = measure_ram_bandwidth_gb_s(ram_available_bytes, physical_cores);
        (measured, true)
    } else {
        let est = if is_unified_memory {
            gpus[0].bandwidth_gb_s
        } else {
            estimate_default_ram_bandwidth_gb_s(is_unified_memory, &cpu_brand)
        };
        (est, false)
    };

    // Warn if live free VRAM on a discrete GPU is notably lower than nominal headroom.
    for gpu in &gpus {
        if let Some(free) = gpu.vram_free_bytes {
            let nominal_free = (gpu.vram_total_bytes as f64 * 0.80) as u64;
            if free < nominal_free {
                let used_gb =
                    gpu.vram_total_bytes.saturating_sub(free) as f64 / GIB as f64;
                warnings.push(format!(
                    "{} currently has {:.1} GiB VRAM in use by other processes ({:.1} GiB free).",
                    gpu.name,
                    used_gb,
                    free as f64 / GIB as f64
                ));
            }
        }
    }

    if gpus.is_empty() && !simulating_gpu {
        warnings.push(
            "No discrete or Metal GPU detected; falling back to CPU/RAM-only recommendations."
                .to_string(),
        );
    }

    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu,
        ram_total_bytes,
        ram_available_bytes,
        ram_bandwidth_gb_s,
        ram_bandwidth_measured,
        gpus,
        is_unified_memory,
        warnings,
    }
}

fn detect_cpu_simd_flags() -> (bool, bool, bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let avx2 = std::is_x86_feature_detected!("avx2");
        let avx512 = std::is_x86_feature_detected!("avx512f");
        (avx2, avx512, false)
    }
    #[cfg(target_arch = "aarch64")]
    {
        (false, false, true)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (false, false, false)
    }
}

fn probe_host_gpus(
    cpu_brand: &str,
    ram_total_bytes: u64,
    warnings: &mut Vec<String>,
) -> Vec<GpuDevice> {
    let mut gpus = Vec::new();

    // 1. Apple Silicon on macOS
    #[cfg(target_os = "macos")]
    {
        if let Some(apple_gpu) = probe_apple_silicon(cpu_brand, ram_total_bytes) {
            gpus.push(apple_gpu);
            return gpus;
        }
    }

    // 2. NVIDIA via nvidia-smi (Linux & Windows)
    gpus.extend(probe_nvidia_smi());

    // 3. AMD / Intel on Linux via sysfs + rocm-smi
    #[cfg(target_os = "linux")]
    {
        let amd_linux = probe_linux_drm_gpus();
        for dev in amd_linux {
            // Avoid duplicating NVIDIA GPUs already captured via nvidia-smi
            if dev.vendor != GpuVendor::Nvidia || gpus.is_empty() {
                gpus.push(dev);
            }
        }
        if !gpus.iter().any(|g| g.vendor == GpuVendor::Amd) {
            gpus.extend(probe_rocm_smi());
        }
    }

    // 4. AMD / Intel on Windows via PowerShell / WMI + qwMemorySize registry lookup
    #[cfg(target_os = "windows")]
    {
        if gpus.is_empty() {
            gpus.extend(probe_windows_gpus());
        }
    }

    let _ = (cpu_brand, ram_total_bytes, warnings);
    gpus
}

fn probe_nvidia_smi() -> Vec<GpuDevice> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_nvidia_smi_csv(&stdout)
}

pub fn parse_nvidia_smi_csv(csv: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    for line in csv.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 2 {
            continue;
        }
        let name = parts[0].to_string();
        let Ok(total_mib) = parts[1].parse::<u64>() else {
            continue;
        };
        let free_mib = parts.get(2).and_then(|s| s.parse::<u64>().ok());
        let total_bytes = total_mib.saturating_mul(MIB);
        let free_bytes = free_mib.map(|m| m.saturating_mul(MIB));
        let matched = lookup_gpu_specs(&name);
        let bw = matched
            .map(|m| m.bandwidth_gb_s)
            .unwrap_or_else(|| fallback_gpu_bandwidth_gb_s(total_bytes, GpuVendor::Nvidia));

        devices.push(GpuDevice {
            name,
            vendor: GpuVendor::Nvidia,
            backend: GpuBackend::Cuda,
            vram_total_bytes: total_bytes,
            vram_free_bytes: free_bytes,
            bandwidth_gb_s: bw,
            is_unified_memory: false,
        });
    }
    devices
}

#[cfg(target_os = "linux")]
fn probe_linux_drm_gpus() -> Vec<GpuDevice> {
    use std::fs;
    use std::path::Path;

    let mut devices = Vec::new();
    let drm_dir = Path::new("/sys/class/drm");
    let Ok(entries) = fs::read_dir(drm_dir) else {
        return devices;
    };

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        // Match card0, card1, ... but skip card0-DP-1 connector entries
        if !fname_str.starts_with("card") || fname_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let vendor_hex = fs::read_to_string(dev_dir.join("vendor"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();

        let vendor = match vendor_hex.as_str() {
            "0x1002" => GpuVendor::Amd,
            "0x8086" => GpuVendor::Intel,
            _ => continue,
        };

        let vram_total_str = fs::read_to_string(dev_dir.join("mem_info_vram_total"))
            .or_else(|_| fs::read_to_string(dev_dir.join("lmem_total_bytes")));
        let Ok(total_raw) = vram_total_str else {
            continue;
        };
        let Ok(vram_total_bytes) = total_raw.trim().parse::<u64>() else {
            continue;
        };
        // Skip tiny integrated framebuffers (< 512 MiB)
        if vram_total_bytes < 512 * MIB {
            continue;
        }

        let vram_used_bytes = fs::read_to_string(dev_dir.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let vram_free_bytes = vram_used_bytes.map(|u| vram_total_bytes.saturating_sub(u));

        let name = fs::read_to_string(dev_dir.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| match vendor {
                GpuVendor::Amd => format!("AMD Radeon GPU ({fname_str})"),
                GpuVendor::Intel => format!("Intel Arc GPU ({fname_str})"),
                _ => format!("GPU ({fname_str})"),
            });

        let matched = lookup_gpu_specs(&name);
        let backend = matched
            .map(|m| m.backend)
            .unwrap_or_else(|| default_backend_for_vendor(vendor));
        let bandwidth_gb_s = matched
            .map(|m| m.bandwidth_gb_s)
            .unwrap_or_else(|| fallback_gpu_bandwidth_gb_s(vram_total_bytes, vendor));

        devices.push(GpuDevice {
            name,
            vendor,
            backend,
            vram_total_bytes,
            vram_free_bytes,
            bandwidth_gb_s,
            is_unified_memory: matched.is_some_and(|m| m.is_unified_memory),
        });
    }

    devices
}

#[cfg(target_os = "linux")]
fn probe_rocm_smi() -> Vec<GpuDevice> {
    let output = Command::new("rocm-smi")
        .args(["--showmeminfo", "vram", "--csv"])
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut devices = Vec::new();
    for line in stdout.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() >= 3 {
            if let Ok(total_bytes) = cols[1].parse::<u64>() {
                if total_bytes < 512 * MIB {
                    continue;
                }
                let used_bytes = cols[2].parse::<u64>().ok();
                let name = format!("AMD ROCm GPU ({})", cols[0]);
                let bw = fallback_gpu_bandwidth_gb_s(total_bytes, GpuVendor::Amd);
                devices.push(GpuDevice {
                    name,
                    vendor: GpuVendor::Amd,
                    backend: GpuBackend::Rocm,
                    vram_total_bytes: total_bytes,
                    vram_free_bytes: used_bytes.map(|u| total_bytes.saturating_sub(u)),
                    bandwidth_gb_s: bw,
                    is_unified_memory: false,
                });
            }
        }
    }
    devices
}

#[cfg(target_os = "macos")]
fn probe_apple_silicon(cpu_brand: &str, ram_total_bytes: u64) -> Option<GpuDevice> {
    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cpu_brand.to_string());

    if !brand.to_ascii_lowercase().contains("apple") && std::env::consts::ARCH != "aarch64" {
        return None;
    }

    let memsize = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .unwrap_or(ram_total_bytes);

    let matched = lookup_gpu_specs(&brand);
    let bw = matched
        .map(|m| m.bandwidth_gb_s)
        .unwrap_or_else(|| fallback_gpu_bandwidth_gb_s(memsize, GpuVendor::Apple));

    Some(GpuDevice {
        name: format!("{brand} (Unified Memory)"),
        vendor: GpuVendor::Apple,
        backend: GpuBackend::Metal,
        vram_total_bytes: memsize,
        vram_free_bytes: None,
        bandwidth_gb_s: bw,
        is_unified_memory: true,
    })
}

#[cfg(target_os = "windows")]
fn probe_windows_gpus() -> Vec<GpuDevice> {
    // Query display adapters via registry qwMemorySize (64-bit) to bypass Win32_VideoController's 4GB u32 cap.
    let script = r#"
        $reg = Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue
        foreach ($r in $reg) {
            if ($r.DriverDesc -and $r.'HardwareInformation.qwMemorySize') {
                "$($r.DriverDesc)|$($r.'HardwareInformation.qwMemorySize')"
            }
        }
    "#;
    let output = Command::new("powershell")
        .args(["-NoProfile", "-Command", script])
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut devices = Vec::new();
    for line in stdout.lines() {
        let Some((name_raw, bytes_raw)) = line.split_once('|') else {
            continue;
        };
        let name = name_raw.trim().to_string();
        let Ok(vram_bytes) = bytes_raw.trim().parse::<u64>() else {
            continue;
        };
        if vram_bytes < 512 * MIB {
            continue;
        }
        let matched = lookup_gpu_specs(&name);
        let vendor = matched.map(|m| m.vendor).unwrap_or_else(|| infer_vendor(&name));
        let backend = matched
            .map(|m| m.backend)
            .unwrap_or_else(|| default_backend_for_vendor(vendor));
        let bandwidth_gb_s = matched
            .map(|m| m.bandwidth_gb_s)
            .unwrap_or_else(|| fallback_gpu_bandwidth_gb_s(vram_bytes, vendor));
        devices.push(GpuDevice {
            name,
            vendor,
            backend,
            vram_total_bytes: vram_bytes,
            vram_free_bytes: None,
            bandwidth_gb_s,
            is_unified_memory: matched.is_some_and(|m| m.is_unified_memory),
        });
    }
    devices
}

fn infer_vendor(name: &str) -> GpuVendor {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia")
        || lower.contains("rtx")
        || lower.contains("gtx")
        || lower.contains("geforce")
        || lower.contains("quadro")
        || lower.contains("tesla")
        || lower.contains("h100")
        || lower.contains("a100")
    {
        GpuVendor::Nvidia
    } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("instinct") {
        GpuVendor::Amd
    } else if lower.contains("apple")
        || lower.contains("m1")
        || lower.contains("m2")
        || lower.contains("m3")
        || lower.contains("m4")
    {
        GpuVendor::Apple
    } else if lower.contains("intel") || lower.contains("arc") {
        GpuVendor::Intel
    } else {
        GpuVendor::Other
    }
}

fn default_backend_for_vendor(vendor: GpuVendor) -> GpuBackend {
    match vendor {
        GpuVendor::Nvidia => GpuBackend::Cuda,
        GpuVendor::Amd => GpuBackend::Rocm,
        GpuVendor::Apple => GpuBackend::Metal,
        GpuVendor::Intel => GpuBackend::Vulkan,
        GpuVendor::Other => GpuBackend::Vulkan,
    }
}

fn infer_default_vram_bytes(name: &str) -> Option<u64> {
    let lower = name.to_ascii_lowercase();
    let gb = if lower.contains("5090") {
        32
    } else if lower.contains("4090") || lower.contains("3090") || lower.contains("7900 xtx") {
        24
    } else if lower.contains("7900 xt") {
        20
    } else if lower.contains("5080")
        || lower.contains("4080")
        || lower.contains("4070 ti super")
        || lower.contains("7800 xt")
        || lower.contains("a770")
    {
        16
    } else if lower.contains("4070") || lower.contains("3060") || lower.contains("b580") {
        12
    } else if lower.contains("4060") || lower.contains("3070") {
        8
    } else if lower.contains("a6000") || lower.contains("6000 ada") || lower.contains("w7900") {
        48
    } else if lower.contains("a100") || lower.contains("h100") {
        80
    } else {
        return None;
    };
    Some(gb * GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_gpu_nvidia_smi_csv() {
        let csv = "NVIDIA GeForce RTX 3090, 24576, 23800\nNVIDIA GeForce RTX 3090, 24576, 24400\n";
        let gpus = parse_nvidia_smi_csv(csv);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].vram_total_bytes, 24576 * MIB);
        assert!((gpus[0].bandwidth_gb_s - 936.0).abs() < 0.1);
    }

    #[test]
    fn apple_silicon_unified_memory_does_not_double_count_ram() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("Apple M1 Max".to_string()),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        assert!(hw.is_unified_memory);
        assert_eq!(hw.usable_ram_bytes(), 0);
        // 75% of 64 GiB = 48 GiB
        assert_eq!(hw.usable_vram_bytes(), 48 * GIB);
    }

    #[test]
    fn multi_gpu_bandwidth_scales_realistically() {
        let hw = detect_hardware(&HardwareOverrides {
            gpu_name: Some("RTX 3090".to_string()),
            vram_gb: Some(48.0),
            gpu_count: Some(2),
            ram_gb: Some(64.0),
            run_benchmark: false,
            ..Default::default()
        });
        assert_eq!(hw.gpu_count(), 2);
        let layer_bw = hw.effective_gpu_bandwidth_gb_s(false);
        let tp_bw = hw.effective_gpu_bandwidth_gb_s(true);
        assert!(layer_bw > 850.0 && layer_bw < 936.0, "layer_bw={layer_bw}");
        assert!(tp_bw > 1500.0 && tp_bw < 1700.0, "tp_bw={tp_bw}");
    }
}
