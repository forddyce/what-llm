use std::hint::black_box;
use std::time::{Duration, Instant};

use crate::hardware::{GpuBackend, GpuVendor};

#[derive(Debug, Clone, Copy)]
pub struct GpuBandwidthMatch {
    pub bandwidth_gb_s: f64,
    pub backend: GpuBackend,
    pub vendor: GpuVendor,
    pub is_unified_memory: bool,
}

/// Measures real-world multi-threaded sequential RAM read bandwidth in GB/s.
/// Uses a buffer larger than typical L3 caches (up to 256 MiB) and runs for ~800ms.
pub fn measure_ram_bandwidth_gb_s(available_ram_bytes: u64, thread_hint: usize) -> f64 {
    // Choose 256 MiB normally, or 64-128 MiB on low-RAM machines so we never trigger OOM.
    let buf_bytes: usize = if available_ram_bytes >= 3 * 1024 * 1024 * 1024 {
        256 * 1024 * 1024
    } else if available_ram_bytes >= 1024 * 1024 * 1024 {
        128 * 1024 * 1024
    } else {
        32 * 1024 * 1024
    };

    let num_u64 = buf_bytes / std::mem::size_of::<u64>();
    let mut data: Vec<u64> = vec![0u64; num_u64];

    // Touch every OS page (4 KiB = 512 u64s) so zero-page faults don't skew timing.
    for (idx, slot) in data.iter_mut().step_by(512).enumerate() {
        *slot = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    }

    let threads = thread_hint.clamp(1, 16);
    let target_duration = Duration::from_millis(800);
    let min_passes = 2usize;

    let start = Instant::now();
    let mut total_bytes_read: u64 = 0;
    let mut passes = 0usize;

    while passes < min_passes || start.elapsed() < target_duration {
        let chunk_len = num_u64.div_ceil(threads);
        let pass_sum: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = data
                .chunks(chunk_len)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut a0 = 0u64;
                        let mut a1 = 0u64;
                        let mut a2 = 0u64;
                        let mut a3 = 0u64;
                        let mut a4 = 0u64;
                        let mut a5 = 0u64;
                        let mut a6 = 0u64;
                        let mut a7 = 0u64;

                        let (chunks, remainder) = chunk.as_chunks::<8>();
                        for block in chunks {
                            a0 = a0.wrapping_add(block[0]);
                            a1 = a1.wrapping_add(block[1]);
                            a2 = a2.wrapping_add(block[2]);
                            a3 = a3.wrapping_add(block[3]);
                            a4 = a4.wrapping_add(block[4]);
                            a5 = a5.wrapping_add(block[5]);
                            a6 = a6.wrapping_add(block[6]);
                            a7 = a7.wrapping_add(block[7]);
                        }
                        for &rem in remainder {
                            a0 = a0.wrapping_add(rem);
                        }
                        black_box(
                            a0.wrapping_add(a1)
                                .wrapping_add(a2)
                                .wrapping_add(a3)
                                .wrapping_add(a4)
                                .wrapping_add(a5)
                                .wrapping_add(a6)
                                .wrapping_add(a7),
                        )
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0))
                .fold(0u64, u64::wrapping_add)
        });
        black_box(pass_sum);
        total_bytes_read = total_bytes_read.saturating_add(buf_bytes as u64);
        passes += 1;
        if passes >= 64 {
            break;
        }
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let gb_s = (total_bytes_read as f64 / 1e9) / elapsed;
    gb_s.clamp(5.0, 2000.0)
}

/// Conservative default RAM bandwidth estimate when `--no-bench` is set.
pub fn estimate_default_ram_bandwidth_gb_s(is_apple_silicon: bool, cpu_brand: &str) -> f64 {
    if is_apple_silicon {
        if let Some(m) = lookup_gpu_specs(cpu_brand) {
            return m.bandwidth_gb_s;
        }
        return 200.0;
    }
    let lower = cpu_brand.to_ascii_lowercase();
    if lower.contains("epyc") || lower.contains("xeon") || lower.contains("threadripper") {
        160.0
    } else if lower.contains("ryzen 9")
        || lower.contains("ryzen 7")
        || lower.contains("ultra")
        || lower.contains("i9-14")
        || lower.contains("i7-14")
        || lower.contains("i9-13")
    {
        64.0
    } else {
        42.0
    }
}

struct GpuTableEntry {
    pattern: &'static str,
    bandwidth_gb_s: f64,
    backend: GpuBackend,
    vendor: GpuVendor,
    is_unified_memory: bool,
}

/// Ordered from most-specific to least-specific pattern within each family.
const GPU_BANDWIDTH_TABLE: &[GpuTableEntry] = &[
    // --- NVIDIA Blackwell / Hopper / Ada / Ampere / Turing / Pascal ---
    GpuTableEntry { pattern: "b200", bandwidth_gb_s: 8000.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "h200", bandwidth_gb_s: 4800.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "h100 sxm", bandwidth_gb_s: 3350.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "h100", bandwidth_gb_s: 2000.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a100-sxm4-80", bandwidth_gb_s: 2039.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a100 80", bandwidth_gb_s: 1935.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a100", bandwidth_gb_s: 1555.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx pro 6000", bandwidth_gb_s: 1792.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx 6000 ada", bandwidth_gb_s: 960.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx 5000 ada", bandwidth_gb_s: 576.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx 4000 ada", bandwidth_gb_s: 360.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx a6000", bandwidth_gb_s: 768.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx a5000", bandwidth_gb_s: 768.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx a4500", bandwidth_gb_s: 640.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "rtx a4000", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "l40s", bandwidth_gb_s: 864.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "l40", bandwidth_gb_s: 864.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a40", bandwidth_gb_s: 696.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a10g", bandwidth_gb_s: 600.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "a10", bandwidth_gb_s: 600.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "l4", bandwidth_gb_s: 300.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "v100", bandwidth_gb_s: 900.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "p100", bandwidth_gb_s: 732.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "p40", bandwidth_gb_s: 346.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "t4", bandwidth_gb_s: 300.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },

    // GeForce RTX 50 series
    GpuTableEntry { pattern: "5090", bandwidth_gb_s: 1792.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "5080", bandwidth_gb_s: 960.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "5070 ti", bandwidth_gb_s: 896.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "5070", bandwidth_gb_s: 672.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "5060 ti", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "5060", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },

    // GeForce RTX 40 series
    GpuTableEntry { pattern: "4090 laptop", bandwidth_gb_s: 576.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4090", bandwidth_gb_s: 1008.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4080 super", bandwidth_gb_s: 736.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4080 laptop", bandwidth_gb_s: 432.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4080", bandwidth_gb_s: 717.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4070 ti super", bandwidth_gb_s: 672.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4070 ti", bandwidth_gb_s: 504.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4070 super", bandwidth_gb_s: 504.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4070 laptop", bandwidth_gb_s: 256.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4070", bandwidth_gb_s: 504.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4060 ti", bandwidth_gb_s: 288.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4060 laptop", bandwidth_gb_s: 256.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "4060", bandwidth_gb_s: 272.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },

    // GeForce RTX 30 series
    GpuTableEntry { pattern: "3090 ti", bandwidth_gb_s: 1008.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3090", bandwidth_gb_s: 936.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3080 ti", bandwidth_gb_s: 912.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3080", bandwidth_gb_s: 760.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3070 ti", bandwidth_gb_s: 608.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3070", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3060 ti", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "3060", bandwidth_gb_s: 360.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },

    // GeForce RTX 20 / GTX 10 series
    GpuTableEntry { pattern: "2080 ti", bandwidth_gb_s: 616.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "2080", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "2070", bandwidth_gb_s: 448.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "2060", bandwidth_gb_s: 336.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "1080 ti", bandwidth_gb_s: 484.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },
    GpuTableEntry { pattern: "1080", bandwidth_gb_s: 320.0, backend: GpuBackend::Cuda, vendor: GpuVendor::Nvidia, is_unified_memory: false },

    // --- AMD Instinct / Radeon PRO / RX ---
    GpuTableEntry { pattern: "mi300x", bandwidth_gb_s: 5300.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "mi250x", bandwidth_gb_s: 3276.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "mi210", bandwidth_gb_s: 1638.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "w7900", bandwidth_gb_s: 864.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "w7800", bandwidth_gb_s: 576.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "9070 xt", bandwidth_gb_s: 640.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "9070", bandwidth_gb_s: 640.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7900 xtx", bandwidth_gb_s: 960.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7900 xt", bandwidth_gb_s: 800.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7900 gre", bandwidth_gb_s: 576.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7800 xt", bandwidth_gb_s: 624.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7700 xt", bandwidth_gb_s: 432.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "7600", bandwidth_gb_s: 288.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "6950 xt", bandwidth_gb_s: 576.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "6900 xt", bandwidth_gb_s: 512.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "6800 xt", bandwidth_gb_s: 512.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "6800", bandwidth_gb_s: 512.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "6700 xt", bandwidth_gb_s: 384.0, backend: GpuBackend::Rocm, vendor: GpuVendor::Amd, is_unified_memory: false },
    GpuTableEntry { pattern: "8060s", bandwidth_gb_s: 256.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Amd, is_unified_memory: true },

    // --- Apple Silicon Unified Memory ---
    GpuTableEntry { pattern: "m4 ultra", bandwidth_gb_s: 819.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m4 max", bandwidth_gb_s: 546.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m4 pro", bandwidth_gb_s: 273.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "apple m4", bandwidth_gb_s: 120.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m3 ultra", bandwidth_gb_s: 800.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m3 max", bandwidth_gb_s: 400.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m3 pro", bandwidth_gb_s: 150.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "apple m3", bandwidth_gb_s: 100.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m2 ultra", bandwidth_gb_s: 800.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m2 max", bandwidth_gb_s: 400.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m2 pro", bandwidth_gb_s: 200.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "apple m2", bandwidth_gb_s: 100.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m1 ultra", bandwidth_gb_s: 800.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m1 max", bandwidth_gb_s: 400.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m1 pro", bandwidth_gb_s: 200.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "apple m1", bandwidth_gb_s: 68.25, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    // Short Apple Silicon aliases (e.g. `--gpu "M1 Max"`, `--gpu "M4"`)
    GpuTableEntry { pattern: "m4", bandwidth_gb_s: 120.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m3", bandwidth_gb_s: 100.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m2", bandwidth_gb_s: 100.0, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },
    GpuTableEntry { pattern: "m1", bandwidth_gb_s: 68.25, backend: GpuBackend::Metal, vendor: GpuVendor::Apple, is_unified_memory: true },

    // --- Intel Arc ---
    GpuTableEntry { pattern: "arc b580", bandwidth_gb_s: 456.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
    GpuTableEntry { pattern: "arc b570", bandwidth_gb_s: 380.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
    GpuTableEntry { pattern: "arc a770", bandwidth_gb_s: 560.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
    GpuTableEntry { pattern: "arc a750", bandwidth_gb_s: 512.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
    GpuTableEntry { pattern: "arc a580", bandwidth_gb_s: 512.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
    GpuTableEntry { pattern: "arc a380", bandwidth_gb_s: 186.0, backend: GpuBackend::Vulkan, vendor: GpuVendor::Intel, is_unified_memory: false },
];

pub fn lookup_gpu_specs(name: &str) -> Option<GpuBandwidthMatch> {
    let normalized = name.to_ascii_lowercase();
    for entry in GPU_BANDWIDTH_TABLE {
        if normalized.contains(entry.pattern) {
            return Some(GpuBandwidthMatch {
                bandwidth_gb_s: entry.bandwidth_gb_s,
                backend: entry.backend,
                vendor: entry.vendor,
                is_unified_memory: entry.is_unified_memory,
            });
        }
    }
    None
}

/// Conservative fallback bandwidth estimate based on VRAM capacity when a GPU is unknown.
pub fn fallback_gpu_bandwidth_gb_s(vram_bytes: u64, vendor: GpuVendor) -> f64 {
    let vram_gb = vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if vendor == GpuVendor::Apple {
        if vram_gb >= 64.0 {
            400.0
        } else if vram_gb >= 24.0 {
            200.0
        } else {
            100.0
        }
    } else if vram_gb >= 48.0 {
        800.0
    } else if vram_gb >= 24.0 {
        700.0
    } else if vram_gb >= 16.0 {
        480.0
    } else if vram_gb >= 12.0 {
        360.0
    } else if vram_gb >= 8.0 {
        280.0
    } else {
        160.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_lookup_matches_specific_models_first() {
        let m4_max = lookup_gpu_specs("Apple M4 Max").expect("m4 max");
        assert!((m4_max.bandwidth_gb_s - 546.0).abs() < 0.1);
        assert!(m4_max.is_unified_memory);

        let rtx_4070_ti_s = lookup_gpu_specs("NVIDIA GeForce RTX 4070 Ti SUPER").expect("4070 ti s");
        assert!((rtx_4070_ti_s.bandwidth_gb_s - 672.0).abs() < 0.1);

        let rx_7900_xtx = lookup_gpu_specs("AMD Radeon RX 7900 XTX").expect("7900 xtx");
        assert!((rx_7900_xtx.bandwidth_gb_s - 960.0).abs() < 0.1);
    }

    #[test]
    fn ram_benchmark_produces_sane_bandwidth() {
        let bw = measure_ram_bandwidth_gb_s(256 * 1024 * 1024, 2);
        assert!(bw >= 5.0 && bw <= 2000.0, "unexpected bandwidth: {bw}");
    }
}
