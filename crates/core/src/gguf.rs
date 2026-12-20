use std::collections::HashMap;

use thiserror::Error;

use crate::catalog::ArchitectureSpec;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("Invalid GGUF magic bytes (expected 'GGUF')")]
    InvalidMagic,
    #[error("Unsupported GGUF version: {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),
    #[error("Unknown GGUF metadata value type: {0}")]
    UnknownValueType(u32),
    #[error("Buffer ended before required metadata was parsed (need larger range)")]
    NeedMoreBytes,
    #[error("Invalid UTF-8 string in GGUF header")]
    InvalidUtf8,
    #[error("Missing required GGUF metadata key: {0}")]
    MissingKey(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// For numeric arrays (like per-layer KV head counts), we retain u64 values.
    /// Giant string/token arrays are skipped without allocating all elements.
    NumericArray(Vec<u64>),
    SkippedArray {
        elem_type: u32,
        len: u64,
    },
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U8(v) => Some(*v as u32),
            GgufValue::U16(v) => Some(*v as u32),
            GgufValue::U32(v) => Some(*v),
            GgufValue::U64(v) => u32::try_from(*v).ok(),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u32),
            GgufValue::I64(v) if *v >= 0 => u32::try_from(*v).ok(),
            GgufValue::NumericArray(arr) => {
                arr.iter().copied().max().and_then(|v| u32::try_from(v).ok())
            }
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            GgufValue::NumericArray(arr) => arr.iter().copied().max(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub complete: bool,
}

impl GgufHeader {
    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
    }

    pub fn general_name(&self) -> Option<&str> {
        self.metadata.get("general.name").and_then(|v| v.as_str())
    }

    pub fn size_label(&self) -> Option<&str> {
        self.metadata
            .get("general.size_label")
            .and_then(|v| v.as_str())
    }

    /// Returns true when the header already contains all core architecture fields
    /// needed to construct an `ArchitectureSpec`, even if the buffer stopped early
    /// before huge tokenizer arrays.
    pub fn has_core_architecture_fields(&self) -> bool {
        let Some(arch) = self.architecture() else {
            return false;
        };
        let block_count = self.get_arch_u32(arch, "block_count").is_some();
        let embed_len = self.get_arch_u32(arch, "embedding_length").is_some();
        let head_count = self.get_arch_u32(arch, "attention.head_count").is_some();
        let ctx_len = self.get_arch_u32(arch, "context_length").is_some();
        block_count && embed_len && head_count && ctx_len
    }

    fn get_arch_u32(&self, arch: &str, suffix: &str) -> Option<u32> {
        let key = format!("{arch}.{suffix}");
        self.metadata.get(&key).and_then(|v| v.as_u32())
    }

    /// Converts parsed GGUF metadata into `ArchitectureSpec`.
    /// `fallback_total_params_b` is used if `general.size_label` cannot be parsed.
    pub fn to_architecture_spec(
        &self,
        fallback_total_params_b: Option<f32>,
    ) -> Result<ArchitectureSpec, GgufError> {
        let arch = self
            .architecture()
            .ok_or_else(|| GgufError::MissingKey("general.architecture".to_string()))?
            .to_string();

        let num_layers = self
            .get_arch_u32(&arch, "block_count")
            .ok_or_else(|| GgufError::MissingKey(format!("{arch}.block_count")))?;
        let hidden_size = self
            .get_arch_u32(&arch, "embedding_length")
            .ok_or_else(|| GgufError::MissingKey(format!("{arch}.embedding_length")))?;
        let num_attention_heads = self
            .get_arch_u32(&arch, "attention.head_count")
            .ok_or_else(|| GgufError::MissingKey(format!("{arch}.attention.head_count")))?;
        let num_kv_heads = self
            .get_arch_u32(&arch, "attention.head_count_kv")
            .unwrap_or(num_attention_heads);

        let key_len = self.get_arch_u32(&arch, "attention.key_length");
        let val_len = self.get_arch_u32(&arch, "attention.value_length");
        let head_dim = match (key_len, val_len) {
            (Some(k), Some(v)) => (k + v) / 2,
            (Some(k), None) => k,
            (None, Some(v)) => v,
            (None, None) => hidden_size.checked_div(num_attention_heads).unwrap_or(128),
        };

        let max_context_length = self
            .get_arch_u32(&arch, "context_length")
            .unwrap_or(8192);

        let expert_count = self.get_arch_u32(&arch, "expert_count");
        let expert_used_count = self.get_arch_u32(&arch, "expert_used_count");
        let is_moe = expert_count.is_some_and(|c| c > 1);

        let (parsed_total, parsed_active) = self
            .size_label()
            .map(parse_size_label)
            .unwrap_or((None, None));

        let total_params_b = match (parsed_total, fallback_total_params_b) {
            (Some(parsed), Some(fb)) if parsed > fb * 2.5 || parsed < fb * 0.4 => fb,
            (Some(parsed), _) => parsed,
            (None, Some(fb)) => fb,
            (None, None) => estimate_params_b(num_layers, hidden_size, expert_count),
        };

        let active_params_b = if let Some(a) = parsed_active {
            a
        } else if is_moe {
            match (expert_count, expert_used_count) {
                (Some(total_e), Some(used_e)) if total_e > 0 => {
                    // Attention + embeddings + shared experts typically account for ~10-15% of total params,
                    // while routed FFN experts scale by used_e / total_e.
                    let shared_frac = 0.10_f32;
                    let routed_frac = (1.0 - shared_frac) * (used_e as f32 / total_e as f32);
                    (total_params_b * (shared_frac + routed_frac)).min(total_params_b)
                }
                _ => total_params_b * 0.25,
            }
        } else {
            total_params_b
        };

        Ok(ArchitectureSpec {
            architecture_name: arch,
            total_params_b,
            active_params_b,
            num_layers,
            hidden_size,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            max_context_length,
            is_moe,
            expert_count,
            expert_used_count,
        })
    }
}

/// Parses a GGUF v2/v3 header from a byte slice (typically fetched via HTTP Range).
/// If the slice ends mid-header after all required architecture metadata keys have
/// been extracted (common when large `tokenizer.ggml.tokens` arrays follow), it
/// succeeds with `complete = false`. If required keys have not been seen yet, it
/// returns `Err(GgufError::NeedMoreBytes)` so the caller can expand the HTTP range.
pub fn parse_gguf_header(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    let mut cursor = Cursor::new(bytes);

    let magic = cursor.read_exact::<4>()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic);
    }

    let version = cursor.read_u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = cursor.read_u64()?;
    let metadata_kv_count = cursor.read_u64()?;

    let mut header = GgufHeader {
        version,
        tensor_count,
        metadata_kv_count,
        metadata: HashMap::new(),
        complete: false,
    };

    for _ in 0..metadata_kv_count {
        let key = match cursor.read_string() {
            Ok(k) => k,
            Err(GgufError::NeedMoreBytes) => {
                if header.has_core_architecture_fields() {
                    return Ok(header);
                }
                return Err(GgufError::NeedMoreBytes);
            }
            Err(e) => return Err(e),
        };

        let val_type = match cursor.read_u32() {
            Ok(t) => t,
            Err(GgufError::NeedMoreBytes) => {
                if header.has_core_architecture_fields() {
                    return Ok(header);
                }
                return Err(GgufError::NeedMoreBytes);
            }
            Err(e) => return Err(e),
        };

        // Keep memory lean: skip tokenizer blobs unless we need to advance past them.
        let keep_value = is_interesting_key(&key);
        let value = match read_value(&mut cursor, val_type, keep_value) {
            Ok(v) => v,
            Err(GgufError::NeedMoreBytes) => {
                if header.has_core_architecture_fields() {
                    return Ok(header);
                }
                return Err(GgufError::NeedMoreBytes);
            }
            Err(e) => return Err(e),
        };

        if let Some(v) = value {
            header.metadata.insert(key, v);
        }
    }

    header.complete = true;
    Ok(header)
}

fn is_interesting_key(key: &str) -> bool {
    if key.starts_with("tokenizer.") {
        return false;
    }
    key.starts_with("general.")
        || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".context_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".feed_forward_length")
}

fn read_value(
    cursor: &mut Cursor<'_>,
    val_type: u32,
    keep: bool,
) -> Result<Option<GgufValue>, GgufError> {
    match val_type {
        0 => {
            let v = cursor.read_u8()?;
            Ok(keep.then_some(GgufValue::U8(v)))
        }
        1 => {
            let v = cursor.read_u8()? as i8;
            Ok(keep.then_some(GgufValue::I8(v)))
        }
        2 => {
            let v = cursor.read_u16()?;
            Ok(keep.then_some(GgufValue::U16(v)))
        }
        3 => {
            let v = cursor.read_i16()?;
            Ok(keep.then_some(GgufValue::I16(v)))
        }
        4 => {
            let v = cursor.read_u32()?;
            Ok(keep.then_some(GgufValue::U32(v)))
        }
        5 => {
            let v = cursor.read_i32()?;
            Ok(keep.then_some(GgufValue::I32(v)))
        }
        6 => {
            let v = cursor.read_f32()?;
            Ok(keep.then_some(GgufValue::F32(v)))
        }
        7 => {
            let v = cursor.read_u8()? != 0;
            Ok(keep.then_some(GgufValue::Bool(v)))
        }
        8 => {
            if keep {
                let s = cursor.read_string()?;
                Ok(Some(GgufValue::String(s)))
            } else {
                cursor.skip_string()?;
                Ok(None)
            }
        }
        9 => {
            let elem_type = cursor.read_u32()?;
            let len = cursor.read_u64()?;
            if keep && len <= 4096 && is_unsigned_int_type(elem_type) {
                let mut nums = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    let n = match elem_type {
                        0 => cursor.read_u8()? as u64,
                        2 => cursor.read_u16()? as u64,
                        4 => cursor.read_u32()? as u64,
                        10 => cursor.read_u64()?,
                        _ => unreachable!(),
                    };
                    nums.push(n);
                }
                Ok(Some(GgufValue::NumericArray(nums)))
            } else {
                skip_array_elements(cursor, elem_type, len)?;
                Ok(keep.then_some(GgufValue::SkippedArray { elem_type, len }))
            }
        }
        10 => {
            let v = cursor.read_u64()?;
            Ok(keep.then_some(GgufValue::U64(v)))
        }
        11 => {
            let v = cursor.read_i64()?;
            Ok(keep.then_some(GgufValue::I64(v)))
        }
        12 => {
            let v = cursor.read_f64()?;
            Ok(keep.then_some(GgufValue::F64(v)))
        }
        other => Err(GgufError::UnknownValueType(other)),
    }
}

fn is_unsigned_int_type(t: u32) -> bool {
    matches!(t, 0 | 2 | 4 | 10)
}

fn fixed_scalar_size(elem_type: u32) -> Option<usize> {
    match elem_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_array_elements(cursor: &mut Cursor<'_>, elem_type: u32, len: u64) -> Result<(), GgufError> {
    if let Some(elem_size) = fixed_scalar_size(elem_type) {
        let total = len
            .checked_mul(elem_size as u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(GgufError::NeedMoreBytes)?;
        cursor.skip(total)?;
        return Ok(());
    }
    if elem_type == 8 {
        for _ in 0..len {
            cursor.skip_string()?;
        }
        return Ok(());
    }
    if elem_type == 9 {
        for _ in 0..len {
            let nested_type = cursor.read_u32()?;
            let nested_len = cursor.read_u64()?;
            skip_array_elements(cursor, nested_type, nested_len)?;
        }
        return Ok(());
    }
    Err(GgufError::UnknownValueType(elem_type))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        if self.remaining() < N {
            return Err(GgufError::NeedMoreBytes);
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn skip(&mut self, n: usize) -> Result<(), GgufError> {
        if self.remaining() < n {
            return Err(GgufError::NeedMoreBytes);
        }
        self.pos += n;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_exact::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| GgufError::NeedMoreBytes)?;
        if self.remaining() < len {
            return Err(GgufError::NeedMoreBytes);
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        std::str::from_utf8(slice)
            .map(|s| s.to_string())
            .map_err(|_| GgufError::InvalidUtf8)
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| GgufError::NeedMoreBytes)?;
        self.skip(len)
    }
}

/// Parses GGUF `general.size_label` values like `"32B"`, `"7.6B"`, `"8x7B"`, `"30B-A3B"`, `"671B-A37B"`.
pub fn parse_size_label(label: &str) -> (Option<f32>, Option<f32>) {
    let upper = label.trim().to_ascii_uppercase();
    // Pattern like "30B-A3B" or "235B-A22B"
    if let Some((left, right)) = upper.split_once("-A") {
        let total = parse_param_token(left);
        let active = parse_param_token(right);
        return (total, active);
    }
    // Pattern like "8x7B"
    if let Some((experts_s, size_s)) = upper.split_once('X') {
        if let (Ok(experts), Some(each)) = (experts_s.parse::<f32>(), parse_param_token(size_s)) {
            return (Some(experts * each), None);
        }
    }
    (parse_param_token(&upper), None)
}

fn parse_param_token(tok: &str) -> Option<f32> {
    let cleaned = tok.trim();
    if let Some(num) = cleaned.strip_suffix('B') {
        num.parse::<f32>().ok()
    } else if let Some(num) = cleaned.strip_suffix('M') {
        num.parse::<f32>().ok().map(|m| m / 1000.0)
    } else {
        None
    }
}

fn estimate_params_b(num_layers: u32, hidden_size: u32, expert_count: Option<u32>) -> f32 {
    let h = hidden_size as f64;
    let l = num_layers as f64;
    let mult = expert_count.unwrap_or(1).max(1) as f64;
    // Rough transformer fallback: ~12 * L * H^2 for dense, scaled for MoE FFN.
    let approx = (4.0 + 8.0 * mult) * l * h * h / 1e9;
    (approx as f32).max(0.1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub prefix: String,
    pub index: u32,
    pub total: u32,
}

/// Detects multi-part GGUF filenames such as `Qwen3-235B-Q4_K_M-00001-of-00003.gguf`.
pub fn parse_shard_info(filename: &str) -> Option<ShardInfo> {
    let stem = filename.strip_suffix(".gguf")?;
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (prefix, index_str) = before_of.rsplit_once('-')?;
    if index_str.len() != 5 || !index_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let index = index_str.parse::<u32>().ok()?;
    let total = total_str.parse::<u32>().ok()?;
    if total == 0 || index == 0 || index > total {
        return None;
    }
    Some(ShardInfo {
        prefix: prefix.to_string(),
        index,
        total,
    })
}

impl ShardInfo {
    pub fn all_filenames(&self) -> Vec<String> {
        (1..=self.total)
            .map(|i| format!("{}-{i:05}-of-{:05}.gguf", self.prefix, self.total))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn build_synthetic_gguf_v3(include_truncated_tokenizer: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&42u64.to_le_bytes()); // tensor_count
        let kv_count: u64 = if include_truncated_tokenizer { 11 } else { 10 };
        buf.extend_from_slice(&kv_count.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "qwen3");
        push_kv_str(&mut buf, "general.name", "Qwen3-30B-A3B");
        push_kv_str(&mut buf, "general.size_label", "30B-A3B");
        push_kv_u32(&mut buf, "qwen3.block_count", 48);
        push_kv_u32(&mut buf, "qwen3.embedding_length", 2048);
        push_kv_u32(&mut buf, "qwen3.attention.head_count", 32);
        push_kv_u32(&mut buf, "qwen3.attention.head_count_kv", 4);
        push_kv_u32(&mut buf, "qwen3.attention.key_length", 128);
        push_kv_u32(&mut buf, "qwen3.context_length", 40960);
        push_kv_u32(&mut buf, "qwen3.expert_count", 128);

        if include_truncated_tokenizer {
            // Simulate a huge tokenizer array that gets truncated by an HTTP Range cap.
            push_str(&mut buf, "tokenizer.ggml.tokens");
            buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
            buf.extend_from_slice(&150_000u64.to_le_bytes()); // 150k strings
            push_str(&mut buf, "<|endoftext|>");
            // Buffer ends here!
        }

        buf
    }

    #[test]
    fn parses_synthetic_gguf_v3_header() {
        let bytes = build_synthetic_gguf_v3(false);
        let header = parse_gguf_header(&bytes).expect("parse gguf v3");
        assert_eq!(header.version, 3);
        assert_eq!(header.tensor_count, 42);
        assert!(header.complete);

        let spec = header.to_architecture_spec(None).expect("to arch spec");
        assert_eq!(spec.architecture_name, "qwen3");
        assert_eq!(spec.num_layers, 48);
        assert_eq!(spec.hidden_size, 2048);
        assert_eq!(spec.num_attention_heads, 32);
        assert_eq!(spec.num_kv_heads, 4);
        assert_eq!(spec.head_dim, 128);
        assert_eq!(spec.max_context_length, 40960);
        assert!(spec.is_moe);
        assert_eq!(spec.expert_count, Some(128));
        assert!((spec.total_params_b - 30.0).abs() < 0.01);
        assert!((spec.active_params_b - 3.0).abs() < 0.01);
    }

    #[test]
    fn tolerates_range_truncation_after_arch_fields() {
        let bytes = build_synthetic_gguf_v3(true);
        let header = parse_gguf_header(&bytes).expect("partial header parse");
        assert!(!header.complete);
        let spec = header.to_architecture_spec(None).expect("arch spec");
        assert_eq!(spec.num_layers, 48);
        assert_eq!(spec.num_kv_heads, 4);
    }

    #[test]
    fn parses_shard_filenames() {
        let info = parse_shard_info("Qwen3-235B-Q4_K_M-00001-of-00003.gguf").expect("shard");
        assert_eq!(info.index, 1);
        assert_eq!(info.total, 3);
        assert_eq!(
            info.all_filenames(),
            vec![
                "Qwen3-235B-Q4_K_M-00001-of-00003.gguf",
                "Qwen3-235B-Q4_K_M-00002-of-00003.gguf",
                "Qwen3-235B-Q4_K_M-00003-of-00003.gguf",
            ]
        );
        assert!(parse_shard_info("Qwen3-32B-Q4_K_M.gguf").is_none());
    }
}
