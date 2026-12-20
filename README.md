# what-llm

A fast, single-binary Rust CLI that inspects your real hardware, measures your actual memory bandwidth, calculates exact GGUF weight + KV-cache footprints, and recommends the best local AI models—complete with copy-pasteable `llama-server`, `ollama`, `vllm`, `whisper-server`, and `sd-cli` launch commands.

---

## Why `what-llm`?

Most local-LLM hardware matchers rely on parameter-count rules of thumb and stale model lists. `what-llm` is built around five principles:

1. **Measured Reality Over Spec-Sheet Fiction:** Runs a ~1-second multi-threaded RAM bandwidth micro-benchmark (exceeding L3 cache) alongside a curated GPU/Apple Silicon bandwidth table, realistic Metal decode efficiency, and proper multi-GPU layer-split / tensor-parallel scaling.
2. **Exact GGUF Architecture Math:** Calculates exact weights + GQA KV-cache bytes (`2 × layers × kv_heads × head_dim × bytes_per_elem × context`) using architecture specs parsed remotely from `.gguf` v2/v3 binary headers—never guessing from parameter labels alone.
3. **Beyond Text LLMs + Simultaneous `--stack` Sizing:** Evaluates **Text**, **Vision**, **Embedding**, **Audio STT (Whisper)**, and **Image Generation (FLUX)** models—including whether an entire multimodal or RAG stack (e.g., `coding+embedding+stt+image`) fits simultaneously in VRAM/RAM.
4. **Actionable Runtime Tuning:** Outputs copy-pasteable commands pre-tuned with context length (`-c`), GPU offload layers (`-ngl`), Flash Attention, automatic KV-cache quantization (`fp16` → `q8_0` → `q4_0` whenever it upgrades a model into `Full GPU`), MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`), and multi-GPU `--tensor-split` / `--tensor-parallel-size`.
5. **Offline-First, Curated Fresh Catalog:** Embeds a tiny Zstd-compressed catalog snapshot (`models.json.zst`) right into the binary via `include_bytes!`, and syncs fresh catalog releases asynchronously via HTTP `ETag` checks against GitHub Releases.

---

## Screenshots

### 1. Live Hardware Probe, Measured RAM Bandwidth & Ready-to-Run Commands
Running `what-llm` on a laptop with an AMD Ryzen 7 7435HS + RTX 4060 Laptop (8 GiB VRAM) measures real sustained RAM bandwidth (`28.5 GB/s` instead of an optimistic 64 GB/s spec guess), separates `Full GPU` from `MoE Offload`, and emits tuned launch commands:

![what-llm live hardware probe and recommendations](assets/cli-default.png)

### 2. Simultaneous Multi-Model Stack (`--stack coding+embedding+stt+image`)
Check whether a local coding LLM + embedding model + Whisper STT + FLUX image generator fit together on your machine, with shared VRAM/RAM budgeting and non-colliding server ports (`8080`, `8081`, `8082`):

![what-llm multi-model stack evaluation](assets/cli-stack.png)

### 3. Multi-GPU Simulation & `vllm` Tensor Parallelism
Simulate target rigs before buying or deploying—here modeling dual RTX 3090s (48 GiB total VRAM) with realistic layer-split vs. tensor-parallel bandwidth scaling and `--tensor-parallel-size 2`:

![what-llm dual RTX 3090 simulation with vLLM](assets/cli-multigpu.png)

### 4. Interactive TUI — Live Models Explorer (`what-llm --tui`)
Explore fitting models interactively with live context length stepping (`[`/`]`), KV-cache toggling (`v`), task/runtime filters (`t`/`r`), VRAM gauge breakdown, OSC 52 clipboard copy (`c`), and print-on-exit (`Enter`):

![what-llm interactive TUI models explorer](assets/tui-models.png)

### 5. Interactive TUI — Live Multi-Model Stack Builder (`Tab`)
Toggle stack roles (`1`–`6` or `Space`) in real time and watch combined VRAM/RAM budgets, verdicts, and launch commands recalculate instantaneously:

![what-llm interactive TUI stack builder](assets/tui-stack.png)

---

## Installation

### Build from Source

Requires Rust (2021 edition) and a C compiler for `zstd-sys`:

```bash
git clone https://github.com/forddyce/what-llm.git
cd what-llm
cargo build --release -p what-llm-cli

# Binary is ready at:
./target/release/what-llm
```

Or install directly onto your `PATH`:

```bash
cargo install --path crates/cli
```

---

## Usage

```bash
# Default: probe host hardware, run ~1s RAM bandwidth benchmark, recommend top models
what-llm

# Launch interactive full-screen TUI (Models Explorer + Stack Builder)
what-llm --tui
what-llm tui --stack coding+embedding+stt+image

# Filter by task, context window, and runtime
what-llm --task coding --context 32768 --runtime llama-cpp
what-llm --modality vision --context 16384

# Evaluate a simultaneous multi-model / RAG stack
what-llm --stack coding+embedding --context 16384
what-llm --stack coding+embedding+stt+image --context 16384

# Simulate other hardware (skips host GPU probe)
what-llm --gpu "Apple M1 Max" --ram 64 --context 16384 --no-bench
what-llm --gpu "RTX 3090" --vram 48 --gpu-count 2 --ram 64 --runtime vllm --no-bench
what-llm --vram 16 --ram 32 --gpu "RTX 4080" --no-bench

# Hardware detection & RAM bandwidth benchmark only
what-llm --hardware-only

# Machine-readable JSON output for scripts or AI agents (instant offline run)
what-llm --json --offline --no-bench

# Force refresh local catalog cache from GitHub Releases
what-llm update
```

### Key CLI Flags

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--task <TASK>` | `coding`, `general`, `reasoning`, `agentic`, `fast-chat`, `vision`, `embedding`, `stt`, `image` | all LLM tasks |
| `--modality <MOD>` | `text`, `vision`, `embedding`, `stt`, `image` | `text` + `vision` |
| `--stack <SLOTS>` | `+`- or `,`-separated simultaneous roles (e.g. `coding+embedding+stt+image`) | none |
| `--context <N>` | Target context length in tokens | `8192` |
| `--kv-cache <TYPE>` | Force `fp16`, `q8_0`, or `q4_0` (omit for automatic VRAM-saving quantization) | auto |
| `--runtime <RT>` | `all`, `llama-cpp`, `ollama`, `vllm` | `all` |
| `--vram`, `--ram`, `--gpu`, `--gpu-count` | Simulate target hardware or override host probes | auto-detected |
| `--no-bench` | Skip the ~1s RAM bandwidth micro-benchmark | `false` |
| `--allow-slow` | Avoid heavily penalizing `< 10 tok/s` candidates | `false` |
| `--all-quants` | Show every fitting quant instead of only the best quant per model | `false` |
| `--tui` | Launch the interactive `ratatui` full-screen terminal UI (also `what-llm tui`) | `false` |
| `--hardware-only` | Display hardware profile & measured bandwidth only | `false` |
| `--json` | Emit structured JSON | `false` |
| `--offline` | Disable remote catalog ETag checks | `false` |

---

## Workspace Architecture

```text
.
├── Cargo.toml                            # Cargo workspace root
├── assets/                               # Terminal screenshots for documentation
├── data/
│   ├── families.toml                     # Curated whitelist of active model families & trusted quantizers
│   ├── models.json.zst                   # Embedded Zstd catalog snapshot (updated by CI)
│   └── manifest.json                     # Catalog SHA-256 & release metadata
├── crates/
│   ├── core/                             # `what-llm-core` (pure library, zero terminal printing)
│   │   └── src/
│   │       ├── catalog.rs                # Schema, Zstd load/save, ETag cache sync
│   │       ├── gguf.rs                   # Zero-dep GGUF v2/v3 binary header parser
│   │       ├── hardware.rs               # Cross-platform CPU, RAM, multi-GPU, Apple Silicon probe
│   │       ├── bench.rs                  # Multi-threaded RAM bandwidth benchmark + GPU lookup table
│   │       ├── fit.rs                    # KV-cache math, auto KV quant, MoE/dense offload, stack sizing
│   │       └── commands.rs               # llama-server, ollama, vllm, whisper-server, sd-cli generator
│   ├── cli/                              # `what-llm` end-user binary
│   │   └── src/
│   │       ├── main.rs
│   │       ├── ui.rs                     # comfy-table CLI & JSON output
│   │       └── tui.rs                    # Interactive ratatui full-screen TUI
│   └── indexer/                          # `what-llm-indexer` CI/maintenance binary
│       └── src/
│           ├── main.rs
│           ├── huggingface.rs            # HF Hub API + HTTP Range GGUF header fetcher
│           ├── benchmarks.rs             # OpenRouter active list + Aider Polyglot ingestion
│           └── seed.rs                   # Curated multimodal seed catalog builder
└── .github/
    └── workflows/
        └── update-catalog.yml            # Daily GitHub Action publishing catalog to GitHub Releases
```

---

## Automated Catalog Indexer & Privacy / Security

The separate `what-llm-indexer` binary refreshes `data/models.json.zst` by querying public Hugging Face Hub endpoints, reading only the first `64 KiB–4 MiB` of each `.gguf` file via HTTP `Range` requests (never downloading multi-GB weights), and merging open-licensed quality signals (OpenRouter Models API + Aider Polyglot Leaderboard):

```bash
# Run locally (optional read-only HF_TOKEN raises rate limits; costs $0)
HF_TOKEN=hf_... cargo run --release -p what-llm-indexer -- \
  --families data/families.toml \
  --output data/models.json.zst \
  --manifest data/manifest.json

# Or rebuild the offline curated seed snapshot
cargo run -p what-llm-indexer -- --seed-only --output data/models.json.zst --manifest data/manifest.json
```

**How Catalog Reliability Is Enforced:**
1. **Curated Whitelist (`data/families.toml`):** Only repos from trusted quantizer namespaces (`unsloth`, `bartowski`, `ggml-org`, official lab orgs) matching active model families are indexed—random or broken uploads are ignored.
2. **Binary Header Truth (Not README Scraping):** Rather than trusting model cards or HF tags, `what-llm-indexer` sums exact shard byte sizes from the repo tree and parses the real GGUF v2/v3 binary header (`block_count`, `attention.head_count_kv`, `context_length`, `expert_count`) via HTTP `Range` requests.
3. **Upload Sanity Guards:** Auxiliary files (`mmproj`, `imatrix`, `draft`, `mtp`) and tiny outlier files (`< 20%` of the largest quant) are filtered out, and parameter counts are cross-checked against actual GGUF byte sizes.
4. **CI Verification Gate:** Before publishing to GitHub Releases (`catalog-latest`), `update-catalog.yml` runs `cargo test --workspace` and smoke-tests `what-llm` against the freshly built `models.json.zst`—a broken run never overwrites the previous good release.
5. **Atomic Client Sync:** `what-llm` validates downloaded Zstd/JSON payloads before atomically replacing `~/.cache/what-llm/models.json.zst`, using `ETag` (`304 Not Modified`) with instant offline fallback to the embedded snapshot.

**Token Safety:** The end-user `what-llm` CLI binary never reads `HF_TOKEN`, never embeds `.env` at compile time, and never scrapes Hugging Face directly. `HF_TOKEN` is used strictly at runtime by `what-llm-indexer` (or as a GitHub Actions repository secret for `update-catalog.yml`), and generated `models.json.zst` artifacts contain only public model metadata.

---

## Development & Verification

```bash
cargo test --workspace
cargo clippy --workspace -- -D warnings
```

---

## Roadmap

- [x] Phase 1: Core GGUF v2/v3 header parser, exact KV-cache math, MoE/dense fit engine, unit tests
- [x] Phase 2: Cross-platform hardware probing + multi-threaded RAM bandwidth micro-benchmark
- [x] Phase 3: Offline-first CLI, multi-model `--stack` mode, `llama-server` / `ollama` / `vllm` command generation, ETag cache sync
- [x] Phase 4: Automated Hugging Face Range-header catalog indexer + GitHub Actions release pipeline
- [x] Phase 5: Interactive `ratatui` TUI mode with live context/KV/stack builder and OSC 52 copy

## Disclaimer

This is an independent open-source project and is not affiliated with, endorsed by, sponsored by, or maintained by Anthropic or other AI companies. Any AI agents are referenced only to describe the tools this project supports.

This project has no affiliated cryptocurrency, token, or paid sponsorship program. Anything claiming otherwise is unauthorized and should be treated as a scam. The only way to support the project is by contributing on GitHub.

## License

MIT
