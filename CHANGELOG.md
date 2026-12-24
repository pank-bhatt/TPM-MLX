# Changelog

All notable changes to **TPM-MLX** are documented in this file.

---

## [Unreleased] - 2026-12-24

### 🎬 Native LTX-2.5 / LTX-2.3 Video + Synchronized Audio Engine
- **In-Process `ltx-pipelines-mlx` Integration (`ltx2_pipeline.py`, `engine_video.py`, `pyproject.toml`):** Added `[video-ltx]` extra (`ltx-core-mlx`, `ltx-pipelines-mlx` v0.19.0) running natively under `mlx 0.32.4` with automatic local pack discovery (`TPM_LTX_MODEL_DIR`, `TPM_EXTRA_MODELS_DIRS`), block streaming (`low_ram=True`), and `1080p` (`1920×1024`) / `portrait_1080p` presets.
- **Untiled `1080p` Diffusion + Auto-Tiled VAE Decode:** Kept modality attention tiling (`tile_spatial`, `tile_frames`) strictly opt-in to eliminate quadrant duplication and temporal splits — `1920×1024` 3s @ 24fps with native audio runs in `14m 34s` at `15.11 GB` peak Metal (`0` swaps).
- **Causal Latent Continuation (`LTX2Pipeline.extend()`):** Wraps `ExtendDistilledPipeline` (25-frame / `1.04s` causal video+audio latent carry) and auto-chains `>121`-frame requests into seamless `7s` and `10s` `720p` clips (`29.48 GB` peak Metal, `0` swaps).
- **AI Video Director LTX-2.5 Support (`director_video.py`, `schemas/video.py`):** Added `skip_anchor` (direct T2V) and `native_audio` flags, bumped `num_frames` max to `481` (`20s @ 24fps`), and tuned RAM admission estimates (`18.0 GB` for LTX-2.3/2.5 Q4).
- **Multi-Model Video Benchmark Showcase (`benchmarks/video/README.md`, `README.md`, `benchmarks/test_ltx25.py`):** Added side-by-side benchmarks and MP4/GIF examples across `LTX-2.5`, `LTX-2.3`, `Wan2.2-14B`, and `Wan2.2-TI2V-5B`, plus unit tests (`66 passed, 1 skipped`).

---

## [0.7.0] - 2026-12-21

### 🎬 Native Video Engine, Wan2.2-14B Dual-Model MoE & AI Video Director v2
- **Wan2.2-14B Dual-Model Pipeline (`src/tpm_mlx/diffusion_video/wan22_pipeline.py`):** Native MLX sequential execution across high-noise and low-noise 14B MoE experts with explicit memory barriers (`0.01–0.02 GB` active between stages), offline `common/tokenizer.json` loading, resolution-aware flow-matching `shift` (`5.0` for `<=480p`, `12.0` for `720p+`), and mask-blended I2V conditioning.
- **3-Part Peak RAM Optimization (−46.5%):**
  - Native `bf16` UMT5-XXL text encoder (keeping `T5Attention` softmax in `float32`) — Phase 1 dropped from `34.09 GB` / `8.04s` to **`11.96 GB` / `4.86–5.04s`**.
  - Low-memory `load_wan_model()` releasing raw safetensors dicts before `mx.eval` and running chunked LoRA merging (`40` modules/chunk) — Stage 2A/2B dropped from `38.53 GB` to **`31.60–31.73 GB`**.
  - Explicit `256px / 24f` spatial-temporal tiled VAE decoding (`float32` weights preserved, zero tiling seams) — overall peak dropped from **`59.32 GB` → `31.73 GB`** with slightly faster total wall time (`~309–314s` for 52 frames @ `640×368`).
- **`preset="fast"` Dynamic `bf16` LoRA Merge:** Automatically resolves and attaches the LightX2V 4-step rank-64 LoRA pair (`CFG=1.0`, `shift=5.0`, `steps=4`) via portable `resolve_lightx2v_lora_pair()` (`TPM_LIGHTX2V_LORA_DIR`, `TPM_EXTRA_MODELS_DIRS`, or HF cache) with no hardcoded local paths.
- **Multi-Engine Dispatch & LTX-2 Wrapper (`engine_video.py`, `ltx2_pipeline.py`):** Supports Wan2.2-14B, Wan2.1/Phantom-Wan, FastFrames-S, and LTX-2 wrapper routing; added `video` optional dependency extra (`mlx-video`, `imageio`, `imageio-ffmpeg`, `ftfy`).
- **AI Video Director v2 (`director_video.py`, `schemas/video.py`):** Added multi-shot chaining (`POST /v1/video/director/chain`), `ffmpeg xfade` stitching + transition preview (`POST /v1/video/director/preview_transition`), `continuity_with_previous` gating, `master_metrics.peak_memory_gb` rollup, `dramatic_split` & `volumetric_rim` lighting presets, warnings on unknown cinematography keys, style-first `compose_chained_shot_prompt()`, selective `characters` cast-sheet injection, and per-shot `anchor_image_url` override.
- **Web Playground Controls:** Added Speed / Quality Preset selector (`Fast 4-Step` default) in `playground.html`, `api.js`, and `app.js`.

### 🎙️ Native Audio Subsystem (STT / TTS / Multimodal Audio)
- **OpenAI-Compatible Audio Endpoints (`routes/audio.py`, `audio_engine.py`, `schemas/audio.py`):** Added `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech` (`wav`/`mp3`/`pcm`/`flac`/`opus`), `/v1/audio/models/load`, and `/v1/audio/models/unload` powered by `mlx-audio` (`[audio]` extra).
- **Whisper STT & Chatterbox/Kokoro TTS:** Automatic fallback to OpenAI `WhisperProcessor` for legacy MLX Whisper repos, explicit 16 kHz reference-audio conversion, and async decoding with upload size guards.
- **Multimodal Audio Chat & Coexistence Policy:** Extended `vlm.py`, `engine.py`, `routes/chat.py`, and `state.py` so STT/TTS coexist with LLMs/embeddings and evict cleanly on Image/3D/Video loads or idle timeout. Added `--stt-model` and `--tts-model` CLI flags.

### 🏷️ Daemon Process Naming, Monitoring & External Model Discovery
- **Process Titles (`setproctitle` + `pthread_setname_np`):** Live titles formatted as `tpm-mlx:{port} [loaded_models]` updated dynamically on load/unload.
- **Monitoring CLI & API:** Added `tpm ps` in `cli.py` and `GET /v1/status` in `routes/models.py`.
- **Opt-In Extra Model Directories:** Added `TPM_EXTRA_MODELS_DIRS` scanning with `source` and `local_path` metadata exposed via `GET /v1/models`.

### 🧪 Testing & Hygiene
- Added `.gitignore` coverage for `src/tpm_mlx/static/audio/**`.
- Added unit/integration test suites (`test_audio.py`, `test_daemon_process_naming.py`, `test_video_engine.py`, `test_wan22_pipeline.py`, `test_video_upgrades.py`, `test_video_director.py`), mocked `DIRECTOR_PIPELINE` endpoints so bare `pytest` completes fast offline, and added `scripts/run_benchmarks.sh`.

---

## [0.6.0] - 2026-10-31

### 🧊 Hunyuan3D-2.1 Native Apple Silicon 3D Generation Subsystem
- **Stage 1 Flow-Matching Geometry Engine (`Hunyuan3DShapePipeline`):** Integrated native MLX implementation of Tencent Hunyuan3D-2.1 (`dgrauet/hunyuan3d-2.1-mlx` weights) featuring 8-step consistency-distilled Shape DiT (`1.1B-turbo`), DINOv2 vision encoder, and ShapeVAE decoder.
- **Hierarchical Octree SDF Decoding (>85% Attention Reduction):** Implemented coarse-to-fine multi-resolution volumetric grid querying (`64³ → 128³ → 256³`) with near-surface 6-neighbor sign change masking and 3D dilation, pruning empty air and query evaluations by over 85%.
- **Zero-Sync Flow Matching Denoising Loop:** Denoising updates executed asynchronously with `mx.async_eval` across all 8 consistency steps with zero CPU-GPU sync stalls, synchronizing only prior to marching cubes mesh extraction.
- **Fast Mesh Decimation & glTF / USDZ Export:** Cleaned floating artifacts, performed automatic quadric decimation to target polygon count (default 40,000 faces), applied neutral studio clay PBR material, and exported watertight `.glb` / `.usdz` meshes.
- **Stage 2 Multi-View Generative PBR Paint & Fast Direct UV Bake:** Implemented both generative 6-view multi-view PBR diffusion painting (`Hunyuan3DPaintPipelineMLX`) and ultra-fast direct orthographic UV baking (`bake_mesh_uv_texture()`, 3–5s, 0 extra VRAM), selectable via a Texture Generation Mode dropdown.
- **Strict Sequential Chaining & Peak RAM Optimizations:** Decoupled Text → 2D Reference (`Qwen-Image-2.1`) → 3D Shape synthesis so 2D and 3D pipelines never co-exist in memory, eliminating concurrent 37+ GB peak RAM spikes. Added periodic `mx.clear_cache()` and intermediate tensor flushes across DiT, VAE, and decimation phases.
- **Mutual Unified Memory Eviction:** Extended `tpm_mlx.state` with `unload_3d_engine()`. Loading the 3D pipeline automatically evicts text LLMs, diffusion image models, and embedding engines to provide maximum Unified Memory headroom on Apple Silicon.
- **REST API Endpoint (`POST /v1/3d/generations`):** Exposed high-throughput 3D mesh synthesis endpoint accepting image paths, data URIs, or text prompts (with zero-copy Text → 2D → 3D chaining), supporting both synchronous and asynchronous task polling (`/v1/3d/tasks/{task_id}`).
- **CLI Subcommand (`tpm generate-3d`):** Added command-line utility for one-command 3D mesh generation (`tpm generate-3d --image input.png -o output.glb`).
- **Web Studio 3D Lightbox & One-Click 2D-to-3D Chaining:** Integrated Google `<model-viewer>` in the Web Playground with camera orbit controls, AR QuickLook support, and a `🧊 Convert to 3D` action button on every generated 2D image card.
- **Robust Background Removal:** Pinned `onnxruntime>=1.20.0` and added defensive `BaseException`/`SystemExit` catch blocks in `preprocessor.py` for reliable alpha foreground isolation.

### 🛡️ Safe Idle Eviction Watchdog & Active Inference Guards
- **In-Flight Reference Counter (`busy_counts`):** Added `@contextmanager active_inference(modality)` to track active compute jobs across Text, Image, 3D, and Embedding pipelines. The idle timeout countdown only begins *after* inference finishes.
- **Safe Background Watchdog (`_idle_eviction_watchdog`):** Periodically inspects idle engines in the server lifespan, checks timeouts (default: 5m for 3D/Image, 15m for Text), and safely evicts models to `mlx_executor` inside thread-safe loading locks.
- **Explicit Eject API & Web Playground Control:** Added `POST /v1/unload` (with 409 Conflict safety guard when busy) and a `🧹 Free RAM` button in the sidebar to release Unified Memory instantly on demand.
- **Permanent Placeholder Lock:** Guaranteed the chat input placeholder is permanently locked to `"Ask anything"` across all screens, sessions, and modal switches.

---

## [0.5.0] - 2026-10-13

### 🎨 Qwen-Image 2.1 (Turbo 8-Step & Base 40-Step) Integration
- **Native Qwen-Image 2.1 Support (`MLXImageEngine`):** Integrated both `OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit` (custom 8-step `qwen_turbo` non-uniform sigma scheduler with `use_terminal=False`) and `mlx-community/Qwen-Image-2.1-MLX-4bit` (40-step linear flow-matching pipeline).
- **Transparent `format: mlx` Safetensors Weight Adapter:** Added automatic in-memory key remapping, modulation/timestep dequantization, and 3D patch projection transposition so `mlx-community` Qwen-Image-2.1 checkpoints load natively into `QwenImage21Edit`.
- **Unified Text-to-Image & Instruction Editing Pipeline:** Powered by Qwen3-VL 8B multimodal conditioning with prefix KV caching (`use_kv_cache=True`), running in **9.43 GB** unified memory for generation and **10.26 GB** for `1024×1024` instruction editing (`4.7×` speedup with Turbo).
- **Interactive Denoising Steps Slider & Local Cache Filtering:** Added a dynamic steps slider in the Web Playground (auto-defaulting to `8` for Qwen Turbo, `40` for Qwen Base, and `4` for FLUX/Z-Image/Bonsai) and ensured `/v1/models` exclusively lists locally downloaded checkpoints.

### 🧬 OpenAI-Compatible `/v1/embeddings` Endpoint (EmbeddingGemma 2)
- **Sovereign Embedding Engine (`MLXEmbeddingEngine`):** Added `POST /v1/embeddings` powered by `mlx-community/embeddinggemma-2-4bit` (4-bit Gemma 4 architecture) with Matryoshka Representation Learning (MRL) dimension truncation (`dimensions`) and unit L2 re-normalization.

### ♻️ Mutual Unified Memory Eviction & Live Active Memory Telemetry
- **Automatic Cross-Engine Eviction:** Switching between LLM/VLM text models and Diffusion image models automatically evicts the inactive engine (`unload_text_engine()`, `unload_image_engine()`, `unload_embedding_engine()`) and flushes Metal GPU caches (`mx.clear_cache()`, `mx.reset_peak_memory()`).
- **Real-Time Active Memory Reporting:** Added `get_active_memory_gb()` (`mx.get_active_memory()`) across `/v1/models` and Playground metric badges to reflect live allocated unified memory.

### ⚡ Dynamic MTP Auto-Pairing, Gemma 4 QAT Fix & VLM Local Path Resolution
- **Dynamic MTP Companion Auto-Pairing:** Automatically discovers and pairs matching MTP heads and assistant drafters for Qwen 3.x and Gemma 4 models, with cross-family mismatch guards and resilient background model loading.
- **Gemma 4 QAT Assistant Dequantization Fix:** Resolved quantized weight loading for official Gemma 4 QAT assistant drafters.
- **VLM Local Disk Image Resolution:** Resolves `/images/` and `/images/uploads/` references directly from disk during multimodal `/v1/chat/completions` requests to prevent loopback HTTP deadlocks, while preserving `tool_calls` and `tool_call_id` metadata.

### 🏗️ Clean Modular Architecture & Unified Benchmark Suite
- **Layered Backend & Modular ES Frontend:** Decoupled FastAPI server into `routes/`, `schemas/`, `state.py`, `director.py`, and `cache.py`, and split the Web Playground into modular ES modules and CSS with persistent multi-session chat history and responsive mobile navigation.
- **Consolidated Benchmark Hub (`benchmarks/`):** Organized all benchmarks into [`benchmarks/text/`](benchmarks/text/README.md) (13-model LLM/MTP matrix) and [`benchmarks/image/`](benchmarks/image/README.md) (24-run, 6-model text-to-image matrix + 3-model `1024×1024` instruction editing showdown), backed by **34/34 passing unit and architecture tests**.

---

## [0.4.0] - 2026-09-18

### 🌲 Native Support for Ternary Bonsai 2 27B (`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`)
- **Fast Walsh-Hadamard Transform (`fwht`) Runtime:** Vectorized Hadamard activation transform (`fwht`) powered by native Apple Silicon Metal `mx.hadamard_transform`.
- **Hardware-Accelerated `Packed` Layers:** Dynamically unpacks and executes 402 Hadamard-rotated 2-bit affine ternary layers ($\{-s, 0, +s\}$) via `mx.quantized_matmul`.
- **Multimodal & Reasoning Capabilities:** Full support for streaming generation, reasoning tokens (`<think>` blocks), and visual reasoning (Qwen3VL processor) at **20.8 TPS** in **~8.6 GB VRAM**.
- **Model Categorization Safeguards:** Correctly categorizes Bonsai 2 27B as a multimodal LLM in `get_cached_models()`, preventing confusion with diffusion image models.

### ⚡ Direct Mode & Configurable AI Visual Director
- **Zero-Distillation Direct Mode (`auto_expand: false`):** Bypasses text LLM distillation entirely for raw prompt generation, dropping distillation latency from ~4.6s to `< 0.1s` and speeding up 512×512 generation by **25.6%**.
- **Playground UI Toggle:** Added interactive `🪄 AI Visual Director` toggle switch in the Web Playground with dynamic status descriptions.
- **Lean Server Default:** Switched default server text companion to `mlx-community/gemma-4-e2b-it-4bit` + MTP assistant drafter, dropping text VRAM footprint by **47%** (to 2.8 GB at 132.6 TPS).
- **Pure Image Mode (`--no-llm`):** Added CLI `--no-llm` flag and dynamic `POST /v1/load_model {"model": "none"}` memory purging to reclaim text memory on demand.

### 🎨 Z-Image Turbo & FLUX.2 Empirical Telemetry
- **Z-Image Turbo Integration:** Official support for `justintime47/Z-Image-Turbo-MLX-Serve-8bit` offering high-fidelity 8-bit generation in ~14–16s.
- **Isolated Memory Tracking:** Integrated `mx.reset_peak_memory()` before generation to report precise isolated run memory instead of cumulative process lifetime memory.
- **Dynamic Model-Aware Playground:** UI dynamically adapts to active model capabilities (e.g. `✏️ Modify Image` active for FLUX and disabled for non-editing models, inline button feedback for `Copy Link`).

### 🔒 Security Hardening & Pre-Publish Code Quality
- **Bug Fixes:** Resolved 4 critical issues (unbound `mx` NameError, `Sequence` typing import, eager eval on `text_encoder_2`, memory leak on image model unload).
- **Path Traversal Protection:** Hardened input image path resolution against directory traversal.
- **Automated Verification:** Added unit test suite for image engine, uploads, edits, and Fast Walsh-Hadamard numerical invertibility (19/19 tests passing).

---

## [0.3.0] - 2026-09-08

### 🎨 Native Apple Silicon Image Generation & Editing Engine
- **Dedicated Diffusion Engine (`MLXImageEngine`):** High-performance text-to-image and image-to-image editing powered natively by Apple Silicon MLX flow-matching kernels.
- **FLUX.2 & Bonsai Support:** First-class support for `mlx-community/flux2-klein-9b-4bit`, `flux2-klein-4b`, and 2-bit ternary `prism-ml/bonsai-image-ternary-4B-mlx-2bit`.
- **OpenAI-Compatible Endpoints:** Added `/v1/images/generations` and instruction-based `/v1/images/edits` endpoints with real-time telemetry (generation time, VRAM peak, seed, step latency).
- **Intelligent Prompt Distillation:** Conversational `/image` prompts automatically distill complex visual directives into optimized diffusion prompts using local LLM reasoning.
- **Canvas Resolution & Aspect Ratio Selector:** Web playground sidebar dropdown supporting `1024x1024` (Native Studio HD default), `16:9` (1024x576), `9:16` (576x1024), `4:3` (1024x768), `3:4` (768x1024), and draft `512x512`, alongside smart prompt tag extraction.
- **Robustness & Pipe Hardening:** Integrated `SafeStream` to prevent background task crashes on disconnected stdout/stderr pipes, and auto-retry logic for model loading.
- **UI Reasoning Toggle Fix:** Resolved DOM double-toggle conflict with dedicated state badge indicators (`[ON]` / `[OFF]`).

---

## [0.2.0] - 2026-08-28

### 🚀 Multi-Token Prediction (MTP) Self-Speculation Engine
- **Native Transformer Trunk MTP Support:** Implemented direct sequential Multi-Token Prediction execution for models with native MTP heads (Qwen 3.x, Xiaomi MiMo, DeepSeek-V3).
- **True Trunk Hidden State Routing:** Added `_model_forward()` extraction that feeds the true backbone hidden state into the MTP head, raising token acceptance rates to **62%** and boosting throughput on **Qwen 3.8-27B to 25.46 TPS (+61% speedup)**.
- **Hybrid Linear/Attention Cache Rollback:** Added stateful recurrent snapshotting (`_snapshot_recurrent`) and prefix token replay for hybrid attention architectures (`ArraysCache`).
- **Dynamic Weight Remapping & QuantizedLinear Support:** Automatically extracts, remaps, and un-flattens weights from standalone MTP checkpoints (e.g. `mlx-community/Qwen3.8-27B-MTP-4bit`) with automatic affine 4-bit `QuantizedLinear` conversion.

### 🔀 Zero-Config Dual-Backend Auto-Routing (`mlx-lm` + `mlx-vlm`)
- **Automatic Model Type Detection:** At load time, `MLXEngine` inspects model architecture metadata to automatically route:
  - **Pure Text LLMs** (Qwen, LLaMA, DeepSeek, Mistral) $\to$ **`mlx-lm`** with native trunk MTP heads and pre-allocated KV caches.
  - **Multimodal & Gemma 4 Models** $\to$ **`mlx-vlm`** with official Gemma MTP drafters and vision pipeline.
- **Gemma 4 MTP Drafter Integration:** Seamlessly attaches official assistant checkpoints (e.g. `gemma-4-E4B-it-assistant-bf16`, `E2B-assistant`), reaching **132.6 TPS** on Gemma 4 E2B and **77.0 TPS** on Gemma 4 E4B.

### 🖼️ OpenAI-Compatible Multimodal Vision Support
- **Multimodal `/v1/chat/completions`:** Supports OpenAI-format image payloads (base64 `data:image/...` and HTTP URLs) alongside text prompts.
- **Backend & Telemetry Reporting:** Added `backend: "llm" | "vlm"`, `speculation_mode: "mtp" | "draft" | "none"`, and `has_mtp: true | false` to `/v1/models` and `/v1/load_model`.

### 📊 Full 13-Model Hardware Benchmark Matrix
- Added automated reproducibility script `benchmarks/text/run_full_matrix.py` and published comprehensive Apple Silicon benchmark report in [`benchmarks/text/README.md`](benchmarks/text/README.md) across 13 model configurations.
- 100% test pass rate across all unit tests in `benchmarks/test_engine.py` and `benchmarks/test_mtp.py`.

---

## [0.1.0] - 2026-08-25

### Initial Release
- **Pre-allocated Static KV Cache (`PreAllocatedKVCache`):** Pre-allocated contiguous memory buffers avoiding dynamic fragmentation.
- **Zero CPU-GPU Sync Autoregressive Loop:** Concurrent GPU evaluation using `mx.eval(token, cache)`.
- **Live Reasoning Tag Parser:** Streaming state-machine normalizer for `<think>...</think>` and `<|channel>thought...<channel|>`.
- **FastAPI OpenAI-Compatible Server & Web Playground:** Interactive browser interface on port 2505.
