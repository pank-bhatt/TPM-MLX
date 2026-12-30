# TPM-MLX: Optimized Apple Silicon Inference Engine

![TPM-MLX vs Ollama Benchmarks](benchmarks/text/tpm_mlx_vs_ollama_benchmarks.png)

**TPM-MLX (`tpm`)** is a zero-bloat, high-performance local inference engine designed specifically for Apple Silicon hardware. Powered by Apple’s native `mlx`, `mlx-lm`, `mlx-vlm`, `mlx-audio`, and `mlx-video` Metal kernels, it achieves state-of-the-art throughput across **Text, Vision, Flow Matching Image Diffusion, Video Generation, Audio (STT/TTS), 3D Mesh Synthesis, and Embeddings** by combining:
- **Native Multi-Token Prediction (MTP) Self-Speculation** (up to **1.61× speedup** on 27B models).
- **Zero-Config Dual-Backend Auto-Routing** (`mlx-lm` for pure LLMs + `mlx-vlm` for multimodal VLMs & Gemma 4).
- **Pre-Allocated Static Key-Value (KV) Caching** (`PreAllocatedKVCache`) to eliminate GPU memory fragmentation.
- **Live Streaming Reasoning Tag Normalizer** (`<think>` and `<|channel>thought`).
- **Native Flow-Matching 2D Diffusion Engine** (**FLUX.2 Klein**, **Z-Image Turbo**, **Qwen-Image 2.1**, **Bonsai 4B**).
- **Low-Memory Video Generation, Image-to-Video Remix & Creative VLM Director** (**LTX-2.5 / LTX-2.3 Distilled Q4** up to **1080p** & **10s** causal continuation with **native synchronized audio**, **Wan2.2-14B Dual-Model MoE** with dynamic 4-step LightX2V LoRAs, **Wan2.1/Phantom**, **FastFrames-S**, `POST /v1/video/remix` with smart `"auto"` mode, auto-loaded VLM Director, `/plan`, `/storyboard`, multi-shot chaining & `ffmpeg xfade` transitions).
- **Native Audio Subsystem (STT / TTS / Multimodal Audio)** (**Whisper**, **Chatterbox**, **Kokoro**, and multimodal audio chat via `mlx-audio` / `mlx-vlm`).
- **Native 3D Gaussian Splat & Mesh Synthesis Subsystem** (**Apple FLiTo** 1-step 3DGS `.spz`/`.ply` + FlexiCubes `.glb` SDF meshes with on-demand SparkJS WebGL viewer, alongside **Hunyuan3D 2.1** Fast UV Bake & Multi-View PBR Paint).
- **Daemon Process Naming & Safe Dynamic Memory Lifecycle** (`tpm ps`, `GET /v1/status`, idle eviction watchdog, and explicit `POST /v1/unload`).
- **OpenAI-Compatible REST API + Local Embeddings + Interactive Glassmorphic Web Playground** on port `2505`.

---

## ✨ What's New

### 1. 🧊 Native Apple FLiTo 1-Step Image-to-3D (MLX)
* **Direct Apple Silicon MLX Port (`apple/FLiTo`):** Runs DINOv2 RGBA conditioning, 1-step iMeanFlow DiT, fine-tuned voxel decoder (`lito_new_ft_voxel.ckpt`), 3D Gaussian decoder (`.spz` / `.ply`), and cropped FlexiCubes vertex-colored SDF mesh decoder (`.glb`) in **~11–30s** and **~6–10 GB peak Metal RAM**.
* **GPU-Safe SparkJS WebGL Viewer:** Inline chat cards render **on-demand** (zero idle 60 fps spin), pause automatically when off-screen (`IntersectionObserver`), in background tabs, or during MLX inference (`withSplatPause`), and auto-rotate only inside the Fullscreen 3D lightbox.
* **Pseudo-RGBA & Uniform-Backdrop Cutout Fix:** Detects opaque noisy alpha channels (such as `mflux`/`Qwen-Image` RGBA outputs with alpha `172..255`) and falls back to border flood-fill segmentation on solid backdrops (e.g., space black `#000000` or studio white `#FFFFFF`) so objects stay cleanly isolated.
* **License Note:** Adapted FLiTo inference code retains Apple's copyright header; `apple/FLiTo` model weights are licensed under **`apple-amlr`** (non-commercial research).

![Apple FLiTo Planet Earth — SDF Mesh & 3D Gaussian Splats](benchmarks/3d/flito_earth_fixed_views.png)

### 2. 🎬 Image-to-Video Remix & Creative VLM Video Director
* **Image-to-Video Remix (`POST /v1/video/remix`):** Supports JSON and multipart image uploads with **`auto`** (smart mode: auto-selects `edit_then_animate` for backdrop/setting changes or `animate` for pure motion), **`animate`** (frame-0 locked, fastest), **`guide`** (soft LTX keyframe guidance), and **`edit_then_animate`** (Stage 1 image edit + Stage 2 animation), plus a synced inline selector in the chat composer.
* **Auto-Loaded VLM Director & `"auto"` Cinematography:** When no text/VLM engine is resident, Stage 0 automatically loads `TPM_DIRECTOR_MODEL` or `TPM_STANDBY_MODEL` (e.g., `gemma-4-e4b-it-4bit`), grounds direction in the reference image with vision, picks shot scale/angle/camera motion/lighting automatically when set to **`Auto (Director's Choice)`**, and evicts cleanly before Stage 1/2.
* **Interactive Planning & Catalog Fixes:** Added `/v1/video/director/plan` and `/v1/video/director/storyboard`, `TPM_LTX_MODEL_DIR` flat-directory discovery in `GET /v1/models`, and accurate video model/peak-Metal telemetry (`LTX-2.5 (MLX)`, real peak GB).

### 3. 🎨 Qwen-Image-2.1-Turbo Unshifted Sigma Fix
* Switched `OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit` to `mflux`'s native `ModelConfig.qwen_image_21_turbo()` and raw unshifted 8-step sigma nodes `[1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]`, eliminating double-shifted burlap/weave grain artifacts at identical generation speed.
* Also added `reclaim_metal_memory()` cleanup on image generation errors and accurate `img:`/`vid:`/`3d:`/`llm:` process-title modality tags.

![Qwen-Image-2.1-Turbo Double-Shift Grain Fix Comparison](benchmarks/image/images/qwen21_turbo_grain_fix_compare.png)

---

## 🚀 Key Features

### 1. ⚡ Native Multi-Token Prediction (MTP) Engine
* **Transformer Trunk Self-Speculation:** Directly executes sequential MTP prediction heads using internal backbone hidden states for **Qwen 3.x, Xiaomi MiMo, and DeepSeek-V3** with negligible overhead.
* **Recurrent Cache Rollback:** Employs stateful recurrent snapshotting (`_snapshot_recurrent`) and prefix token replay for hybrid linear/attention caches (`ArraysCache`), reaching **62% acceptance rate** and **25.5 TPS (1.61× boost)** on Qwen 3.8-27B.
* **Standalone Checkpoint Auto-Remapping:** Automatically detects, un-flattens, and loads standalone quantized MTP checkpoints (e.g. `mlx-community/Qwen3.8-27B-MTP-4bit`) with dynamic 4-bit `QuantizedLinear` layer conversion.

### 2. 🔀 Zero-Config Dual-Backend Auto-Routing (`mlx-lm` + `mlx-vlm`)
* **Zero User Friction:** Automatically inspects `config.json` at model load time and routes:
  * **Pure Text LLMs** (Qwen, LLaMA, DeepSeek, Mistral) $\to$ **`mlx-lm`** + Native Trunk MTP.
  * **Multimodal & Gemma 4 Models** $\to$ **`mlx-vlm`** + Official Gemma MTP Drafters.
* **Gemma 4 MTP Assistant Drafters:** Seamlessly attaches companion drafters, reaching **132.6 TPS** on Gemma 4 E2B and **77.0 TPS** on Gemma 4 E4B.

### 3. 🧠 Pre-allocated Static KV Cache
* Pre-allocates contiguous memory buffers up to the maximum sequence size (default `4096`, configurable up to `32768`) on the first forward pass.
* Eliminates dynamic memory reallocation overhead and OS memory fragmentation during long conversations.

### 4. 🎭 Live Reasoning State Machine Normalizer
* Real-time streaming state-machine parser for `<think>...</think>` and `<|channel>thought...<channel|>` tags.
* Filters reasoning by default (`--no-reasoning`) for immediate answers, or normalizes it for clean rendering in Web UIs and terminal clients.

### 5. 🎨 Native Apple Silicon Image Generation & Editing
* **Flow Matching Diffusion Engine (`MLXImageEngine`):** Native generation on Apple Silicon powered by **FLUX.2 Klein (9B 4-bit / 4B)**, **Z-Image Turbo (8-bit)**, **Qwen-Image 2.1 (Turbo w/ native unshifted 8-step schedule / Base)**, and 2-bit ternary **Bonsai 4B**.
* **OpenAI-Compatible `/v1/images/generations` & `/v1/images/edits`:** Text-to-image and instruction-based image editing with real-time isolated telemetry (`mx.reset_peak_memory()`).
* **Canvas Resolution & Aspect Ratio Selector:** Direct UI presets for `1024x1024` (Native Studio HD), `16:9`, `9:16`, `4:3`, `3:4`, and draft `512x512` with automatic prompt resolution tag extraction.
* **Direct Mode & Configurable AI Visual Director:** Toggle between local prompt distillation (cinematography enrichment) and zero-overhead Direct Mode (`auto_expand: false`, saving ~25% turnaround time).

### 6. 🌲 Native Ternary Bonsai 2 27B Support (`prism_hadamard_qwen35`)
* **Hardware-Accelerated Hadamard Transform:** Native Apple Silicon Metal Fast Walsh-Hadamard Transform (`fwht`) and 2-bit `Packed` quantized layers.
* **27B Intelligence in ~8.6 GB VRAM:** Full 27B-class reasoning, coding, and multimodal vision at **20.8 TPS** on consumer Macs.
* **27B AI Visual Director:** Unlocks pairing a full 27-billion parameter multimodal director with FLUX.2 or Z-Image in under 30 GB total VRAM.

### 7. 🧊 Native Apple Silicon 3D Synthesis (`Apple FLiTo` & `Hunyuan3D 2.1`)
* **Apple FLiTo (1-Step Image-to-3D, MLX):** Fast 1-step iMeanFlow DiT producing **3D Gaussian Splats** (`.spz` / `.ply`) and **FlexiCubes vertex-colored SDF meshes** (`.glb`) in **~11–30s** and **~6–10 GB peak Metal**, with an interactive on-demand **SparkJS WebGL** viewer + `<model-viewer>` switcher in the Web Playground. *(Model weights licensed under `apple-amlr`, non-commercial research.)*
* **Hunyuan3D 2.1 (Text-to-3D & Image-to-3D):** Native MLX port executing Shape DiT + Shape VAE + Marching Cubes to extract watertight `.glb` geometry.
* **Dual-Mode Texture Generation (Hunyuan3D):**
  * **⚡ Fast Preview (Direct UV Bake):** Direct orthographic UV projection and baking in **3–5 seconds** with **0 extra VRAM**, ideal for immediate asset previewing and iterative workflows.
  * **🎨 Multi-View PBR Paint:** 6-view generative diffusion painting with Albedo, Roughness, and Metallic texture maps for production-grade rendering.
* **Interactive Web Canvas:** On-demand SparkJS Gaussian Splat viewer and `<model-viewer>` 3D viewport embedded in the Web Playground (auto-rotate in Fullscreen 3D, auto-paused during MLX inference).
* **Strict Sequential Chaining:** Automatically evicts resident weights between 2D reference generation and 3D conditioning to operate safely within consumer Mac unified memory limits.

### 8. 🛡️ Dynamic Memory Lifecycle & Safe Idle Eviction Watchdog
* **Safe Background Idle Watchdog:** Periodically inspects model activity and automatically unloads idle engines (Text, Image, 3D, Embeddings) from Unified Memory after configurable inactivity timeouts (`--idle-timeout`).
* **Active Inference Locks:** Guaranteed concurrency protection via `@contextmanager active_inference(modality)` to ensure models are never evicted while a job is in-flight.
* **Explicit Memory Ejection API & UI:** Instantly reclaim memory via `POST /v1/unload` or the **🧹 Free RAM** button in the Web Playground.
* **Standby Zero-VRAM Mode (`--standby`):** Start the server with 0 MB active GPU memory; models load lazily on the first incoming request.

### 9. 🎬 Native Video Generation & AI Video Director v2 (`LTX-2.5` & `Wan2.2-14B`)
* **LTX-2.5 / LTX-2.3 Native MLX Engine (`ltx-pipelines-mlx`):** Runs 22B distilled two-stage synthesis with block streaming (`low_ram=True`) and **native synchronized AAC audio** — **`1m 41s` / `10.55 GB`** (`384p 2s`), **`9m 43s` / `29.13 GB`** (`720p 5s`), **`14m 34s` / `15.11 GB`** (untiled **`1080p 3s`**), and seamless **`10s @ 720p`** via causal latent continuation (`LTX2Pipeline.extend()`, `29.48 GB` peak, `0` swaps).
* **Wan2.2-14B Dual-Model MoE Pipeline:** Sequential execution of `high_noise` and `low_noise` 14B experts with explicit Metal memory barriers, native `bf16` UMT5-XXL text encoding (`~11.96 GB`), chunked LoRA merging, and `256px / 24f` tiled VAE decoding (**`31.73 GB` peak RAM** vs `59.32 GB` unoptimized), plus `preset="fast"` LightX2V 4-step rank-64 LoRAs.
* **AI Video Director v2 & Image-to-Video Remix:** Auto-loaded standby VLM Stage 0 direction, `"auto"` Director's Choice cinematography, **`POST /v1/video/remix`** (JSON + multipart with smart `"auto"` / `animate` / `guide` / `edit_then_animate`), interactive **`/v1/video/director/plan`** & **`/storyboard`**, style-first prompt ordering, selective `characters` cast-sheet injection, `skip_anchor` direct T2V & `native_audio` support for LTX-2.5, optional before/after audio orchestration (TTS + Stable Audio 3 SFX), multi-shot chaining (`POST /v1/video/director/chain`), cooperative cancellation, and `ffmpeg xfade` transition previews.

**LTX-2.5 — Alpine Train `1080p` (`1920×1024`, `3s @ 24fps`, Native Audio, `14m 34s`, `15.11 GB` peak Metal)** — [Download MP4](benchmarks/video/ltx25_alpine_1080p_3s.mp4)

![LTX-2.5 Alpine Train 1080p](benchmarks/video/ltx25_alpine_1080p_3s.gif)

**LTX-2.5 — Alpine Train `720p 10s` (`1280×704`, `10s @ 24fps`, Causal `extend()` + Native Audio, `29.48 GB` peak Metal)** — [Download MP4](benchmarks/video/ltx25_alpine_720p_10s.mp4)

![LTX-2.5 Alpine Train 720p 10s](benchmarks/video/ltx25_alpine_720p_10s.gif)

**Wan2.2-14B — Origami Phoenix (`640×368`, `3.25s @ 16fps`, `5m 09s`, `31.72 GB` peak Metal)** — [Download MP4](benchmarks/video/origami_phoenix.mp4)

![Origami Phoenix](benchmarks/video/origami_phoenix.gif)

> See all **4 video models** (`LTX-2.5`, `LTX-2.3`, `Wan2.2-14B`, `Wan2.2-TI2V-5B`), full prompts, duration/1080p benchmarks, and memory breakdowns in **[`benchmarks/video/README.md`](benchmarks/video/README.md)**.

### 10. 🎙️ Native Audio Subsystem (STT / TTS / Multimodal Audio)
* **OpenAI-Compatible Endpoints:** `POST /v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech` (`wav`/`mp3`/`pcm`/`flac`/`opus`), plus `/v1/audio/models/load` and `/unload`.
* **Coexistence Policy:** STT (Whisper) and TTS (Chatterbox/Kokoro) coexist alongside LLMs/embeddings and evict cleanly when Image, 3D, or Video engines load.

### 11. 🔍 Local Dense Embeddings & Daemon Monitoring
* High-throughput local vector embeddings via standard OpenAI-compatible `POST /v1/embeddings` with dynamic batching.
* **Process Naming & Status:** Live OS process titles (`tpm-mlx:{port} [loaded_models]`), `tpm ps` CLI command, and `GET /v1/status`.

---

## 📊 Local Benchmarks (Apple Silicon Metal GPU)

| Model | Architecture | Quant | Speculation Mode | Baseline Speed | TPM-MLX Speed | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen 3.8 27B** | 27B Dense (Hybrid Linear/Attn) | 4-bit | **Native MTP Head** | 15.81 TPS | **25.46 TPS** | **1.61× (+61%)** 🚀 |
| **Gemma 4 E2B** | 2B Dense Edge | 4-bit | **Official MTP Drafter** | 115.54 TPS | **132.60 TPS** | **1.15× (+15%)** 🚀 |
| **Gemma 4 E4B** | 4B Dense Edge | 4-bit | **Official MTP Drafter** | 68.17 TPS | **77.00 TPS** | **1.13× (+13%)** 🚀 |
| **Gemma 4 26B-A4B** | 26B MoE (4B Active) | 4-bit | Native MoE Baseline | 68.59 TPS | **81.12 TPS** | **Fastest (Native MoE)** |
| **Qwen 2.5 1.5B** | 1.5B Dense Edge | 4-bit | Standard Autoregressive | 213.15 TPS | **213.15 TPS** | Instant Edge Inference |
| **Gemma 3 1B IT** | 1B Dense Edge | 4-bit | Standard Autoregressive | 247.88 TPS | **247.88 TPS** | Ultra-Fast Edge |

### 🎨 Verified & Supported Image Generation Models

| Model | Architecture | Quantization | Steps | `512×512` Time | `1024×1024` Time | Peak VRAM | Native Editing | Primary Strength |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FLUX.2 Klein 4B** | Rectified Flow | Unquantized BF16 | `4` | **6.45s** | **27.46s** | 14.12–19.44 GB | ❌ | **Speed Champion:** Fastest generation across resolutions. |
| **Bonsai 4B** | Flow-Matching | 2-bit Ternary | `4` | 9.50s | 30.73s | **8.21–11.33 GB** | ❌ | **Extreme Memory Efficiency:** Lowest baseline footprint. |
| **Z-Image Turbo** | Flow-Matching | 8-bit Affine | `4` | 10.32s | 47.22s | 16.17–25.93 GB | ❌ | **High-Precision Detail:** Crisp typography & geometry. |
| **FLUX.2 Klein 9B** | Rectified Flow | 4-bit Affine | `4` | 14.10s | 57.84s | 11.88–14.57 GB | **✅ Yes** | **Holistic Scene Relighting:** Photorealism & environmental editing. |
| **Qwen-Image 2.1 Turbo** | Qwen3-VL + DiT | 4-bit Affine | `8` | 20.81s | 96.49s | **9.43 GB** | **✅ Yes** | **Fast Multimodal Editor:** Strict pose/identity lock. |
| **Qwen-Image 2.1 Base** | Qwen3-VL + DiT | 4-bit Affine | `40` | 99.92s | 451.56s | **9.43 GB** | **✅ Yes** | **Maximum Micro-Texture:** 40-step linear refinement. |

> [!TIP]
> Browse all benchmark reports in **[`benchmarks/`](benchmarks/README.md)**:
> - **[Text & LLM Speculative Decoding Benchmarks (`benchmarks/text/`)](benchmarks/text/README.md)**
> - **[Image Generation & Editing Benchmarks (`benchmarks/image/`)](benchmarks/image/README.md)**
> - **[Video Generation Benchmarks — LTX-2.5, LTX-2.3, Wan2.2-14B, Wan2.2-5B (`benchmarks/video/`)](benchmarks/video/README.md)**

---

## 🛠️ Installation

### Prerequisites
* macOS (Apple Silicon M1/M2/M3/M4)
* Python >= 3.12
* [uv](https://github.com/astral-sh/uv) (recommended)

### Quick Setup
```bash
git clone https://github.com/pank-bhatt/TPM-MLX.git
cd TPM-MLX
uv pip install -e .

# Optional extras:
uv pip install -e ".[audio]"      # STT/TTS (mlx-audio, soundfile, scipy)
uv pip install -e ".[video]"      # Video generation (mlx-video, imageio, ftfy)
uv pip install -e ".[video-ltx]"  # Native LTX-2.5 / LTX-2.3 video + audio (ltx-2-mlx)
uv pip install -e ".[3d]"         # Hunyuan3D 2.1 mesh & texture synthesis
```

### Optional Environment Variables
* `TPM_EXTRA_MODELS_DIRS` — colon-separated extra local directories to scan for models (e.g. an external SSD holding `ltx-2.5-mlx-q4` or `Wan2.2-Distill-Loras`).
* `TPM_LTX_MODEL_DIR` — explicit local directory override for LTX-2.5 / LTX-2.3 weight packs.
* `TPM_LIGHTX2V_LORA_DIR` — directory containing the LightX2V 4-step rank-64 LoRA pair for `preset="fast"` (also auto-detected under `TPM_EXTRA_MODELS_DIRS` or the HF cache).
* `TPM_MLX_METAL_CACHE_LIMIT_GB` — Metal allocator cache limit (default `4.0` GB).

---

## 💻 CLI Usage

### 1. Launch API Server & Web Playground
```bash
# Standard LLM:
uv run tpm serve --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 2505

# Qwen 3.8 with Native MTP self-speculation:
uv run tpm serve --model mlx-community/Qwen3.8-27B-4bit --draft-model mlx-community/Qwen3.8-27B-MTP-4bit --port 2505

# Gemma 4 with official MTP assistant drafter and 32K KV cache:
uv run tpm serve --model mlx-community/gemma-4-e2b-it-4bit --draft-model mlx-community/gemma-4-E2B-it-assistant-bf16 --max-kv-size 32768 --port 2505

# Standby Mode (Start with 0 MB VRAM, auto-loads upon first request, 5m idle eviction):
uv run tpm serve --model mlx-community/gemma-4-e4b-it-4bit --standby --idle-timeout 300 --port 2505

# Pure Diffusion & 3D Mode (No text LLM, minimal VRAM):
uv run tpm serve --image-model mlx-community/flux2-klein-9b-4bit --no-llm --port 2505
```
Open **`http://localhost:2505`** in your browser for the Web Playground.

### 2. Interactive Terminal Chat
```bash
uv run tpm chat --model mlx-community/Qwen3.8-27B-4bit --draft-model mlx-community/Qwen3.8-27B-MTP-4bit
```
* Use `--reasoning` to display internal thought chains.
* Type `/exit` or `/quit` to close.

### 3. Generate Images via CLI
```bash
# Studio 1024x1024 generation with FLUX.2 Klein 9B:
uv run tpm generate-image --model mlx-community/flux2-klein-9b-4bit --prompt "A serene Japanese zen garden at dawn" --size 1024x1024

# Fast typography & composition with Z-Image-Turbo:
uv run tpm generate-image --model justintime47/Z-Image-Turbo-MLX-Serve-8bit --prompt "A cozy retro bookstore neon sign reading 'MLX CAFE'" --size 512x512
```

### 4. Run Benchmarks
```bash
# Single Model Benchmark:
uv run python benchmarks/text/benchmark.py --model "mlx-community/Qwen3.8-27B-4bit" --draft-model "mlx-community/Qwen3.8-27B-MTP-4bit"

# Full 13-Model Hardware Sanity & Matrix Suite:
uv run python benchmarks/text/run_full_matrix.py
```

---

## 🔌 API Endpoints

### `/v1/chat/completions` (POST)
Supports standard OpenAI payloads, SSE streaming, multimodal image inputs, and custom `"reasoning"` toggling.

```bash
curl -X POST http://localhost:2505/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen3.8-27B-4bit",
    "messages": [{"role": "user", "content": "Explain quantum superposition in 2 sentences."}],
    "stream": false,
    "max_tokens": 256
  }'
```

### `/v1/images/generations` & `/v1/images/edits` (POST)
Text-to-image and instruction-based editing:
```bash
curl -X POST http://localhost:2505/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "justintime47/Z-Image-Turbo-MLX-Serve-8bit",
    "prompt": "A futuristic cyberpunk noodle bar with glowing neon signs",
    "size": "1024x1024",
    "steps": 4
  }'
```

### `/v1/3d/generations` (POST)
Generate 3D Gaussian Splats (`.spz` / `.ply`) and watertight `.glb` SDF meshes with **`apple/FLiTo`** or **`dgrauet/hunyuan3d-2.1-mlx`**:
```bash
# Apple FLiTo 1-step Image-to-3D (returns .glb, .ply, .spz URLs):
curl -X POST http://localhost:2505/v1/3d/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "apple/FLiTo",
    "image": "/images/object.png",
    "sdf_mesh": true,
    "export_formats": ["glb", "ply", "spz"]
  }'
```

### `/v1/video/remix`, `/v1/video/director/plan` & `/v1/video/director/storyboard` (POST)
Remix a reference image into video (JSON or multipart upload) or preview/edit treatments and multi-shot storyboards before rendering:
```bash
# Smart Image-to-Video Remix (auto-picks edit_then_animate for setting changes, animate otherwise):
curl -X POST http://localhost:2505/v1/video/remix \
  -H "Content-Type: application/json" \
  -d '{
    "image_url": "/images/dragon.png",
    "prompt": "Make the dragon soar across a clear blue sky over alpine meadows",
    "remix_mode": "auto",
    "model": "dgrauet/ltx-2.5-mlx-q4",
    "resolution": "720p",
    "num_frames": 121
  }'
```

### `/v1/embeddings` (POST)
Dense vector embeddings:
```bash
curl -X POST http://localhost:2505/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-small-en-v1.5",
    "input": ["Apple Silicon Unified Memory Architecture", "Metal Compute Acceleration"]
  }'
```

### `/v1/unload` (POST)
Instantly evict loaded weights and KV caches from Unified Memory (returns `409 Conflict` if generation is actively running):
```bash
curl -X POST http://localhost:2505/v1/unload
```

### `/v1/models` (GET)
Returns telemetry for all resident models across Text, Vision, Image, and 3D backends.

---

## 🔒 Security & Code Quality

* **Safetensors Native**: Loads only `.safetensors` model weights to eliminate arbitrary code execution risks.
* **Active Concurrency Safety**: Prevents race conditions and mid-generation memory ejections via active inference context managers.
* **XSS Sanitized UI**: Markdown renderer escapes HTML and sanitizes URI schemes to prevent script injection.
* **OpenAPI Validation**: Strict boundary schema validation powered by Pydantic v2 and FastAPI.

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
