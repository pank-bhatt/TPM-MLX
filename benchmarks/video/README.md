# Video Generation Showcase & Benchmarks (`Wan2.2-14B` on Apple Silicon)

All clips below were generated **100% locally on Apple Silicon** using `PocketAiHub/Wan2.2-T2V-A14B-MLX` with `preset="fast"` (dynamic `bf16` merge of LightX2V rank-64 4-step LoRAs, `CFG=1.0`, `shift=5.0`, `640×368`, `52 frames / 3.25s` @ 16 fps) and TPM-MLX's 3-part low-memory pipeline (`bf16` UMT5-XXL, chunked LoRA merge, `256px / 24f` tiled VAE decode).

| Preview | Clip | Generation Time | Peak Unified RAM | Resolution / Frames | MP4 Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ![Origami Phoenix](origami_phoenix.gif) | **Origami Phoenix** (`seed=2027`) | `309.13s` (`5m 09s`) | **`31.72 GB`** | `640×368` · `52f` (`3.25s`) | [origami_phoenix.mp4](origami_phoenix.mp4) (`1.2 MB`) |
| ![Alpine Train](alpine_train.gif) | **Alpine Train** (`seed=2028`) | `313.93s` (`5m 14s`) | **`31.73 GB`** | `640×368` · `52f` (`3.25s`) | [alpine_train.mp4](alpine_train.mp4) (`2.2 MB`) |

## Memory Optimization Impact (Same Prompt, Seed & Quality)

| Pipeline Stage | Before Optimization | After Optimization | Reduction |
| :--- | :---: | :---: | :---: |
| Phase 1 — UMT5-XXL Text Encoder | `34.09 GB` (`8.04s`) | **`11.96 GB`** (`4.86–5.04s`) | **−65% RAM, 37% faster** |
| Stage 2A/2B — 14B Expert + LoRA Merge | `38.53 GB` (`2m 18s`) | **`31.60–31.73 GB`** (`2m 11s`) | **−6.8 GB RAM** |
| Stage 4 — Tiled VAE Decode (`52f`) | `59.32 GB` (`28s`) | **`≤31.73 GB`** (`41s`) | **≥−27.6 GB RAM** |
| **Overall Peak RAM** | **`59.32 GB`** | **`31.73 GB`** | **−46.5% peak RAM** |

## Prompts Used (Director v2 Style-First Format)

- **Origami Phoenix:** `tracking_shot`, `medium_shot`, `volumetric_god_rays`, `seed=2027`
  > *Cinematic sunlit studio film photography, crisp macro texture, warm natural color grading. a glowing translucent origami phoenix crafted from delicately folded white and gold paper gracefully taking flight from an open wooden desk inside a sunlit minimalist studio, gentle golden dust motes swirling through warm sunbeams, soft folded paper wing motion, shallow depth of field, serene inspiring mood.*

- **Alpine Train:** `tracking_shot`, `wide_shot`, `golden_hour`, `seed=2028`
  > *Cinematic 35mm aerial film photography, sweeping vista, vivid natural colors, crisp sharp focus. a sleek crimson vintage passenger train curving smoothly across a towering stone arch viaduct spanning a deep turquoise alpine valley at golden hour, fluffy white steam trailing from the locomotive, towering snow-dusted mountain peaks and emerald pine forests below, warm sunlight breaking through dramatic drifting clouds.*
