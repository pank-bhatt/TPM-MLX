# Video Generation Showcase & Benchmarks (Apple Silicon MLX)

All clips below were generated **100% locally on a 64 GB Apple Silicon Mac mini** with **`0` swaps**, comparing **LTX-2.5 Distilled Q4**, **LTX-2.3 Distilled Q4**, **Wan2.2-14B Dual-Model MoE**, and **Wan2.2-TI2V-5B Q8** natively on MLX.

---

## 📊 Cross-Model Benchmark Summary

| Model | Resolution / Duration / FPS | Native Audio | Method | Wall Time | Peak Metal | OS RSS / Footprint | Swaps |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **LTX-2.5 Distilled Q4** | `640×384` · `2.04s` (`49f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | **`1m 41s`** | **`10.55 GB`** | — | `0` |
| **LTX-2.5 Distilled Q4** | `640×384` · `3.04s` (`73f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | **`1m 53s`** | **`13.68 GB`** | `11.74 / 16.61 GB` | `0` |
| **LTX-2.5 Distilled Q4** | `1280×704` (`720p`) · `3.04s` (`73f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | **`5m 56s`** | **`25.46 GB`** | `12.44 / 21.18 GB` | `0` |
| **LTX-2.5 Distilled Q4** | `1280×704` (`720p`) · `5.04s` (`121f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | **`9m 43s`** | **`29.13 GB`** | `15.27 / 23.86 GB` | `0` |
| **LTX-2.5 Distilled Q4** | `1280×704` (`720p`) · `7.04s` (`169f`) · `24fps` | ✅ AAC | `5s` + causal `extend()` (`+2s`) | **`7m 18s`** *(extend)* | **`29.48 GB`** | `15.48 / 26.03 GB` | `0` |
| **LTX-2.5 Distilled Q4** | `1280×704` (`720p`) · `10.04s` (`241f`) · `24fps` | ✅ AAC | `7s` + causal `extend()` (`+3s`) | **`9m 46s`** *(extend)* | **`29.48 GB`** | `15.95 / 29.58 GB` | `0` |
| **LTX-2.5 Distilled Q4** | **`1920×1024` (`1080p`) · `3.04s` (`73f`) · `24fps`** | ✅ AAC | **Untiled diffusion** + tiled VAE | **`14m 34s`** | **`15.11 GB`** | `10.23 / 16.87 GB` | `0` |
| **LTX-2.3 Distilled Q4** | `640×384` · `3.04s` (`73f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | `2m 08s` | `13.68 GB` | `14.03 / 15.74 GB` | `0` |
| **LTX-2.3 Distilled Q4** | `1280×704` (`720p`) · `3.04s` (`73f`) · `24fps` | ✅ AAC | Untiled `--low-ram` | `6m 13s` | `25.46 GB` | `14.03 / 21.19 GB` | `0` |
| **Wan2.2-14B MoE** *(`preset="fast"`)* | `640×368` · `3.25s` (`52f`) · `16fps` | ❌ Silent | 4-step LightX2V + tiled VAE | `5m 09s – 5m 14s` | `31.72–31.73 GB` | — | — |
| **Wan2.2-TI2V-5B Q8** | `640×384` · `2.04s` (`49f`) · `24fps` | ❌ Silent | 20 steps, `bf16` T5, tiled VAE | `5m 45s` | `13.69 GB` | — | — |
| **Wan2.2-TI2V-5B Q8** | `1280×704` (`720p`) · `2.04s` (`49f`) · `24fps` | ❌ Silent | 20 steps, `bf16` T5, tiled VAE | `23m 21s` | `14.24 GB` | — | — |

> [!TIP]
> **Key Architecture Finding (Untiled Diffusion + Causal `extend()`):**
> - **1080p (`1920×1024`):** Spatial attention tiling (`tile_spatial=2`) caused quadrant subject duplication. Switching to **untiled diffusion** (while keeping automatic tiled VAE decode under the 32 GB budget) fixed composition completely, ran **66s faster**, and kept peak Metal at **`15.11 GB`**.
> - **7s & 10s @ 720p:** Temporal attention tiling (`tile_frames=2`) caused mid-clip motion splits/reversals. Switching to **causal latent continuation (`LTX2Pipeline.extend()`)** — carrying the last 25 pixel frames (`1.04s`) of video + audio latent into each new untiled window — holds peak Metal flat at **`29.48 GB`** with seamless motion and audio continuity all the way to **`10.04s`**.

---

## 🎬 LTX-2.5 Distilled Q4 Examples (`dgrauet/ltx-2.5-mlx-q4` + Native Audio)

### 1. Alpine Train — Untiled `1080p` (`1920×1024`, `3.04s` @ `24fps`, Native Audio)
`14m 34s` · **`15.11 GB`** peak Metal (`10.23 GB` RSS, `0` swaps) · `seed=2028` · [Download MP4 with Audio](ltx25_alpine_1080p_3s.mp4) (`4.2 MB`)

![LTX-2.5 Alpine Train 1080p](ltx25_alpine_1080p_3s.gif)

### 2. Alpine Train — `10s` Continuous `720p` (`1280×704`, `10.04s` @ `24fps`, Causal `extend()` + Native Audio)
`5s` base + `+2s` + `+3s` causal hops · **`29.48 GB`** peak Metal (`0` swaps) · [Download MP4 with Audio](ltx25_alpine_720p_10s.mp4) (`6.4 MB`)

![LTX-2.5 Alpine Train 720p 10s](ltx25_alpine_720p_10s.gif)

### 3. Alpine Train — `5s` Single-Pass `720p` (`1280×704`, `5.04s` @ `24fps`, Native Audio)
`9m 43s` · **`29.13 GB`** peak Metal (`15.27 GB` RSS, `0` swaps) · `seed=2028` · [Download MP4 with Audio](ltx25_alpine_720p_5s.mp4) (`6.1 MB`)

![LTX-2.5 Alpine Train 720p 5s](ltx25_alpine_720p_5s.gif)

### 4. Morning Espresso Macro — Fast `384p` (`640×384`, `2.04s` @ `24fps`, Native Audio)
`1m 41s` · **`10.55 GB`** peak Metal · `seed=2029` · [Download MP4 with Audio](ltx25_espresso_384p_2s.mp4) (`452 KB`)

![LTX-2.5 Morning Espresso](ltx25_espresso_384p_2s.gif)

---

## 🎬 LTX-2.3 Distilled Q4 Example (`dgrauet/ltx-2.3-mlx-q4` + Native Audio)

### Alpine Train — `720p` (`1280×704`, `3.04s` @ `24fps`, Native Audio)
`6m 13s` · **`25.46 GB`** peak Metal (`14.03 GB` RSS, `0` swaps) · `seed=2028` · [Download MP4 with Audio](ltx23_alpine_720p_3s.mp4) (`1.7 MB`)

![LTX-2.3 Alpine Train 720p](ltx23_alpine_720p_3s.gif)

---

## 🎬 Wan2.2-14B Dual-Model MoE Examples (`PocketAiHub/Wan2.2-T2V-A14B-MLX`, `preset="fast"`)

Generated with dynamic `bf16` merge of LightX2V rank-64 4-step LoRAs (`CFG=1.0`, `shift=5.0`, `640×368`, `52 frames / 3.25s` @ `16fps`) and TPM-MLX's 3-part low-memory pipeline (`bf16` UMT5-XXL, chunked LoRA merge, `256px / 24f` tiled VAE decode).

### Origami Phoenix (`seed=2027`)
`5m 09s` (`309.13s`) · **`31.72 GB`** peak Metal · `640×368` · `52f` · [Download MP4](origami_phoenix.mp4) (`1.2 MB`)

![Origami Phoenix](origami_phoenix.gif)

### Alpine Train (`seed=2028`)
`5m 14s` (`313.93s`) · **`31.73 GB`** peak Metal · `640×368` · `52f` · [Download MP4](alpine_train.mp4) (`2.2 MB`)

![Alpine Train](alpine_train.gif)

#### Wan2.2-14B Memory Optimization Impact (Same Prompt, Seed & Quality)

| Pipeline Stage | Before Optimization | After Optimization | Reduction |
| :--- | :---: | :---: | :---: |
| Phase 1 — UMT5-XXL Text Encoder | `34.09 GB` (`8.04s`) | **`11.96 GB`** (`4.86–5.04s`) | **−65% RAM, 37% faster** |
| Stage 2A/2B — 14B Expert + LoRA Merge | `38.53 GB` (`2m 18s`) | **`31.60–31.73 GB`** (`2m 11s`) | **−6.8 GB RAM** |
| Stage 4 — Tiled VAE Decode (`52f`) | `59.32 GB` (`28s`) | **`≤31.73 GB`** (`41s`) | **≥−27.6 GB RAM** |
| **Overall Peak RAM** | **`59.32 GB`** | **`31.73 GB`** | **−46.5% peak RAM** |

---

## 🎬 Wan2.2-TI2V-5B Q8 Example (`Anes1032/Wan2.2-TI2V-5B-mlx-q8`)

### Origami Phoenix (`seed=2027`, `640×384`, `49f`, `20 steps`)
`5m 45s` (`344.53s`) · **`13.69 GB`** peak Metal · [Download MP4](wan22_5b_phoenix_384p.mp4) (`805 KB`)

![Wan2.2-TI2V-5B Origami Phoenix](wan22_5b_phoenix_384p.gif)

*(Low RAM footprint, but softer detail and exposure artifacts vs LTX-2.5 and Wan2.2-14B.)*

---

## 📝 Prompts Used

- **Alpine Train (`seed=2028`):**
  > *Cinematic 35mm aerial film photography, sweeping vista, vivid natural colors, crisp sharp focus. a sleek crimson vintage passenger train curving smoothly across a towering stone arch viaduct spanning a deep turquoise alpine valley at golden hour, fluffy white steam trailing from the locomotive, towering snow-dusted mountain peaks and emerald pine forests below, warm sunlight breaking through dramatic drifting clouds. Distant rhythmic train chugging, soft steam hiss, gentle alpine wind.*
- **Origami Phoenix (`seed=2027`):**
  > *Cinematic sunlit studio film photography, crisp macro texture, warm natural color grading. a glowing translucent origami phoenix crafted from delicately folded white and gold paper gracefully taking flight from an open wooden desk inside a sunlit minimalist studio, gentle golden dust motes swirling through warm sunbeams, soft folded paper wing motion, shallow depth of field, serene inspiring mood.*
- **Morning Espresso (`seed=2029`):**
  > *Cinematic macro shot of golden morning sunlight streaming through a steaming cup of espresso on a rustic wooden cafe table, gentle rising steam, soft cafe ambience and clinking porcelain.*
