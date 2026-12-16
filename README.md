<div align="center">

# অন্বেষণ (Onneshon) — Offline Bangla VQA

**Team Onneshon's End-to-End Offline Vision-Language Pipeline for the RUET CSE Fest 2K27 AI Datathon**

[![Competition](https://img.shields.io/badge/Kaggle-RUET%20CSE%20Fest%202K27-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://csefest.ruet.ac.bd/events/datathon)
[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20Tesla%20T4%20(16GB)-76B900?style=flat-square&logo=nvidia&logoColor=white)](#verified-kaggle-runtime)
[![Execution](https://img.shields.io/badge/Inference-100%25%20Offline%20(%E2%89%A412h)-0F172A?style=flat-square)](#system-architecture--engineering)
[![Best Dev](https://img.shields.io/badge/Best%20Dev%20Acc-62.58%25%20(Qwen3.5--9B%20QLoRA)-10B981?style=flat-square)](#experimental-progression)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

*From a `0.3507` zero-shot baseline (`0.381965` Public LB) to `0.6258` dev accuracy (`+27.51` pts) via cyclic option-rotation debiasing, GatedDeltaNet + Merger LoRA targeting, offline NF4 QLoRA, and dual-T4 survival engineering.*

</div>

---

## Table of Contents

- [Problem & Competition Constraints](#problem--competition-constraints)
- [Experimental Progression](#experimental-progression)
- [System Architecture & Engineering](#system-architecture--engineering)
- [Dataset Insights (EDA)](#dataset-insights-eda)
- [What We Could Have Done (Post-Mortem)](#what-we-could-have-done-post-mortem)
- [Repository Structure](#repository-structure)
- [Reproducing on Kaggle](#reproducing-on-kaggle)
- [Team & Roles](#team--roles)
- [Compliance & License](#compliance--license)

---

## Problem & Competition Constraints

**অন্বেষণ (Onneshon)** is a 5-choice Bangla Visual Question Answering (VQA) challenge organized by the **Department of CSE, RUET** (presented by Pubali Bank PLC). Given an image, a Bangla question (`question_bn`), and five Bangla options (`options_bn` mapped `A`–`E`), models must predict the single correct option letter evaluated by **Top-1 Accuracy**.

Questions go beyond basic object recognition—testing **Bangladeshi cultural, historical, geographic, culinary, and community-specific reasoning** alongside Bangla scene-text comprehension.

| Constraint | Specification |
| --- | --- |
| **Dataset Size** | `2,976` labeled train / `3,947` Stage 1 test (`<= 10,000` Stage 2 hidden test) |
| **Network Policy** | **100% Offline** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, Internet OFF, zero external APIs) |
| **Hardware Limit** | Kaggle **`2 × NVIDIA Tesla T4`** (`16 GB VRAM` each, `fp16` only — no native `bf16`) |
| **Runtime Limit** | Single `<= 12h` Kaggle session for full model loading, preprocessing, and inference |

---

## Experimental Progression

All experiments are evaluated on a fixed, deterministic, zero-leakage **80/20 stratified split** (`SEED = 42`: **`fit = 2,380`**, **`dev = 596`**, `1 SE ≈ 2.05` pts).

<p align="center">
  <img src="assets/accuracy_progression.png" alt="Experimental accuracy progression and option position bias cure" width="96%"/>
</p>

| Phase | Model & Recipe | Training Setup (`fit = 2,380`) | Inference Setup | Dev Acc (`n=596`) | Test Speed / 10k Proj. | Public LB |
| :---: | --- | --- | --- | :---: | :---: | :---: |
| — | Majority Class Prior (`'A'`) | — | — | `0.2164` | — | — |
| `03` | `Qwen3.5-0.8B` (Text-Only) | Zero-shot | `n_perm=1`, 1×T4 | `0.2517` | `0.031 s/q` | — |
| `03` | `Qwen3.5-0.8B` (Image Base) | Zero-shot | `n_perm=1`, `448px`, 1×T4 | `0.3389` | `0.094 s/q` | — |
| `03` | `Qwen3.5-0.8B` (`perm5`) | Zero-shot | `n_perm=5`, `448px`, 1×T4 | **`0.3507`** | `30.7 min` (`0.467 s/q`, `1.30 h`) | **`0.381965`** |
| `04` | `Qwen3.5-0.8B` LoRA | 3 ep (best ep 2), `r=16`, 96 LM layers, `448px` | `n_perm=5`, `448px`, 1×T4 | **`0.4681`** | `36.1 min` (`0.549 s/q`, `1.53 h`) | — |
| `05` | `Qwen3.5-4B` Zero-Shot | Zero-shot | `n_perm=5`, `448px`, 1×T4 | **`0.5403`** | `1.315 s/q` (dev only) | — |
| `06` | `Qwen3.5-4B` LoRA | 2 ep (best ep 2), `r=16`, 128 LM layers (`21.2M`), `448px`, `9.4 GB` VRAM | Dual-GPU `n_perm=5`, `448px` | **`0.6107`** *(ep2 `perm1`: `0.6124`)* | `51.0 min` (`0.775 s/q`, `2.15 h`) | — |
| `07` | Ensemble (`4B LoRA` + `0.8B LoRA`) | Log-prob blend (`agreement = 0.503`) | CPU aggregation | Equal `0.5/0.5`: `0.6124`<br>Grid `0.7/0.3`: **`0.6208`** | Instant | — |
| `08` | **`Qwen3.5-9B` NF4 QLoRA** | 1 ep (`95.7m`), `r=16`, **250 layers (GDN+Merger+LM, `43.6M`)**, `512px`, `8.53 GiB` VRAM | Dual-GPU `n_perm=1`, `512px` | **`0.6258`** | `0.341 s/q` (dev) | *(finished `23:40` Dec 12)* |

> **Note on Stage 1 Final Night:** `Qwen3.5-9B` NF4 QLoRA (`notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb`) completed on Dec 12 at `23:40` (~20 min before the Stage 1 midnight close), leaving insufficient time to run the multi-model calibration and final ensemble submission script (`pipeline/team_playbook/team_4_mehedyk/03_mehedyk_FINAL_infer_ensemble.ipynb`).

---

## System Architecture & Engineering

### Pipeline Architecture

```mermaid
flowchart LR
    A["Stage 0: Internet-ON Prep<br/>HF Snapshot + bitsandbytes .whl<br/>-> Private Kaggle Datasets"] --> B["Data Hygiene<br/>Unicode NFC + EXIF/Alpha RGB<br/>+ Stratified Split (2380/596)"]
    B --> C["Fast /tmp Weight Staging<br/>64 MB Sequential Reads (4 Threads)<br/>8.7 GB in 54s vs 2h FUSE"]
    C --> D["LoRA / NF4 QLoRA Training<br/>Qwen3.5 GDN + Merger + GQA/MLP<br/>Random Option Permutation + fp16 Fix"]
    D --> E["Dual-T4 Inference Engine<br/>Single-Pass A-E Logit Scoring<br/>n_perm=5 Cyclic Rotation + OOM Bisect"]
    E --> F["Calibration & Submission<br/>Cross-Fitted Temp + Weight Blend<br/>10k Pilot Budget Guard -> submission.csv"]
```

### Key Technical Solutions

1. **Single-Pass MCQ Scoring & Cyclic Position-Bias Cure (`n_perm=5`)**
   - Rather than slow autoregressive generation, we evaluate next-token logits strictly over the 5 single-token IDs `[A, B, C, D, E]` via `logits_to_keep=1, use_cache=False` (never materializing the 248k-vocab logits).
   - **Discovery:** Zero-shot models collapsed heavily onto slot `'B'` (`399 / 596` predictions in text-only, `319 / 596` with image). Rotating options cyclically across all `5` shifts and averaging log-probabilities after scattering back to original option indices eliminated position bias (`A:133, B:105, C:129, D:109, E:120`) and improved dev accuracy immediately.
   - During LoRA/QLoRA fine-tuning, options are randomly permuted on every training sample with remapped labels so adapters cannot memorize slot priors.

2. **Targeting Qwen3.5's Hybrid `GatedDeltaNet` + `Merger` Layers**
   - Qwen3.5 interleaves **GatedDeltaNet** linear-attention blocks and standard **GQA** blocks in a 3:1 ratio.
   - Early LoRA runs (`0.8B` and `4B`) adapted only standard `q/k/v/o/gate/up/down_proj` layers—leaving **75% of the backbone (`120` GDN projections on `4B`) and the multimodal `visual.merger` completely frozen**.
   - In [`pipeline/Onneshon_Final_Offline_VQA.ipynb`](pipeline/Onneshon_Final_Offline_VQA.ipynb) and [`notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb`](notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb), we targeted **`merger` + `gdn_core` (`in_proj_qkv, in_proj_z, out_proj`) + `gdn_gates` (`in_proj_a, in_proj_b`) + `language`** (`250` linear modules, `43.57M` trainable params = `0.4608%` of `9.45B`), driving `Qwen3.5-9B` NF4 QLoRA to **`0.6258` dev accuracy in a single epoch**.

3. **Kaggle `2 × T4` Offline Survival Engineering**
   - **`peft` + `torchao` Import Crash Fix:** Kaggle's Docker image (`28755`) ships `torchao 0.10.0`, which causes `peft 0.21.2` (`>=0.16` required) to crash on import. Setting `sys.modules["torchao"] = None` before importing `peft`/`transformers` cleanly bypasses the broken dispatch check.
   - **Solving the `/kaggle/input` FUSE Crawl (`~2h` → `54s`):** Memory-mapped weight loading directly from Kaggle's FUSE mount stalled `4B` loading for ~2 hours. Our `fast_copy` utility copies shards sequentially to `/tmp` with 4 threads and 64 MB buffers (`8.7 GB` in `54s`, load in `7s`; `18.00 GiB` for `9B` in `95.9s`).
   - **Offline 4-bit NF4 QLoRA on `2 × T4`:** Because `bitsandbytes` is not preinstalled in Kaggle's offline image, we staged `bitsandbytes==0.49.2` as an offline wheel, verified CUDA NF4 execution via an explicit `bnb.nn.Linear4bit` probe before model load, and kept `visual`, `lm_head`, `in_proj_a`, and `in_proj_b` in native precision (`llm_int8_skip_modules`) while avoiding blanket fp32 vision-tower casts.
   - **`fp16` `GradScaler` Stability:** Initial `0.8B`/`4B` runs suffered `GradScaler` scale collapse (`32768 -> 16`) and `lr_scheduler.step()` calls on skipped steps. Using `INIT_SCALE=16.0` and gating `sched.step()` via `opt.register_step_post_hook` achieved **`0` optimizer skips** in `9B` training (`peak = 8.53 GiB`).
   - **Production Inference Safeguards:** Dual-GPU data-parallel sharding, recursive batch-bisection OOM fallback, bounded LRU image caching, `32`-sample timed pilot projecting `10k` Stage 2 runtime against a `10.75h` cap (`1.15×` safety margin), and atomic `submission.csv` + `inference_manifest.json` checkpointing after every model.

---

## Dataset Insights (EDA)

From [`notebooks/01_eda_executed.ipynb`](notebooks/01_eda_executed.ipynb) and [`docs/COMPETITION_AND_ENV.md`](docs/COMPETITION_AND_ENV.md):

- **Zero Corrupt Data:** `2,976` train (`1.0` question/image, `0` SHA-256 duplicates) and `3,947` test examples with `0` missing values and `0` failed image decodes (`JPEG: 2952, WEBP: 19, PNG: 4, GIF: 1`; `RGB: 2973, RGBA: 2, P: 1`).
- **Critical Unicode Fix:** **`1,070 / 2,976` (`35.95%`)** training `question_bn` texts were **non-NFC Unicode**—every pipeline normalizes inputs with `unicodedata.normalize("NFC", s).strip()`.
- **No Length Shortcut:** Mean option length is balanced across slots `A`–`E` (`15.35–15.73` chars) and across true answer letters (`15.80–16.43` chars).
- **High-Resolution Landscape Bias:** Most images are `1200×800`, `1200×799`, or `1200×675` (`median aspect ratio = 1.50`).

<p align="center">
  <img src="assets/split_label_distribution.png" alt="Stratified 80/20 split label balance" width="48%"/>
  <img src="assets/vram_feasibility_chart.png" alt="T4 16GB VRAM feasibility study" width="48%"/>
</p>

---

## What We Could Have Done (Post-Mortem)

Looking back with all executed logs and pipeline code in front of us, here are the highest-ROI improvements we left on the table (full technical deep-dive in [`docs/RETROSPECTIVE.md`](docs/RETROSPECTIVE.md)):

1. **Completed the Dec 12 Parallel Ensemble Before Cutoff:** Our unified pipeline and 4-member parallel playbook (`pipeline/team_playbook/`) were finalized ~3 hours before deadline (`20:47` Dec 12). `Qwen3.5-9B` finished at `23:40` (`0.6258` dev), leaving no time to finish `4B (512px GDN+Merger)`, `Qwen3-VL-8B`, cross-fitted calibration, and final ensemble inference.
2. **Trained on `100%` Data (`full_train`) & 5-Fold CV (`kfold_train`):** Both modes were already coded in `Onneshon_Final_Offline_VQA.ipynb` and never executed. Training on all `2,976` rows (`+25%` data) or 5-fold CV OOF (`1 SE` drops from `2.05` → `0.92` pts) would improve both accuracy and calibration reliability.
3. **Closed the GDN + Merger Gap on `4B` & Raised Resolution (`448px` → `640px–896px`):** `4B` LoRA used only `9.4 / 16 GB` VRAM and `9B` QLoRA used `8.53 / 16 GiB`—leaving `6.5–7.5 GiB` of T4 VRAM idle while `1200×800` images were downsampled to `448px`/`512px`, blurring small Bangla signage and emblems.
4. **Shared Prefix KV-Caching Across `n_perm=5` (`~3×–4×` Speedup):** Every rotation pass re-ran the full ViT and ~300-token image+question prefix (`5×` redundant compute), and Qwen3.5 fell back to pure-PyTorch kernels without `causal_conv1d`/`flash-linear-attention` wheels. Caching the shared `[image + question]` KV prefix would slash inference cost from `2.15h` (10k proj.) down to under an hour, making large multi-family ensembles effortless within the 12-hour limit.
5. **True Cross-Family Ensembling (`Qwen3.5` + `Qwen3-VL-8B` + `InternVL3.5-8B`):** Our submitted `4B + 0.8B` ensemble paired two models from the same family with a `14.26`-point gap. Combining strong cross-family models (plus PMI option-prior debiasing) provides far stronger error decorrelation.
6. **Bangla OCR, Cultural RAG & Error Taxonomy:** Hooks for `ben+eng` Tesseract OCR (`STAGE_OCR`) and cultural prompting (`culture`) were written in `Onneshon_Final_Offline_VQA.ipynb` but never benchmarked; Rule 2 also allowed **offline Bangladeshi cultural RAG / glossaries** (districts, monuments, national symbols, festivals), which remained untapped alongside a categorized dev error audit.

---

## Repository Structure

```text
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .gitattributes
├── assets/
│   ├── accuracy_progression.png                     # Verified dev progression & bias cure plots
│   ├── split_label_distribution.png                 # Stratified 80/20 split verification
│   └── vram_feasibility_chart.png                   # 16 GB T4 VRAM budget analysis
├── docs/
│   ├── COMPETITION_AND_ENV.md                       # Rules, EDA summary, Kaggle env & notebook map
│   ├── PROGRESS_DEC07.md                            # Historical Phase 1 progress log (Dec 7)
│   └── RETROSPECTIVE.md                             # Deep-dive "What We Could Have Done" analysis
├── notebooks/                                       # Chronological Kaggle runs (with outputs)
│   ├── 00_starter_official.ipynb                    # Official organizer baseline starter
│   ├── 01_eda_executed.ipynb                        # Full dataset EDA (2,976 train / 3,947 test)
│   ├── 02_stage_hf_weights_executed.ipynb           # Offline HF snapshot staging helper
│   ├── 03_phase1_qwen35_08b_baseline_executed.ipynb # 0.8B zero-shot (0.3507 dev / 0.381965 LB)
│   ├── 04_phase2_qwen35_08b_lora_executed.ipynb     # 0.8B LoRA (0.4681 dev)
│   ├── 05_phase3_qwen35_4b_zeroshot_executed.ipynb  # 4B zero-shot (0.5403 dev)
│   ├── 06_phase3_qwen35_4b_lora_executed.ipynb      # 4B LoRA (0.6107 dev perm5 / 0.6124 ep2)
│   ├── 07_phase4_ensemble_executed.ipynb            # Log-prob ensemble (0.6208 grid / 0.6124 eq)
│   └── 08_phase5_qwen35_9b_qlora_executed.ipynb     # 9B NF4 QLoRA (0.6258 dev, GDN+Merger+LM)
├── pipeline/
│   ├── Onneshon_Final_Offline_VQA.ipynb             # Unified 7-mode Stage 1->2 offline pipeline
│   └── team_playbook/                               # Role-configured notebooks & runbooks
│       ├── team_1_arpon/                            # 4B 512px GDN+Merger validation
│       ├── team_2_zisa678/                          # Qwen3.5-9B + bnb staging, smoketest, train
│       ├── team_3_shahjabir/                        # Qwen3-VL-8B-Instruct + bnb cross-family
│       └── team_4_mehedyk/                          # Legacy eval, calibration, final ensemble + solo guide
└── experiments/
    └── qwen25_vl_scaffold/                          # Modular 9-notebook Qwen2.5-VL-3B scaffold & Phase 2-5 reports
```

---

## Reproducing on Kaggle

Every notebook in `notebooks/` and `pipeline/` runs **100% offline** on Kaggle `GPU T4 x2` once weights are staged:

1. **Stage Weights & Offline Wheels (CPU, Internet ON):**
   - Run `pipeline/Onneshon_Final_Offline_VQA.ipynb` with `MODE = "stage"` (`STAGE_MODELS = ["q9"]` or `["q4"]`, `STAGE_BNB = True`) — or see [`notebooks/02_stage_hf_weights_executed.ipynb`](notebooks/02_stage_hf_weights_executed.ipynb).
   - Save the `/kaggle/working/stage` output as a private Kaggle Dataset (e.g., `onneshon-q9-stage`).
2. **Validate / Train Offline (GPU T4 x2, Internet OFF):**
   - Attach the competition dataset (`ruet-cse-fest-2-k-27-datathon`) + staged weight datasets.
   - Set `MODE = "validate"`, `TRAIN_MODEL = "q9"` (or `"q4"`), `DEBUG_N = 16` for a quick smoke test, then `DEBUG_N = None` for full `2,380` fit / `596` dev evaluation.
   - Save `/kaggle/working/onneshon` outputs (`adapter_best/`, `*_dev.npz`) as datasets.
3. **Calibrate & Generate Offline Submission (`GPU T4 x2`, Internet OFF):**
   - Run `MODE = "calibrate"` (CPU, Internet OFF) to fit cross-validated temperature scaling & ensemble weights into `calibration.json`.
   - Attach all validated adapters, weights, and `calibration.json`, then run `MODE = "infer_ensemble"` with `DEBUG_N = None` to emit `/kaggle/working/submission.csv` and `inference_manifest.json`.

---

## Team & Roles

| Member | Kaggle / Handle | Role & Contributions |
| --- | --- | --- |
| **Arpon Sarkar Choity** | Team Leader | Team coordination, pipeline alignment, `Qwen3.5-4B` 512px GDN+Merger validation track |
| **Zisa678** | Member | `Qwen3.5-9B` + `bitsandbytes` staging, NF4 smoke testing & training track |
| **Shah Jabir Taqi** | `shahjabir` | Initial dataset EDA (`01_eda_executed.ipynb`), `Qwen3-VL-8B-Instruct` cross-family track |
| **S.M. Mehedy Kawser** | `mehedyk` | Primary Model Development — offline baseline (`0.381965` LB), LoRA/QLoRA pipelines, `torchao`/FUSE/`GradScaler` fixes, unified ensemble architecture |

---

## Compliance & License

- **Code & Documentation License:** Released under the [MIT License](LICENSE).
- **Competition Data & Model Weights:** No competition images, `train.jsonl`/`test.jsonl` files, `submission.csv` predictions, or Hugging Face model weights are redistributed in this repository in accordance with Competition Rule 2 (`ruet-cse-fest-2-k-27-datathon`). Upstream open-weight checkpoints (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3-VL-8B-Instruct`, `OpenGVLab/InternVL3_5-8B-HF`, `Qwen/Qwen2.5-VL-3B-Instruct`) remain governed by their respective upstream licenses.
