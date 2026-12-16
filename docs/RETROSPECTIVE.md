# What We Could Have Done: Technical Retrospective & Untapped Headroom

An honest engineering post-mortem of our **Stage 1 Online Qualifier** campaign (5–12 December 2026) for the **অন্বেষণ (Onneshon) | RUET CSE Fest 2K27 AI Datathon**.

While we progressed from a **0.3507** dev baseline (`0.381965` Public LB) to **0.6258** dev accuracy (`+27.51` percentage points on the `n=596` held-out split) and engineered a production-hardened unified pipeline (`pipeline/Onneshon_Final_Offline_VQA.ipynb`), several high-leverage technical and operational opportunities remained unexecuted when the Stage 1 clock expired.

---

## Summary Impact Matrix

| Missed Opportunity | Current State in Repo | Concrete Next Step | Expected Impact |
| --- | --- | --- | --- |
| **Finishing Final-Night Parallel Sprint** | `08_phase5_qwen35_9b_qlora_executed.ipynb` finished at `23:40` on Dec 12 (`0.6258` dev) | Run `team_1` (`q4` 512px GDN+Mrg), `team_3` (`qvl8`), `02_calibrate`, `03_infer_ensemble` earlier | High (multi-backbone calibrated ensemble submission) |
| **Full-Data & 5-Fold CV (`full_train` / `kfold_train`)** | All validated models trained on 80% (`2,380` rows); modes already coded | Run 5-fold CV (`oof_report` on `2,976` rows) + fold averaging / `full_train` | High (`+25%` training data, halves dev SE from `2.05` to `0.92` pts) |
| **GatedDeltaNet + Merger LoRA on `4B`** | `06_phase3_qwen35_4b_lora_executed.ipynb` left `120` GDN layers & merger frozen | Re-run `q4` with `TARGET_GDN=True, TARGET_MERGER=True` (already proven on `q9`) | High (adapts 75% of Qwen3.5 backbone layers) |
| **Higher Image Resolution (`640px`–`896px`)** | `0.8B`/`4B` ran at `448px` (`9.4 GB` VRAM); `9B` ran at `512px` (`8.53 GiB` VRAM) | Increase `MAX_IMAGE_SIDE` to `640`–`896px` using `6.5–7.5 GiB` idle VRAM | High (sharpens small Bangla signage, currency, emblems) |
| **Shared Prefix KV-Caching for Permutations** | `n_perm=5` re-encoded full image + prompt 5× per question (`19,735` ViT passes) | Cache `[image + question]` KV state once; score 5 rotated option suffixes | Very High (`~3×–4×` speedup, unlocks bigger ensembles in 12h) |
| **Cross-Family Ensembling** | Only Qwen3.5 (`0.8B`, `4B`, `9B`) evaluated; `4B+0.8B` gap was `14.26` pts | Ensemble `Qwen3.5-9B` + `Qwen3.5-4B` + `Qwen3-VL-8B` + `InternVL3.5-8B` | High (genuine architectural diversity across top models) |
| **Bangla OCR & Offline Cultural RAG** | `STAGE_OCR` & `culture` prompt hooks implemented but never benchmarked | Benchmark `ben+eng` OCR + offline Bangladeshi cultural glossary (permitted by Rule 2) | Medium–High (closes cultural trivia & scene-text gaps) |
| **Error Taxonomy & Prior Debiasing** | No categorized dev error breakdown; only cyclic rotation used | Audit `596` dev errors; test PMI prior calibration & `rsLoRA` / `DoRA` | Medium (targeted fixes for systematic failure modes) |

---

## 1. Timeline & Execution Sprint Bottleneck

- **What happened:** Between Dec 5 and Dec 10, iterative experiments moved systematically from `0.8B` zero-shot (`0.3507`) -> `0.8B` LoRA (`0.4681`) -> `4B` zero-shot (`0.5403`) -> `4B` LoRA (`0.6107`) -> `4B+0.8B` ensemble (`0.6208` grid / `0.6124` equal).
- **The Dec 12 crunch:** On **Dec 12 at 20:47** (~3 hours 13 minutes before the Stage 1 close at midnight), we finished building the unified multi-mode pipeline [`pipeline/Onneshon_Final_Offline_VQA.ipynb`](../pipeline/Onneshon_Final_Offline_VQA.ipynb) and split execution into a 4-member parallel playbook (`team_1_arpon` through `team_4_mehedyk`).
- **Outcome:** Only `team_2_zisa678`'s **Qwen3.5-9B NF4 QLoRA** (`notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb`) completed at **23:40 on Dec 12**, posting our highest single-model score (**`0.6258` dev accuracy**) with just ~20 minutes left before cutoff — too late to run the `~45–55 min` multi-model calibration (`02_mehedyk_calibrate.ipynb`) and final ensemble inference (`03_mehedyk_FINAL_infer_ensemble.ipynb`).
- **Parallel effort fragmentation:** Simultaneously, an alternate modular 9-notebook scaffold targeting `Qwen/Qwen2.5-VL-3B-Instruct` ([`experiments/qwen25_vl_scaffold/`](../experiments/qwen25_vl_scaffold/)) had completed local preprocessing/split/model-selection artifacts (Phases 2–5), but Phases 6–8 remained `PENDING_KAGGLE_EXECUTION` because it assumed `bitsandbytes` and `qwen_vl_utils` were preinstalled and was never staged/run on Kaggle T4 GPUs.
- **Lesson:** Freeze the multi-account staging + validation pipeline at least **24–36 hours before** deadline so the final day is reserved purely for calibration, full-train/K-fold inference, and submission verification.

---

## 2. Under-Utilized Training Data & Noisy Single-Split Validation

- **80% training ceiling:** Every validated checkpoint (`0.8B`, `4B`, `9B`) trained only on the `fit` split (`2,380` rows), leaving `596` labeled examples (`20%` of the entire dataset) unused during final training.
- **High validation variance (`n = 596`):** At `n = 596`, `1 SE ≈ sqrt(0.25 / 596) ≈ 2.05` percentage points. This noise floor directly affected decisions: in `07_phase4_ensemble_executed.ipynb`, the `0.7/0.3` blend beat equal `0.5/0.5` (`0.6208` vs `0.6124`), yet our `MIN_GAIN_OVER_EQUAL = 0.015` guard rejected it and submitted `0.5/0.5` (`0.6124`).
- **Built but unrun:** `Onneshon_Final_Offline_VQA.ipynb` already implements both `MODE="full_train"` (`2,976` rows) and `MODE="kfold_train"` + `MODE="oof_report"` (5-fold stratified CV across all `2,976` rows, cutting `1 SE` down to `~0.92` pts and yielding a 5-fold ensemble at inference). Neither was executed due to time/GPU quota limits.

---

## 3. Incomplete Layer Coverage & Training Dynamics in Qwen3.5

### A. Untargeted GatedDeltaNet & Multimodal Merger in `0.8B` and `4B`
Qwen3.5 uses a **3:1 hybrid GatedDeltaNet + GQA** architecture:
- In `04_phase2_qwen35_08b_lora_executed.ipynb` (`0.8B`) and `06_phase3_qwen35_4b_lora_executed.ipynb` (`4B`), LoRA targeted only the `7` standard transformer suffixes (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- That left **`90` GatedDeltaNet layers** (`0.8B`) and **`120` GatedDeltaNet layers** (`4B` — `in_proj_qkv, in_proj_z, out_proj, in_proj_a, in_proj_b`: 24 each) **completely frozen**, along with the **vision-language merger** (`visual.merger`)!
- When we finally enabled `TARGET_GDN=True`, `TARGET_GDN_SMALL_GATES=True`, and `TARGET_MERGER=True` on **`Qwen3.5-9B`** (`08_phase5_qwen35_9b_qlora_executed.ipynb`), all `250` modules (`merger: 2, gdn_core: 72, gdn_gates: 48, language: 128`) trained stably in 4-bit NF4 with `0` GradScaler skips and hit `0.6258` in **1 epoch**. We never got to re-run `4B` with this fix (`team_1_arpon/01_arpon_validate_q4_512px.ipynb`).

### B. Early Epoch Cutoffs & `fp16` `GradScaler` Fix
- `4B` LoRA stopped after `2` epochs (`ep1: 0.6007 -> ep2: 0.6124` on `perm1`) while accuracy was still rising.
- `9B` QLoRA stopped after `1` epoch (`train_loss=1.0099`, `95.7 min`) to stay under the Stage 1 clock.
- In `0.8B` and `4B` LoRA runs, PyTorch logged `Detected call of lr_scheduler.step() before optimizer.step()` whenever `GradScaler` (`init_scale=32768`) hit `fp16` overflow and decayed down to `16`. We fixed this in `Onneshon_Final_Offline_VQA.ipynb` (`INIT_SCALE=16.0` + `opt.register_step_post_hook` gating `sched.step()`), achieving `skips=0` on `9B`.
- Experimental flags already implemented in `Onneshon_Final_Offline_VQA.ipynb` — `USE_RSLORA` (rank-stabilized LoRA), `USE_DORA` (Weight-Decomposed LoRA), and `TARGET_VISION` (adapting upper ViT blocks for Bangla text/emblems) — were never benchmarked.

---

## 4. Visual Resolution & Unused `T4` VRAM Headroom

From EDA (`docs/COMPETITION_AND_ENV.md`), competition images are predominantly `1200×800` (`807` train images), `1200×799` (`440`), and `1200×675` (`382`).
- `0.8B` and `4B` ran at `MAX_IMAGE_SIDE = 448` (`4B` LoRA peaked at only **`9.4 / 16.0 GiB`** VRAM).
- `9B` NF4 ran at `512px` and peaked at only **`8.53 / 16.0 GiB`** VRAM (`7.37 GiB` loaded weights).
- **Nearly `6.5–7.5 GiB` of T4 VRAM sat idle!** Downsampling a `1200×800` photo to `448×298` blurs fine-grained visual evidence critical in Bangladeshi VQA (Bangla signage, vehicle plates, denomination numerals on taka notes, architectural inscriptions, leaf/fruit textures).
- Raising `MAX_IMAGE_SIDE` to `640`–`896px` or adding a **multi-crop TTA** (full thumbnail + high-res center crop) was directly feasible within T4 memory.
- Also note a minor patch-grid detail in `Onneshon_Final_Offline_VQA.ipynb`: `encode_batch` used `factor = 32` for patch rounding on all Qwen models, even though its own comment noted `Qwen3-VL` (`qvl8`) uses `28`-pixel merged patch alignment (`factor` should branch on `model_type`).

---

## 5. Inference Bottlenecks: Prefix KV-Caching & Linear-Attention Kernels

Our `4B LoRA` test inference (`3,947` rows, `n_perm=5`, dual-GPU) took `51.0 min` (`2.15 h` projected for `10,000` Stage 2 samples — leaving nearly **10 hours** of the `12h` budget unused!). Yet we could have run far more models in those `2.15` hours if we had optimized two bottlenecks:

1. **Redundant Image + Question Re-encoding (`5×` compute waste):**
   In `score_block`, `n_perm=5` ran `encode_batch` and the full ViT + ~300-token prefix forward pass **5 separate times per question**, even though the image and `question_bn` never change across option rotations!
   - **Fix:** Split the forward pass into (a) one shared prefill of `[<image> + INSTR + question_bn]` producing `past_key_values`, followed by (b) 5 cheap suffix-only evaluations over just the rotated options `A..E` (`~40–60` tokens). That alone yields an estimated `3×–4×` inference speedup at `n_perm=5`.
2. **Pure-PyTorch Reference Kernel Fallbacks:**
   Every Qwen3.5 log showed:
   ```text
   `causal_conv1d_fn` is falling back to its reference PyTorch implementation...
   `chunk_gated_delta_rule` is falling back to its reference PyTorch implementation...
   ```
   Staging offline prebuilt wheels for `causal_conv1d` and `flash-linear-attention` matching Kaggle's `Python 3.13 + CUDA 13.0` (or balancing the ensemble with pure-GQA architectures like `Qwen3-VL-8B` and `InternVL3.5-8B` that do not incur GatedDeltaNet Python-loop overhead) would have slashed training and inference wall-clock time.

---

## 6. True Cross-Family Ensembling & Calibration

- **Same-family pairing limitation:** In `07_phase4_ensemble_executed.ipynb`, our only submitted ensemble combined `Qwen3.5-4B LoRA` (`0.6107`) with `Qwen3.5-0.8B LoRA` (`0.4681`). Despite low agreement (`0.503`), the `14.26`-point accuracy gap meant blending `0.5/0.5` added only `+0.17` pts over `4B` alone (`0.6124`), while `0.7/0.3` reached `0.6208` (`+1.01` pts).
- **Untapped cross-family diversity:** `Onneshon_Final_Offline_VQA.ipynb` already wired loaders and processor handling for **`Qwen/Qwen3-VL-8B-Instruct`** (`qvl8`, pure ViT + GQA architecture) and **`OpenGVLab/InternVL3_5-8B-HF`** (`intern8`, tiled 448px ViT + Qwen LM). Combining `Qwen3.5-9B` + `Qwen3.5-4B` + `Qwen3-VL-8B` + `InternVL3.5-8B` with cross-fitted temperature calibration (`calibrate` mode) would ensemble genuinely distinct visual encoders and pretraining priors.
- **Contextual / PMI Debiasing:** Beyond cyclic rotation (`n_perm=5`), subtracting a scaled image-free/question-free option prior (`log P(y | I, Q, O) - alpha * log P(y | O)`) helps remove residual semantic option priors (e.g., models favoring longer or more frequent Bangla phrases).

---

## 7. Domain Opportunities: Bangla Cultural RAG, OCR, Prompting & Error Analysis

- **Bangla Cultural Knowledge Base (Offline RAG):** Competition Rule 2 explicitly allowed offline knowledge bases and cultural glossaries. Reviewing the dataset domain (Bangladeshi national emblems, fruit cultivars by district like Dinajpur litchi, monuments/architects like Mirpur Martyred Intellectuals Memorial and Syed Mainul Hossain, regional waterfalls, and religious/cultural festivals like Ramadan/Iftar) shows many questions require **connecting visual recognition to Bangladeshi cultural facts**. A compact offline Bangla encyclopedia/entity glossary matched via lightweight BM25 or visual-keyword lookup could directly rescue knowledge-bound misses.
- **Unbenchmarked Prompt & OCR Hooks:** Both `INSTR["en"]`, `INSTR["culture"]` (Bangladeshi cultural framing), and `STAGE_OCR` (offline `tesseract` `ben+eng` extraction) were built into `Onneshon_Final_Offline_VQA.ipynb` (`cell 6`), yet `PROGRESS.md` confirms prompt engineering (`Task #4`) and OCR augmentation were never benchmarked on `dev`.
- **Zero Error Taxonomy:** Although dev `.npy` log-probs were saved for every model, we never ran a confusion/error breakdown across question categories (scene-text reading vs. cultural facts vs. counting/attributes vs. near-miss distractor options) to guide Stage 1 iterations.
- **Training-Time Augmentation:** Randomizing option permutations (`1` permutation per sample per epoch) helped cure letter bias, but training with image augmentations (mild aspect-preserving crops/color jitter), label smoothing ablation (`0.0` vs `0.02` vs `0.05`), or contrasting hard negatives across the `98` repeated question templates (`179` duplicate `question_bn` texts) was never explored.
