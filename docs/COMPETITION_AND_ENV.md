# Competition Specification, Dataset EDA & Kaggle Environment

Reference documentation for the **অন্বেষণ (Onneshon) | RUET CSE Fest 2K27 AI Datathon** (`ruet-cse-fest-2-k-27-datathon`).

---

## 1. Competition Format & Constraints

- **Host:** Department of Computer Science & Engineering, Rajshahi University of Engineering & Technology (RUET), presented by Pubali Bank PLC.
- **Task:** 5-choice Bangla Visual Question Answering (`A`–`E`, single gold label per sample).
- **Metric:** Top-1 Accuracy (`submission.csv` with `id,answer` matching `sample_submission.csv` order).
- **Stages:**
  - **Stage 1 — Online Qualifier (5–12 December 2026):** `3,947` test samples split ~50/50 between Public and Private Leaderboards; top 20 compliant teams qualify.
  - **Stage 2 — Onsite Final (1 January 2027, Dept. of CSE, RUET):** Frozen model evaluation on an unseen hidden test set (`<= 10,000` samples), technical approach paper, reproducible Kaggle artifacts, and onsite presentation/Q&A.
- **Hard Execution Rules:**
  - **100% Offline Inference:** No internet access (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), no external AI APIs (OpenAI, Gemini, Claude, OpenRouter, hosted inference endpoints), no online search, no reverse-image search, no manual labeling, no ID-hardcoding.
  - **Compute Budget:** Complete inference pipeline (model loading, preprocessing, optional offline retrieval, prediction, `submission.csv` creation) must run on Kaggle **`2 × NVIDIA Tesla T4` (16 GB VRAM each)** within a single **12-hour** session.
  - **Model Evolution:** Stage 2 frozen solution must be a documented evolution of the qualifying Stage 1 solution.
  - **Stage 2 Judging Rubric:** Public LB (10%), Private LB (20%), Hidden Test Set (30%), Technical Innovation/Insights/Rigor (15%), Onsite Presentation & Q&A (15%), Paper Clarity & Reproducibility (10%).

---

## 2. Dataset & Executed EDA Summary

Verified in [`notebooks/01_eda_executed.ipynb`](../notebooks/01_eda_executed.ipynb) and [`experiments/qwen25_vl_scaffold/artifacts/phase2/preprocessing_report.json`](../experiments/qwen25_vl_scaffold/artifacts/phase2/preprocessing_report.json):

| Split / Metric | Train (`train.jsonl`) | Test (`test.jsonl`) |
| --- | --- | --- |
| Total Examples | `2,976` | `3,947` |
| Missing / Invalid Rows | `0` | `0` |
| Duplicate IDs | `0` | `0` |
| Unique Images / SHA-256 Duplicates | `2,976` / `0` exact duplicates | `0` invalid images |
| Questions per Image | `1.0` (exact 1-to-1) | — |
| Cross-Split Exact Image Matches | `0` | `0` |

### Key Data Insights
1. **Unicode Normalization Bug Hazard:** `1,070 / 2,976` (`35.95%`) training `question_bn` strings were **non-NFC Unicode**. Normalizing with `unicodedata.normalize("NFC", text).strip()` prevents silent subword tokenization mismatches in Bangla.
2. **Label Balance (`train.jsonl`):**
   - `A`: `642` (`21.57%`)
   - `B`: `618` (`20.77%`)
   - `C`: `600` (`20.16%`)
   - `D`: `604` (`20.30%`)
   - `E`: `512` (`17.20%`)
3. **Question & Option Lengths:**
   - Question length: mean `38.55` chars (`min=7, max=159`), mean `6.19` words (`min=2, max=23`).
   - Duplicate `question_bn` texts: `179` (`98` repeated question templates, e.g. district/landmark identification templates).
   - Option lengths: balanced across slots `A`–`E` (mean `15.35–15.73` chars) and across correct answer letters (mean `15.80–16.43` chars) — no length-shortcut leakage.
4. **Image Characteristics:**
   - Aspect ratios (train): mean `1.57` (`min=0.43, median=1.50, max=4.39`); most common resolutions include `1200×800` (`807`), `1200×799` (`440`), `1200×675` (`382`), `1000×563` (`294`), `800×500` (`109`), `1200×900` (`106`).
   - Formats (train): `JPEG=2,952`, `WEBP=19`, `PNG=4`, `GIF=1`.
   - Color modes (train): `RGB=2,973`, `RGBA=2`, `P=1` (palette transparency triggered PIL warnings unless alpha-composited onto a white RGB background after EXIF transposition).
5. **Reasoning Domain:** Bangladeshi heritage, memorials/monuments, local cultivars/produce, regional geography (districts/waterfalls/rivers), flora & fauna, religious/cultural festivals, and Bangla scene text.

### Canonical Holdout Split (`SEED = 42`)
- **Strategy:** `StratifiedShuffleSplit` (`80/20` stratified on `answer`, `random_state=42`).
- **Fit (`train`)**: `2,380` rows (`79.97%`).
- **Dev (`val`)**: `596` rows (`20.03%`).
- **Statistical Noise Floor:** At `n = 596`, `1 SE ≈ sqrt(0.25 / 596) ≈ 2.05` percentage points — any dev gain `< 2` pts is within 1 standard error unless paired with NLL improvement or multi-fold validation.

---

## 3. Verified Kaggle Hardware & Software Environment

Probed directly on Kaggle (`dockerImageVersionId: 28755`):

- **Hardware:** `2 × NVIDIA Tesla T4` (16 GB VRAM each, compute capability `7.5`, **`fp16` only — no native `bf16`**).
- **Python / PyTorch:** Python `3.13.16`, PyTorch `2.11.0+cu130` (`CUDA 13.0`).
- **Preinstalled Core Libraries:**
  - `transformers 5.20.2` (native support for `qwen3_5`, `qwen3_5_moe`, `qwen3_vl`, `qwen2_5_vl`, `qwen3`, etc.)
  - `accelerate 1.15.0`
  - `peft 0.21.2`
  - `timm 1.0.30`
  - `safetensors 0.8.0`
  - `PIL 13.0.0`
  - `torchao 0.10.0` *(triggers `peft` ImportError unless masked)*
- **NOT Preinstalled:** `bitsandbytes`, `qwen_vl_utils`, `causal_conv1d`, `flash-linear-attention`.

### Two Critical Kaggle Operational Pitfalls Solved
1. **`peft 0.21.2` + `torchao 0.10.0` Import Crash:** Importing `peft` on this Kaggle image raises `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`. Setting `sys.modules["torchao"] = None` **before** importing `peft` or `transformers` resolves it cleanly.
2. **`/kaggle/input` FUSE Mount Bottleneck:** Loading multi-gigabyte `safetensors` shards directly from `/kaggle/input` via memory-mapped reads stalled `Qwen3.5-4B` loading to ~2 hours. Copying sequentially with 4 threads and 64 MB read buffers to `/tmp` (`fast_copy`) copied `8.7 GB` (`4B`) in **`54s`** (loaded in `7s`) and `18.00 GiB` (`9B`) in **`95.9s`**.

---

## 4. Staged Offline Kaggle Artifacts & Notebook Map

| Staged Kaggle Dataset (`mehedyk`) | Contents |
| --- | --- |
| `mehedyk/qwen3-5-0-8b-weights` | `Qwen/Qwen3.5-0.8B` (`rev 2fc06364715b967f1860aea9cf38778875588b17`, `853M` params) |
| `mehedyk/qwen3-5-4b-weights` | `Qwen/Qwen3.5-4B` (`8.7 GB`, `4,539M` params) |
| `mehedyk/onneshon-q9-stage` | `Qwen/Qwen3.5-9B` (`18.00 GiB`, `9.45B` total params) + offline `bitsandbytes==0.49.2` wheel |

### Repository Notebook Index

| Clean Repo Path | Original Kaggle / Workspace Name | Status & Outcome |
| --- | --- | --- |
| [`notebooks/00_starter_official.ipynb`](../notebooks/00_starter_official.ipynb) | `starter-notebook-ruet-cse-fest-ai-datathon-2k27.ipynb` | Organizer baseline template |
| [`notebooks/01_eda_executed.ipynb`](../notebooks/01_eda_executed.ipynb) | `01-onneshon-dataset-analysis-eda.ipynb` | Executed EDA on Kaggle |
| [`notebooks/02_stage_hf_weights_executed.ipynb`](../notebooks/02_stage_hf_weights_executed.ipynb) | `notebook3500e5d216.ipynb` | Executed HF weight snapshot downloader |
| [`notebooks/03_phase1_qwen35_08b_baseline_executed.ipynb`](../notebooks/03_phase1_qwen35_08b_baseline_executed.ipynb) | `notebookc3f624ec90 (1).ipynb` | `0.3507` dev / **`0.381965` Public LB** |
| [`notebooks/04_phase2_qwen35_08b_lora_executed.ipynb`](../notebooks/04_phase2_qwen35_08b_lora_executed.ipynb) | `notebookf867f11e7c (2).ipynb` | `0.4681` dev (`perm5`) |
| [`notebooks/05_phase3_qwen35_4b_zeroshot_executed.ipynb`](../notebooks/05_phase3_qwen35_4b_zeroshot_executed.ipynb) | `fork-of-02-onneshon-phase1-qwen35-08b-basel-c8802b.ipynb` | `0.5403` dev (`perm5`) |
| [`notebooks/06_phase3_qwen35_4b_lora_executed.ipynb`](../notebooks/06_phase3_qwen35_4b_lora_executed.ipynb) | `notebook93cbdb5f4c (1).ipynb` | `0.6107` dev (`perm5`) / `0.6124` (`ep2 perm1`) |
| [`notebooks/07_phase4_ensemble_executed.ipynb`](../notebooks/07_phase4_ensemble_executed.ipynb) | `notebook285c17ded6.ipynb` | `0.6208` grid / `0.6124` equal dev |
| [`notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb`](../notebooks/08_phase5_qwen35_9b_qlora_executed.ipynb) | `notebook8e587dffc6.ipynb` | **`0.6258` dev** (`9B` NF4 QLoRA, 1 ep) |
| [`pipeline/Onneshon_Final_Offline_VQA.ipynb`](../pipeline/Onneshon_Final_Offline_VQA.ipynb) | `Onneshon_Final_Offline_VQA.ipynb` | Unified Stage 1 -> 2 multi-mode pipeline |
