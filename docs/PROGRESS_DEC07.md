> **Archival Snapshot (2026-12-07):** Historical Phase 1 progress log preserved from mid-competition. For final verified results across all phases (`0.3507 -> 0.6258` dev), see [`README.md`](../README.md) and [`COMPETITION_AND_ENV.md`](COMPETITION_AND_ENV.md) (which maps original Kaggle notebook names like `notebookc3f624ec90 (1).ipynb` to `notebooks/`).

# Onneshon (RUET CSE Fest 2k27 AI Datathon) — Model Development Progress

**Owner:** S.M. Mehedy Kawser (`mehedyk`) — Primary Responsibility: Model Development  
**Team:** Arpon Sarkar Choity (Leader), Zisa678, Shah Jabir Taqi, S.M. Mehedy Kawser  
**Last Updated:** 2026-12-07

---

## Competition & Environment Constraints
- **Competition:** অন্বেষণ | RUET CSE Fest 2k27 Datathon (`ruet-cse-fest-2-k-27-datathon`)
- **Stage 1 Online Qualifier:** 5–12 December 2026 (Accuracy on 5-option Bangla VQA, A–E)
- **Dataset:** `2,976` labeled train / `3,947` test (hidden Stage 2 onsite test `<= 10,000` samples)
- **Inference Rules:** Must run **100% offline** (no internet, no external AI APIs) on Kaggle `2 × Tesla T4` (16 GB VRAM each) within a single **12-hour** session; final frozen model must be a documented evolution of the qualifying solution.
- **Verified Kaggle GPU T4 x2 Environment:**
  - Python `3.13.16`, PyTorch `2.11.0+cu130` (`CUDA 13.0`), `2 × Tesla T4`
  - Preinstalled `transformers 5.20.2` (includes native `qwen3_5` / `qwen3_5_text` / `qwen3_5_vision` support — no `pip install` needed offline)
  - Installed: `accelerate 1.15.0`, `peft 0.21.2`, `timm 1.0.30`, `safetensors 0.8.0`, `PIL 13.0.0`
  - **Not installed:** `bitsandbytes`, `qwen_vl_utils` (any 4-bit quantization later requires staging an offline `bitsandbytes` wheel)

---

## Assigned Tasks Checklist (from `04.txt`)

- [x] **1. Understand and analyze the Starter Notebook**
  - Reviewed `starter-notebook-ruet-cse-fest-ai-datathon-2k27.ipynb` (`Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`, `AutoModelForImageTextToText`, `enable_thinking=False`, single-pass A–E logit scoring, `sdpa`, `MAX_IMAGE_SIDE=448`).
  - Identified online-only gap in starter (`pip install transformers==5.13.0` + Hugging Face Hub download) vs Rule 3 offline requirement.
  - Extracted executed EDA outputs (`01-onneshon-dataset-analysis-eda.ipynb`): `0` missing/invalid entries, `2,976` unique images (`0` exact SHA-256 duplicates), `1,070` non-NFC `question_bn` texts, image modes `RGB: 2973, RGBA: 2, P: 1`, answer balance `A: 642 (21.57%), B: 618 (20.77%), C: 600 (20.16%), D: 604 (20.30%), E: 512 (17.20%)`.
- [x] **2. Work with the Qwen3.5-0.8B Vision Language Model** *(Offline setup & baseline inference verified)*
  - Staged `Qwen/Qwen3.5-0.8B` (`revision="2fc06364715b967f1860aea9cf38778875588b17"`) via `notebook3500e5d216.ipynb` into private Kaggle Dataset `mehedyk/qwen3-5-0-8b-weights` and shared it with teammates.
  - Verified 100% offline execution (`local_files_only=True`, `float16` on T4, `sdpa`, `enable_thinking=False`, A–E logit scoring) in `notebookc3f624ec90 (1).ipynb` with zero errors and no `fp16` overflow (`5.1 min` weight load, `853M` params).
- [x] **3. Develop and evaluate the Zero-shot Baseline** *(Completed & submitted)*
  - Ran `DEBUG_N = 64` smoke test (`notebookc3f624ec90.ipynb`, `15m 39s`) and full offline baseline (`notebookc3f624ec90 (1).ipynb`, `42.5 min` total) on Kaggle `02-onneshon-phase1-qwen35-08b-baseline` v2.
  - Evaluated on fixed `split_ids.json` (`fit=2,380`, `dev=596`): Majority `'A'` (`0.2164`), `text_only` (`0.2517`), `image_base` (`0.3389`), `image_perm5` (`0.3507`).
  - Generated `submission.csv` (`3,947` test samples, `30.7 min`, `0.467 s/q`, `1.30 h` projected for 10k) and submitted to Kaggle: **Public LB `0.381965`** (Rank #107 on 1st submission).
- [ ] **4. Perform Prompt Engineering** *(Upcoming — Phase 2)*
  - Hook present (`bn_starter` vs `en` in `INSTR`), not yet benchmarked.
  - Planned: Bangla vs English instructions, Bangladeshi cultural system prompt, option formatting.
- [ ] **5. Experiment with different VLM configurations** *(In progress — Phase 1 rotation done; Phases 2–4 pending)*
  - Verified `n_perm=5` option rotation improves dev (`0.3389 -> 0.3507`) and eliminates `'B'` position bias (`319/596 -> 105/596`).
  - Pending: image resolution (`MAX_IMAGE_SIDE` / pixel bounds), batch size, LoRA fine-tuning (`peft`), and larger/4-bit checkpoints.
- [ ] **6. Optimize the inference pipeline** *(Partial — ~40%)*
  - Verified offline single-pass logit scoring (`logits_to_keep=1, use_cache=False`), `sdpa`, `fp16`, NFC normalization, and `1.30 h` 10k projection (well under 12h limit).
  - Remaining: utilize both T4 GPUs (currently single-GPU), set explicit `MODEL_DIR` to skip `/kaggle/input` scan (`~32s`), profile batching/resolution speed-ups.
- [ ] **7. Integrate the final model and manage the team's technical workflow** *(In progress — ~30%)*
  - Shared `qwen3-5-0-8b-weights` dataset and `02-onneshon-phase1-qwen35-08b-baseline` notebook privately with all 3 teammates; saved `split_ids.json`, `.npy` log-probs, and `dev_results.csv` for apples-to-apples ensembling.
  - Remaining: sync teammate pipelines, maintain experiment log, ensemble models, and choose the final Kaggle submission.

---

## Expected Deliverables

- [x] **Baseline Notebook** — Completed and verified 100% offline in `notebookc3f624ec90 (1).ipynb` (`02-onneshon-phase1-qwen35-08b-baseline` v2): `dev_acc = 0.3507`, **Public LB `0.381965`**.
- [ ] **Improved Inference Pipeline** — Pending Phases 2–4 (prompt/config tuning, dual-T4 parallelism, LoRA/ensemble).
- [ ] **Final Model Integration** — Pending final stage.

---

## Immediate Next Steps

1. Sync with teammates on their experiments and ensure everyone validates on `split_ids.json` (`fit=2,380`, `dev=596`) and saves `(N, 5)` `.npy` log-probs.
2. Receive and review Claude's Phase 2 (prompt/resolution experiments) and Phase 3 (LoRA fine-tuning on `2,380` `fit` samples) notebook.
3. Pin `MODEL_DIR = "/kaggle/input/datasets/mehedyk/qwen3-5-0-8b-weights/qwen3_5_0_8b"` in future notebooks to skip `rglob` scanning (`~32s`).

---

## Experiment Results Log

| Run | Model / Config | Dev Acc | `sec/q` | 10k Projection | Public LB | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Majority prior | `fit_rows` mode (`'A'`) | `0.2164` | - | - | - | Chance = `0.2000` (`dev=596`) |
| `text_only` | Qwen3.5-0.8B (no image, `n_perm=1`) | `0.2517` | `0.031` | - | - | Heavy `'B'` bias (`A:70, B:399, C:108, D:16, E:3`) |
| `image_base` | Qwen3.5-0.8B (`n_perm=1`, 448px) | `0.3389` | `0.094` | - | - | `+8.72` pts from image; `'B'` bias (`A:43, B:319, C:145, D:60, E:29`) |
| `image_perm5` | Qwen3.5-0.8B (`n_perm=5`, 448px) | `0.3507` | `0.453` (dev) / `0.467` (test) | `1.30 h` | `0.381965` | Cured position bias (`A:133, B:105, C:129, D:109, E:120`*); test `812/815/756/775/789` |

*\*`E:120` in `image_perm5` dev counts computed from `596 - (133 + 105 + 129 + 109)` because pandas truncated `'E'` display in notebook output.*

---

## Key Workspace Files
- `01.txt`, `02.txt`, `04.txt` — Competition overview, rules, dataset schema, team & role details
- `01-onneshon-dataset-analysis-eda.ipynb` — Executed EDA notebook with outputs
- `starter-notebook-ruet-cse-fest-ai-datathon-2k27.ipynb` — Official organizer starter notebook
- `notebook3500e5d216.ipynb` — One-time Hugging Face snapshot downloader for `qwen3-5-0-8b-weights`
- `onneshon_phase1_baseline.ipynb` — Clean offline Phase 1 baseline template
- `notebookc3f624ec90.ipynb` — Executed Phase 1 `DEBUG_N = 64` smoke test (`15m 39s`)
- `notebookc3f624ec90 (1).ipynb` — Executed Phase 1 full baseline (`42.5 min`, `dev=0.3507`, **Public LB `0.381965`**)
- `eda-outputs-for-claude.txt`, `kaggle-env-and-samples-for-claude.txt`, `for_claude/` — Extracted context packages
