# RUET CSE Fest 2K27 — Onneshon AI Datathon (Bangla VQA)

Multiple-choice Bangla Visual Question Answering (`A`–`E`) pipeline for the **RUET CSE Fest 2K27 — Onneshon Datathon**.

## Repository Structure

```text
├── AGENT.md
├── README.md
├── docs/
│   └── RUET_CSE_Fest_2k27_AI_Datathon_Rulebook.md
├── notebook/
│   ├── starter-notebook-ruet-cse-fest-ai-datathon-2k27.ipynb
│   ├── 01-onneshon-dataset-analysis-eda.ipynb
│   ├── 02-onneshon-dataset-cleaning-preprocessing.ipynb
│   ├── 03-onneshon-train-validation-split.ipynb
│   ├── 04-onneshon-model-research-selection.ipynb
│   ├── 05-onneshon-model-dataset-preparation.ipynb
│   ├── 06-onneshon-model-fine-tuning.ipynb
│   ├── 07-onneshon-model-evaluation-optimization.ipynb
│   ├── 08-onneshon-test-inference-submission.ipynb
│   └── 09-onneshon-final-project-report.ipynb
└── artifacts/
    ├── phase2/   # Cleaning & image integrity reports
    ├── phase3/   # Stratified 80/20 split reports & plots
    ├── phase4/   # Model comparison & selected QLoRA config
    └── phase5/   # Prompt formatting & label mapping
```

## Pipeline Summary

1. **Phase 1–2 (EDA & Cleaning):** Verified `2,976` training and `3,947` test examples with `0` missing values, `0` invalid images, and `0` duplicate image SHA-256 hashes. Normalized Bangla Unicode (NFC) without deleting records.
2. **Phase 3 (Train–Validation Split):** Created a reproducible, zero-leakage 80/20 stratified split (`2,380` train / `596` validation, `random_state=42`).
3. **Phase 4–5 (Model Selection & Data Prep):** Selected `Qwen/Qwen2.5-VL-3B-Instruct` with **4-bit NF4 QLoRA** (`float16`, `r=16`, `max_image_side=448`) optimizing 5-way next-token logit Cross-Entropy over `A`–`E`.
4. **Phase 6–8 (Kaggle GPU Training, Evaluation & Inference):** Designed for Kaggle 2× NVIDIA T4 GPUs (`nvidiaTeslaT4`), saving the best LoRA adapter by validation accuracy, generating error analysis, and validating `submission.csv` against `sample_submission.csv`.

## Reproducing on Kaggle

1. Attach the competition dataset (`train.jsonl`, `test.jsonl`, `sample_submission.csv`, `images/`) in Kaggle.
2. Enable **GPU T4** (`nvidiaTeslaT4`).
3. Run `02` -> `03` -> `05` -> `06` -> `07` -> `08` in order.
