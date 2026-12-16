TEAM MEMBER 3: Shah Jabir Taqi — Qwen3-VL-8B-Instruct (Cross-Family NF4 QLoRA or Zero-Shot)
===========================================================================================
Start Notebook 01 IMMEDIATELY at T=0:00!

Step 1: 01_shahjabir_stage_qvl8_and_bnb.ipynb (~15-20 min)
- Kaggle Settings: Accelerator = None (CPU) | Internet = ON
- Add Input: none required
- Action: "Save Version -> Save & Run All".
- When finished: Output tab -> "New Dataset" -> name it `onneshon-qvl8-stage` and share with teammates.

Step 2: 02_shahjabir_smoketest_qvl8_16.ipynb (~4 min interactive check)
- Start a NEW session: Accelerator = GPU T4 x2 | Internet = OFF
- Add Input:
  1. Competition dataset (ruet-cse-fest-2-k-27-datathon)
  2. `onneshon-qvl8-stage`
- Action: Run All interactively to confirm `BNB NF4 CUDA probe passed` and zero OOM on T4.

Step 3A (if Step 2 passes without OOM): 03_shahjabir_train_qvl8_ep1.ipynb (~60-70 min)
- Same inputs & settings (`GPU T4 x2`, Internet = OFF).
- Action: "Save Version -> Save & Run All".
- When finished (before T=1:45): Output tab -> "New Dataset" -> name it `onneshon-qvl8-v2` and share.

Step 3B (ONLY if Step 2 OOMs): 04_shahjabir_FALLBACK_zeroshot_qvl8.ipynb (~12 min)
- Same inputs & settings (`GPU T4 x2`, Internet = OFF).
- Action: "Save Version -> Save & Run All" -> save Output as `onneshon-qvl8-v2` (provides zero-shot qvl8_dev.npz).
