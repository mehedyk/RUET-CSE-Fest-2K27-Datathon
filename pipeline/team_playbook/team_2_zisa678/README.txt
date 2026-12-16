TEAM MEMBER 2: Zisa678 — Qwen3.5-9B (NF4 QLoRA or Zero-Shot Fallback)
=======================================================================
Start Notebook 01 IMMEDIATELY at T=0:00!

Step 1: 01_zisa678_stage_q9_and_bnb.ipynb (~15-20 min)
- Kaggle Settings: Accelerator = None (CPU) | Internet = ON
- Add Input: none required
- Action: "Save Version -> Save & Run All".
- When finished: Output tab -> "New Dataset" -> name it `onneshon-q9-stage` and share with teammates.

Step 2: 02_zisa678_smoketest_q9_16.ipynb (~4 min interactive check)
- Start a NEW session: Accelerator = GPU T4 x2 | Internet = OFF
- Add Input:
  1. Competition dataset (ruet-cse-fest-2-k-27-datathon)
  2. `onneshon-q9-stage`
- Action: Run All interactively to confirm `BNB NF4 CUDA probe passed` and zero OOM on T4.

Step 3A (if Step 2 passes without OOM): 03_zisa678_train_q9_ep1.ipynb (~65-75 min)
- Same inputs & settings (`GPU T4 x2`, Internet = OFF).
- Action: "Save Version -> Save & Run All".
- When finished (before T=1:45): Output tab -> "New Dataset" -> name it `onneshon-q9-v2` and share.

Step 3B (ONLY if Step 2 OOMs): 04_zisa678_FALLBACK_zeroshot_q9.ipynb (~12 min)
- Same inputs & settings (`GPU T4 x2`, Internet = OFF).
- Action: "Save Version -> Save & Run All" -> save Output as `onneshon-q9-v2` (provides zero-shot q9_dev.npz).
