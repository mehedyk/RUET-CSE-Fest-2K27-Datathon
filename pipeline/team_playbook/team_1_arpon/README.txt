TEAM MEMBER 1: Arpon Sarkar Choity — Improved Qwen3.5-4B (512px, GatedDeltaNet + Merger LoRA)
====================================================================================================
Time estimate: ~90-100 minutes (2 epochs + dev eval). Start IMMEDIATELY at T=0:00.

Notebook: 01_arpon_validate_q4_512px.ipynb
- Kaggle Settings: Accelerator = GPU T4 x2 | Internet = OFF
- Add Input:
  1. Competition dataset (ruet-cse-fest-2-k-27-datathon)
  2. mehedyk/qwen3-5-4b-weights
- Action: Click "Save Version -> Save & Run All (Commit)".
- When finished:
  1. Check the log for `q4 dev: acc=...` (compare vs old 4B 0.6107 / ensemble 0.6208).
  2. Open Output tab -> click "New Dataset" -> name it `onneshon-q4-v2` and share with teammates.
