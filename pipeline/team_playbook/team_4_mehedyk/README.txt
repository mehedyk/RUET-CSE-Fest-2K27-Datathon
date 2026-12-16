TEAM MEMBER 4: S.M. Mehedy Kawser (mehedyk) — 0.8B Eval, Calibration & Final Submission
=======================================================================================

Step 1 (Run IMMEDIATELY at T=0:00, ~6 min): 01_mehedyk_validate_q08_legacy.ipynb
- Kaggle Settings: Accelerator = GPU T4 x2 | Internet = OFF
- Add Input:
  1. Competition dataset (ruet-cse-fest-2-k-27-datathon)
  2. mehedyk/qwen3-5-0-8b-weights
  3. Your existing 0.8B LoRA output dataset (containing `adapter_best/`)
- Action: "Save Version -> Save & Run All" -> Save Output as `onneshon-q08-dev`.

Step 2 (At T=1:45 HARD CUTOFF — ~10 sec): 02_mehedyk_calibrate.ipynb
- Do NOT wait past T=1:50 for unfinished runs! Use whichever models finished.
- Kaggle Settings: Accelerator = None (CPU) | Internet = OFF
- Add Input:
  1. Competition dataset
  2. `onneshon-q4-v2` (from Arpon)
  3. `onneshon-q08-dev` (from Step 1)
  4. `onneshon-q9-v2` (from Zisa678, if finished)
  5. `onneshon-qvl8-v2` (from Shah Jabir, if finished)
- Action: "Save Version -> Save & Run All". Check printed `crossfit_acc` vs 0.6208.
- Save Output (`calibration.json`) as Dataset `onneshon-cal`.

Step 3 (Final Submission, ~45-55 min): 03_mehedyk_FINAL_infer_ensemble.ipynb
- Kaggle Settings: Accelerator = GPU T4 x2 | Internet = OFF
- Add Input:
  1. Competition dataset
  2. `mehedyk/qwen3-5-4b-weights` + `mehedyk/qwen3-5-0-8b-weights`
  3. `onneshon-q9-stage` (if using q9) + `onneshon-qvl8-stage` (if using qvl8)
  4. `onneshon-q4-v2` (DO NOT attach your old 4B adapter dataset!)
  5. Your existing 0.8B LoRA adapter dataset
  6. `onneshon-q9-v2` (if trained) + `onneshon-qvl8-v2` (if trained)
  7. `onneshon-cal` (`calibration.json`)
- Action: "Save Version -> Save & Run All".
- When done: Check log for `VALID submission /kaggle/working/submission.csv rows 3947` -> click Submit!
