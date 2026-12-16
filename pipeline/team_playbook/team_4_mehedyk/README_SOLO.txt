SOLO 3-HOUR PLAYBOOK (1 Kaggle Account: mehedyk)
================================================
Goal: Ensemble a NEW Qwen3.5-9B model with your EXISTING 4B LoRA (0.6107) and 0.8B LoRA (0.4681)
without wasting time retraining 4B or missing the deadline.

T = 0:00 (Start BOTH CPU + GPU at the exact same time):
1. [CPU, Internet ON, ~15-20 min] Run `team_2_zisa678/01_zisa678_stage_q9_and_bnb.ipynb`
   -> Save Output as Dataset `onneshon-q9-stage`.
2. [GPU T4 x2, Internet OFF, ~4 min] While q9 downloads on CPU, run `team_4_mehedyk/00_solo_validate_q4_legacy.ipynb`
   (Inputs: competition data + `mehedyk/qwen3-5-4b-weights` + your old 4B adapter dataset)
   -> Save Output as Dataset `onneshon-q4-dev`.
3. [GPU T4 x2, Internet OFF, ~6 min] Immediately run `team_4_mehedyk/01_mehedyk_validate_q08_legacy.ipynb`
   (Inputs: competition data + `mehedyk/qwen3-5-0-8b-weights` + your old 0.8B adapter dataset)
   -> Save Output as Dataset `onneshon-q08-dev`.

   *(Optional check: If Kaggle lets you run a 2nd GPU commit in parallel without queuing, also launch
   `team_1_arpon/01_arpon_validate_q4_512px.ipynb` on the 2nd GPU slot! If it queues behind your 1st GPU job, CANCEL it.)*

T = 0:20 (As soon as `onneshon-q9-stage` finishes):
4. [GPU T4 x2, Internet OFF, ~4 min interactive] Run `team_2_zisa678/02_zisa678_smoketest_q9_16.ipynb`
   (Inputs: competition data + `onneshon-q9-stage`)
   - If PASSES without OOM: Run `team_2_zisa678/03_zisa678_train_q9_ep1.ipynb` (~65-75 min, **Save & Run All**)
     -> Save Output as Dataset `onneshon-q9-v2`.
   - If OOMs: Immediately run `team_2_zisa678/04_zisa678_FALLBACK_zeroshot_q9.ipynb` (~12 min, **Save & Run All**)
     -> Save Output as Dataset `onneshon-q9-v2`.

T = 1:45 (HARD CUTOFF — even if you want extra safety, stop training by T=1:50):
5. [CPU, Internet OFF, ~10 sec] Run `team_4_mehedyk/02_mehedyk_calibrate.ipynb`
   (Inputs: competition data + `onneshon-q4-dev` [or `onneshon-q4-v2` if done] + `onneshon-q08-dev` + `onneshon-q9-v2`)
   -> Save Output (`calibration.json`) as Dataset `onneshon-cal`.
6. [GPU T4 x2, Internet OFF, ~35-45 min] Run `team_4_mehedyk/03_mehedyk_FINAL_infer_ensemble.ipynb`
   (Inputs: competition data + `4B` weights + `0.8B` weights + `onneshon-q9-stage` + your old 4B adapter [or `onneshon-q4-v2`] + old 0.8B adapter + `onneshon-q9-v2` + `onneshon-cal`)
   -> Submit `/kaggle/working/submission.csv`!
