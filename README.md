# PawsForward MY: Every Pet Can Help a Shelter Twin

*Browser-Based AI for Personalized Fundraising and Need-Aware Animal Rescue* — built for the **PetFinder.my - AI Fur Good** Kaggle Hackathon.

- **Live Public App (GitHub Pages)**: https://shang627.github.io/pawsforward-my/
- **Live PetFinder.my Drop-In Widget (`?embed=1`)**: https://shang627.github.io/pawsforward-my/?embed=1&name=Kopi&risk=53&burden=570
- **A/B/C Experiment Links**: `?group=A` (Control Donate) · `?group=B` (Photo Coach + Card) · `?group=C` (Full Shelter Twin + Milestones)
- **Public Reproducible Kaggle Notebook**: https://www.kaggle.com/code/shang627/pawsforward-my-zero-cost-multimodal-ai-fundraising

## Verified V5 Competition Metrics (`metrics_truth.json`)
- **Model 1 — Distilled Multi-Task Vision Coach (`ConvNeXt-Tiny` → `MobileNetV3-Large` ONNX, `11.93 MB`, `960-d` trained backbone)**:
  - 5-Fold `StratifiedGroupKFold(pHash)`: **`OOF RMSE = 18.49`** (vs `20.59` baseline; Fold 0 `17.91`), **12-Attribute Mean `ROC-AUC = 0.8964`**, plus 7×7 CAM heatmap.
  - Held-out 50/50 split security: **Cropped-Duplicate Recall@1%FPR = `100.0%`** (`AUC = 1.0000`), **Synthetic OOD Rejection `AUC = 1.0000`** (`threshold = 0.3193`).
- **Cross-Dataset Observational Evidence (`14,652` Real Adoption Cover Photos)**:
  - Bottom-25% Pawpularity (`≤ 33.0`): **`37.57%`** >100-day stay rate vs. Top-25% (`≥ 43.5`): **`15.74%`** (**21.83 pp** observational correlation).
- **Model 2 — Strict Nested `GroupKFold(RescuerID)` Multimodal Stay-Risk (`253.6 KB` Pure JS, OOF-Trained Raw LightGBM)**:
  - No outer-fold early stopping; no in-sample target-encoding leakage; **0** extreme `0%/100%` isotonic step artifacts.
  - Tabular + Bilingual TF-IDF Only: `AUC = 0.7581` → **V5 Multimodal Raw LightGBM (Deployed)**: **`AUC = 0.7703`**, `Brier = 0.1636`, `LogLoss = 0.4959`, **`ECE = 0.0074`** (`CatBoost V5`: **`AUC = 0.7733`**, `ECE = 0.0061`).
- **Model 3 — 1,000-Trial Repeated Subsampling Allocation & Fairness Base-Floor ($\lambda$)**:
  - Uniform Split: **`28.02%`** (5th–95th: `25.70–30.30%`, Gini `0.2423`) → **PawsForward Full (`λ=0`)**: **`48.21%`** (`44.39–51.63%`, **+20.19 pp**, injured-pet share **`+24.1%`** vs risk-only `4.10% → 5.09%`) → **Balanced Floor (`λ=0.30`)**: **`42.15%`** while cutting Gini **`0.4977 → 0.3339` (-32.9%)**.
  - Adversarial 5%-Cap Stress Test (80 spam high-risk listings): throttles spam share **`25.0% → 5.0%`**.
- **Zero Server-Side AI Inference Cost (`$0.00/mo`)**: Transparent 3-stage cost table (*Prototype `$0/mo`* · *Pilot `$0–$5/mo`* · *Production `~$20–$50/mo`*).

## License
Code licensed under [MIT License](./LICENSE); documentation under CC BY 4.0.
