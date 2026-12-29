# PawsForward MY: Zero-Server-Cost Client-Side AI Fundraising & Fair Rescue Allocation for PetFinder.my

- **Live Public App (Zero-Cost Static CDN)**: https://shang627.github.io/pawsforward-my/
- **Live PetFinder.my Drop-In Widget (`?embed=1`)**: https://shang627.github.io/pawsforward-my/?embed=1&name=Kopi&risk=53&burden=570
- **Public Reproducible Kaggle Notebook**: https://www.kaggle.com/code/shang627/pawsforward-my-zero-cost-multimodal-ai-fundraising
- **Open-Source Repository (MIT / Apache 2.0)**: https://github.com/Shang627/pawsforward-my

## 1. Problem & Real-World Pain Points
Since 2008, PetFinder.my has supported 28,000+ Malaysian rescuers and shelters across 230,000+ animal listings. Yet adoption is only half of rescue: our audit of 14,993 historical PetFinder.my listings shows that **28.0% of animals remain unadopted after 100 days**, accumulating daily kibble, deworming, vaccination, and sterilization costs that push solo rescuers into vet debt and strain PetFinder.my's non-profit infrastructure.

Two structural bottlenecks limit digital fundraising today:
1. **Donor Fatigue & Popularity Bias**: Static *"Donate Now"* buttons rarely drive repeat giving, and organic donations flow disproportionately to young, photogenic pets—leaving zero-photo listings (**62.5%** >100-day stay rate vs. 24.5% with ≥3 photos), adult pets (**43.3%** vs. 18.5% for puppies/kittens), and injured animals (**35.9%**) chronically underfunded.
2. **Unsustainable Cloud AI Costs**: Calling paid LLM or Vision APIs on every user interaction often costs more in cloud bills than the micro-donations raised.

**PawsForward MY** resolves both bottlenecks with a **bilingual (English / Bahasa Melayu), 100% client-side AI fundraising platform and drop-in PetFinder.my widget** that turns everyday pet-owner moments into recurring micro-donations—at **$0.00 monthly server inference cost**.

---

## 2. System Architecture & Differentiated Product Loops
PawsForward MY works both as a standalone web studio for pet owners and as an embeddable widget for PetFinder.my listing pages:

1. **AI Photo Coach, Multi-Photo A/B Cover Ranker & Malaysian Shelter Twin Studio**
   - Pet owners and rescuers upload **1 to 4 brand-new photos** directly in the browser (images never leave the device).
   - A single distilled **ONNX Runtime Web** model (`12.43 MB`, cached once by CDN) outputs four signals simultaneously:
     1. **Pawpularity Score (1–100)** and **Multi-Photo A/B Cover Ranking** (automatically highlighting the #1 cover photo).
     2. **12 Photo-Composition Diagnostics** (Eyes, Face, Focus, Near, Blur, Occlusion, Collage, Info, etc.) with actionable reshoot coaching.
     3. **7×7 Spatial Attention Map (CAM)** showing where the network focuses.
     4. **128-d Visual Embedding** powering **OOD non-pet spam rejection** AND **Malaysian Shelter Twin Matching**—pairing a user's pet with a visually similar high-risk Malaysian shelter pet waiting >100 days to build emotional connection rather than blind giving.
   - **Monetization Loop**: Photo coaching and A/B ranking are free; pet owners unlock an **HD watermark-free Impact Card** for **RM 5 (~$1.10 USD)** or sponsor their Shelter Twin's milestones (**RM 5 = 2 days kibble**, **RM 15 = deworming**) via simulated Malaysian **DuitNow QR / FPX** or card.

2. **V3 Multimodal Bilingual Stay-Risk Estimator & Live `?embed=1` PetFinder.my Widget**
   - Rescuers enter any new pet profile (English or Bahasa Melayu) with **zero external APIs**, automatically fused with Tab 1's live ONNX cover-photo Pawpularity score.
   - A **165.1 KB pure-JavaScript LightGBM V3 + Bilingual TF-IDF + Isotonic Calibration model** runs in `<1 ms` locally to predict calibrated `P(Unadopted > 100 days)`, estimated Malaysian **RM care burden**, and an **Urgency Score (0–100)**.
   - Includes a real standalone **`?embed=1` widget URL** and one-click `<iframe>` embed snippet for PetFinder.my listing pages, backed by an **Auto-Rollover Guarantee** and **2× Brand Sponsor Matching**.

3. **Dual-Layer Anti-Fraud, Tamper-Evident SHA-256 Ledger & Fair Fund Allocation**
   - **Layer 1 (64-bit dHash)** catches exact duplicates; **Layer 2 (128-d ONNX Embedding Cosine Similarity)** catches cropped/rotated stolen photos that evade naive perceptual hashing; **Layer 3 (OOD Guard)** rejects non-pet screenshots/spam; **Layer 4 (Velocity Cap)** routes high-burst rescuers to review and enforces a **5% per-rescuer pool cap**.
   - **Browser-Native SHA-256 Hash-Chain Ledger**: Every simulated micro-donation is cryptographically chained via Web Crypto `SHA-256` with one-click integrity verification, giving donors transparent accountability without blockchain gas fees.

*Simulated Hooks*: DuitNow QR, FPX, Stripe checkout flows, and sponsor ledgers are clearly labeled as simulated. No live PetFinder.my endpoints are scraped and no raw PetFinder datasets are redistributed.

---

## 3. Data Science Rigor, Ablations & Error Analysis
All models are trained end-to-end in our attached public Kaggle Notebook using only **commercially permissive** weights (`Apache 2.0 / MIT`) and starter datasets:

### Model 1: Knowledge-Distilled Multi-Task Vision Coach (`ConvNeXt-Tiny` → `MobileNetV3-Large`)
- **Leakage-Free CV**: 5-fold `StratifiedGroupKFold` grouped by image `pHash` across 9,912 Pawpularity photos (preventing 22 exact photo duplicates from leaking across folds).
- **Teacher → Student Distillation**:
  - Mean-Predictor Baseline: `RMSE = 20.5910`
  - V1 `MobileNetV3-Large` (no distillation): `OOF RMSE = 19.0542`, 12-attr Mean `AUC = 0.8021`
  - **`ConvNeXt-Tiny` Teacher (`Apache 2.0`)**: 5-fold `OOF RMSE = 18.4142`, 12-attr Mean `AUC = 0.8948`
  - **V2 Distilled `MobileNetV3-Large` Browser Student**: 5-fold **`OOF RMSE = 18.4897`** (best fold **`17.9062`**, recovering 99.6% of teacher accuracy at 5× smaller size!) and **12-attr Mean `AUC = 0.8964`**!
- **Quantization Ablation (Honest Engineering Trade-off)**: Dynamic INT8 quantization shrank the ONNX graph from `12.43 MB` to `3.33 MB`, but depthwise-separable HardSwish quantization introduced `6.50` MAE drift on continuous Pawpularity regression. We therefore deploy the **lossless FP32 ONNX graph (`12.43 MB`, max parity diff `3.8e-6`)**, cached once by the browser CDN at `$0.00` recurring cost.
- **Adversarial Security Benchmarks** (250 real photos with 15% adversarial crops + 120 synthetic non-pet OOD images, evaluated on our exact deployed FP32 ONNX graph):
  - **Cropped-Duplicate Recall@1%FPR**: **100.0%** via our 128-d ONNX Embedding (`ROC-AUC = 1.0000`) vs. `97.6%` for 64-bit dHash.
  - **OOD Non-Pet Rejection**: **`ROC-AUC = 0.9962`** (real pet median cosine `0.610` vs. non-pet `0.134`).

### Model 2: V3 Zero-API Multimodal Bilingual Stay-Risk Engine (Cross-Dataset Fusion)
- **Cross-Dataset Empirical Proof**: Scoring all **14,652** real Adoption Prediction cover photos with our own zero-API browser ONNX model reveals that bottom-25% Pawpularity covers (`≤ 33.0`) suffer a **`37.57%`** >100-day unadopted rate vs. only **`15.74%`** for top-25% covers (`≥ 43.5`)—a **`21.83` percentage-point (2.38×)** risk gap!
- **Leakage Proof**: Across 14,993 listings (5,595 rescuers), naive random 5-fold CV inflates LightGBM AUC to `0.8006`—an artificial **`+0.0306` rescuer-style leakage**. All reported results use strict **5-fold `StratifiedGroupKFold(RescuerID)`** (verified zero overlap).
- **Zero-API Multimodal Ablation** (bilingual EN/BM TF-IDF + OOF smoothed Breed/State TE + our browser ONNX vision features, zero Google Vision/NL APIs):
  - `LightGBM Tabular + Bilingual TF-IDF Only`: `AUC = 0.7578`, `LogLoss = 0.5044`
  - **Deployable LightGBM V3 Multimodal (`165.1 KB` pure JS)**: **`AUC = 0.7700`** (**`+0.0122` pure multimodal lift**; `vis_pawpularity` ranks **#2** overall in gain right behind `Age`!), `Brier = 0.1634`, `LogLoss = 0.4957`, Calibrated `ECE = 0.0075`
  - `XGBoost V3 Multimodal` (`AUC = 0.7714`) and **`CatBoost V3 Multimodal` (`AUC = 0.7754`, `LogLoss = 0.4913`)** confirm strong cross-model consistency.

### Model 3: Constrained Fund-Allocation Simulation (RM 10,000 across 1,000 Real Listings)
| Allocation Strategy | Budget to True Unadopted (>100d) | Budget to Seniors (36m+) | Budget to Injured | Max Single-Rescuer Share |
| :--- | :---: | :---: | :---: | :---: |
| Status Quo (Popularity-Driven) | 25.10% | 5.68% | 2.04% | 3.36% |
| Uniform Split | 28.80% | 9.10% | 3.00% | 3.10% |
| **PawsForward AI V3 Optimizer (5% Cap)** | **52.73% (+110.1%)** | **13.45% (2.37×)** | **4.18% (2.05×)** | **1.53% (-54.5%)** |

---

## 4. Operating Cost & Unit Economics (Per 1,000 Active Monthly Users)
With 100% browser-side inference and static edge hosting (Cloudflare Pages / Vercel free tier):
- **Monthly Hosting + AI Inference Cost / 1,000 MAU**: **$0.00 USD**.
- **Monte Carlo 10,000-Trial Sensitivity** (conversion 2%–9%, avg RM 5–20 via Malaysia FPX/DuitNow 1.5% rail):
  - **Median Monthly Net Funds to Animals**: **RM 540 (~$121 USD)** per 1,000 MAU (**98.5% net margin**).
  - **10th–90th Percentile Range**: **RM 260 – RM 1,080** net per 1,000 MAU, with zero API burn at any traffic spike.

---

## 5. Limitations, Maintenance & Open-Source Reproducibility
- **Limitations**: Pawpularity reflects historical click patterns with a ceiling cap at 100; AdoptionSpeed reflects historical Malaysian shelter dynamics and should be periodically recalibrated; WASM vision inference takes ~60–180 ms on older mobile phones.
- **Maintainability**: Retraining requires running one public Kaggle Notebook on fresh CSV/photo exports and replacing two static files (`pawsforward_vision_fp32.onnx` and `adoption_risk_browser_model.json`).
- **License**: All ML and web source code is open-sourced under **MIT / Apache 2.0**; documentation under **CC BY 4.0**.
