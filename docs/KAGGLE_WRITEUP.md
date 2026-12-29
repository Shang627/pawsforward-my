# PawsForward MY: Every Pet Can Help a Shelter Twin
*Browser-Based AI for Personalized Fundraising and Need-Aware Animal Rescue*

- **Live Public App**: https://shang627.github.io/pawsforward-my/
- **Live PetFinder.my Drop-In Widget (`?embed=1`)**: https://shang627.github.io/pawsforward-my/?embed=1&name=Kopi&risk=53&burden=570
- **Public Reproducible Kaggle Notebook**: https://www.kaggle.com/code/shang627/pawsforward-my-zero-cost-multimodal-ai-fundraising
- **Open-Source Repository (MIT / Apache 2.0)**: https://github.com/Shang627/pawsforward-my

---

## 1. The Problem: Why Static Donate Buttons Fail Malaysian Rescues
Since 2008, PetFinder.my has supported 28,000+ Malaysian rescuers and shelters across 230,000+ listings. Yet adoption is only half of rescue: across 14,993 historical PetFinder.my listings, **28.0% of animals remain unadopted after 100 days**, leaving solo rescuers with mounting kibble, deworming, vaccination, and sterilization bills.

Two structural gaps hold back digital fundraising:
1. **Donor Fatigue & Attention Skew**: Passive *"Donate Now"* buttons rarely inspire repeat giving, and organic attention favors young, photogenic pets—leaving zero-photo listings (**62.5%** >100-day stay rate vs. 24.5% with ≥3 photos), adult pets (**43.3%** vs. 18.5% for puppies/kittens), and injured animals (**35.9%**) chronically underfunded.
2. **Prohibitive Cloud AI Bills**: Paid Vision/LLM API pipelines can cost small shelters more per month than micro-donations raise.

**PawsForward MY** turns a pet owner's everyday photo into an emotional bond with a **Malaysian Shelter Twin** who needs help—running **100% of AI inference locally in the user's browser** (**Zero Server-Side AI Inference Cost**).

---

## 2. Product Design: Built for Pet Lovers & PetFinder.my
PawsForward MY works as a bilingual (**English / Bahasa Melayu**) standalone web app and a 1-line `<iframe>` embeddable widget (`?embed=1`) for PetFinder.my listings:

1. **Emotional Centerpiece — Find Your Pet's Shelter Twin & Fund Concrete Milestones**
   - Pet owners upload 1–4 photos (private; images never leave the browser). Our browser vision model matches them via **trained 960-d backbone cosine similarity** to one of **16 real anonymized historical PetFinder.my high-risk rescue cases** (8 Dogs, 8 Cats—each tied to its exact `PetID`, species, age, Malaysian state, calibrated >100-day stay risk, RM care burden, and exact cover-photo embedding; clearly labeled as historical cases & simulated donations).
   - Instead of abstract charity, donors see **Care Journey Milestones** (`7 Days Kibble RM 28`, `Deworming RM 15`, `Vaccination RM 45`, `Sterilization RM 90/150`) and can unlock a **1080×1350 social-ready Impact Card** for a simulated **RM 5 (~$1.10 USD)** via Malaysian FPX / DuitNow QR.
   - Technical ML diagnostics (Photo Engagement Score, 12 composition attributes, CAM heatmap, and same-pet Before/After comparison) sit cleanly in an expandable **AI Photo Coach** panel so casual pet owners aren't overwhelmed by jargon.

2. **Rescuer Stay-Risk Estimator & Embeddable PetFinder.my Widget**
   - Rescuers enter a new listing (English or Bahasa Melayu) and get calibrated `P(Unadopted > 100 days)` + Malaysian RM care-burden estimates in `<1 ms` locally, automatically linked to Tab 1's live browser vision score.
   - Includes a live **`?embed=1`** widget and one-click `<iframe>` snippet for PetFinder.my listing pages.

3. **Live Interactive Fund-Allocation Simulator & Safeguards**
   - Reviewers can adjust **Total Budget**, **Risk Exponent (α)**, **Per-Rescuer Cap %**, and toggle an **Adversarial Spam Rescuer (+25 high-risk listings)** directly on 200 real anonymized listings in the browser.
   - Includes dual-layer duplicate blocking (`64-bit dHash` + trained `960-d` backbone embedding), OOD non-pet spam rejection, and a browser session **SHA-256 hash-chain ledger** (prototype demonstration; server-signed DB in pilot).

---

## 3. Data Science Rigor: Strict Nested CV, Cross-Dataset Proof & Ablations
Every metric below comes from our single-source-of-truth validation pipeline (`metrics_truth.json`), using only commercially permissive (`Apache 2.0 / MIT`) weights and starter datasets:

### Model 1: Knowledge-Distilled Multi-Task Vision Coach (`ConvNeXt-Tiny` → `MobileNetV3-Large`)
- **Leakage-Free CV**: 5-fold `StratifiedGroupKFold` grouped by `pHash` across 9,912 Pawpularity photos (isolating 22 exact duplicates).
- **Distillation Progression**: Mean Baseline `RMSE = 20.5910` → V1 `MobileNetV3-Large` `19.0542` → `ConvNeXt-Tiny` Teacher `18.4142` (12-attr AUC `0.8948`) → **Distilled `MobileNetV3-Large` Browser Student `OOF RMSE = 18.4897`** (Fold 0 `17.9062`) and **12-Attr Mean `ROC-AUC = 0.8964`**.
- **Honest Quantization Ablation**: Dynamic INT8 quantization shrank ONNX from `11.93 MB` to `3.33 MB` but introduced `6.50` MAE regression drift on depthwise convolutions; we therefore deploy the **lossless FP32 ONNX graph (`11.93 MB`, parity `1.14e-5`)** outputting trained `960-d` L2-normalized backbone features directly (avoiding untrained random projection layers).
- **Held-Out 50/50 Security Benchmarks** (thresholds fit on 50% calibration set, evaluated on 50% held-out test set): **Cropped-Duplicate Recall@1%FPR = `100.0%`** (`AUC = 1.0000`) and **Synthetic Non-Pet OOD Rejection `AUC = 1.0000`** (threshold `0.3193`; note real-world non-pet photos are more diverse than synthetic charts/noise).

### Cross-Dataset Observational Evidence (14,652 Real Cover Photos)
Scoring all **14,652** real Adoption Prediction cover photos with our browser ONNX model (zero external APIs) reveals a strong observational correlation: bottom-25% Pawpularity covers (`≤ 33.0`) experience a **`37.57%`** >100-day unadopted rate vs. **`15.74%`** for top-25% covers (`≥ 43.5`)—a **21.83 percentage-point** gap. *(Note: observational correlation, not yet a causal randomized trial.)*

### Model 2: Strict Nested `GroupKFold(RescuerID)` Stay-Risk Engine
All supervised encoders (smoothed Breed/State target encoding, bilingual TF-IDF risk score) are fit strictly inside inner folds of each outer training fold (zero leakage into outer validation):
- `LightGBM Tabular + Bilingual TF-IDF Only`: `AUC = 0.7592`, `LogLoss = 0.5034`, `ECE = 0.0100`
- **`LightGBM V4 Multimodal JS (165.1 KB)`**: **`AUC = 0.7724`** (**`+0.0132` multimodal gain**), `Brier = 0.1628`, `LogLoss = 0.4938`, **`ECE = 0.0058`**
- `XGBoost V4 Multimodal`: `AUC = 0.7728`, `ECE = 0.0055` · `CatBoost V4 Multimodal`: **`AUC = 0.7746`**, `LogLoss = 0.4911`

### Model 3: 1,000-Trial Bootstrap Fund Allocation & Adversarial 5%-Cap Stress Test
Across **1,000 random draws** of 1,000 real listings (RM 10,000 budget per draw):
| Allocation Policy | Budget to True >100d Unadopted (Mean & 90% CI) | Need-Weighted Gini |
| :--- | :---: | :---: |
| Simulated Popularity Baseline | 24.03% (`21.79–26.33%`) | 0.3174 |
| Uniform Split (Primary Control) | 28.02% (`25.70–30.30%`) | 0.2507 |
| Risk-Only Weighting | 43.31% (`40.01–46.35%`) | 0.4276 |
| **PawsForward Full Algorithm** | **49.76% (`45.83–53.46%`) — +21.74 pp vs Uniform** | **0.5338** |

*Fairness Trade-Off*: Targeting high-risk animals intentionally concentrates funds (raising need-weighted Gini from `0.25` to `0.53`), which the **α** slider lets shelters tune. Under an **adversarial stress test** (one spam rescuer injecting 80 high-risk listings), our **5% per-rescuer cap** cuts spam capture from **`25.0%` → `5.0%`**, protecting **RM 2,000** per RM 10k pool.

---

## 4. Transparent 3-Stage Cost & Viability Analysis (Per 1,000 MAU)
- **Zero Server-Side AI Inference Cost (`$0.00/mo`)** at every scale (100% browser ONNX + JS LightGBM).
- **Stage 1 (Prototype — Live Now)**: `$0.00/mo` static GitHub Pages CDN + simulated checkout.
- **Stage 2 (Shelter Pilot, 1k–5k MAU)**: `$0–$5/mo` (Cloudflare Workers + D1 server-signed ledger + rescuer ID verification + ~1.5% Malaysian FPX/DuitNow rail).
- **Stage 3 (Full PetFinder.my Production, 50k+ MAU)**: `~$20–$50/mo` managed DB + payout reconciliation & human abuse review.
- **Illustrative Sensitivity (10,000 Monte Carlo trials, 2%–9% conversion, RM 5–20)**: Median **RM 579 (~$130 USD)** net/month per 1,000 MAU. *(Next step for pilot: run a 30–100 pet-owner A/B/C willingness-to-pay study to replace illustrative conversion assumptions with empirical donor behavior.)*

---

## 5. Limitations & Open-Source Maintainability
- **Limitations**: Conversion assumptions are illustrative pending real donor A/B testing; browser session SHA-256 ledger is a prototype demo requiring server-side persistence in pilot; cross-dataset photo-adoption lift is observational; cold-start ONNX load takes ~1–3s before warm inference drops to ~35–70 ms.
- **License**: All code under **MIT / Apache 2.0**; documentation under **CC BY 4.0**.
