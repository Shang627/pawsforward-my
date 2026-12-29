# PawsForward MY: Every Pet Can Help a Shelter Twin
*Browser-Based AI for Personalized Fundraising and Need-Aware Animal Rescue*

- **Live Public App**: https://shang627.github.io/pawsforward-my/
- **Live PetFinder.my Drop-In Widget (`?embed=1`)**: https://shang627.github.io/pawsforward-my/?embed=1&name=Kopi&risk=53&burden=570
- **Public Reproducible Kaggle Notebook**: https://www.kaggle.com/code/shang627/pawsforward-my-zero-cost-multimodal-ai-fundraising
- **Open-Source Repository (MIT / Apache 2.0)**: https://github.com/Shang627/pawsforward-my

---

## 1. Problem: Why Static Donate Buttons Fail Malaysian Rescues
Since 2008, PetFinder.my has supported 28,000+ Malaysian rescuers and shelters across 230,000+ listings. Across 14,993 historical PetFinder.my listings, **28.0% of animals remain unadopted after 100 days**, leaving rescuers with mounting kibble, deworming, vaccination, and sterilization bills.

Two structural gaps hold back digital fundraising:
1. **Donor Fatigue & Attention Skew**: Passive *"Donate Now"* buttons rarely spark repeat giving, and organic attention favors young, photogenic pets—leaving zero-photo listings (**62.5%** >100-day stay rate vs. 24.5% with ≥3 photos), adult pets (**43.3%** vs. 18.5% for puppies/kittens), and injured animals (**35.9%**) chronically underfunded.
2. **Prohibitive Cloud AI Bills**: Paid Vision/LLM API pipelines often cost small shelters more per month than micro-donations raise.

**PawsForward MY** connects a pet owner's photo to a visually similar **Malaysian Shelter Twin** who needs help—running **100% of AI inference locally in the user's browser** (**Zero Server-Side AI Inference Cost**).

---

## 2. Product Design: Built for Pet Lovers & PetFinder.my
PawsForward MY works as a bilingual (**English / Bahasa Melayu**) web app and a 1-line `<iframe>` embeddable widget (`?embed=1`):

1. **Emotional Centerpiece — Side-by-Side Shelter Twin & Care Journey Milestones**
   - Pet owners upload 1–4 photos privately in the browser. Our vision model matches them via **trained 960-d backbone cosine similarity** to one of **12 representative public-domain shelter twin portraits** (6 Dogs, 6 Cats), each paired with a **real anonymized PetFinder.my historical >100-day unadopted case** (`PF-HIST-*`, real species, age, state, Raw LightGBM risk tier, and RM care burden; clearly labeled as historical cases & simulated donations).
   - Donors fund concrete **Care Milestones** (`7 Days Kibble RM 28`, `Deworming RM 15`, `Vaccination RM 45`, `Sterilization RM 90/150`) and unlock **3 distinct 1080×1350 social share card templates** (*Twin Hearts* dual-pet collage, *Rescue Hero* certificate, *Pet Magazine* cover) for a simulated **RM 5 (~$1.10 USD)**—each unlock cryptographically bound to its exact `(photoId, twinId, transactionId)`.
   - Technical diagnostics (Photo Score, 12 composition attributes, CAM heatmap) sit cleanly inside an expandable **AI Photo Coach** panel.

2. **Rescuer Stay-Risk Estimator & Embeddable PetFinder.my Widget**
   - Rescuers enter a new listing (English or Bahasa Melayu) and get calibrated >100-day stay risk and RM care estimates in `<1 ms` locally, synced live with Tab 1's browser vision score, plus a 1-line `<iframe>` widget (`?embed=1`).

3. **Live Interactive Fund-Allocation Simulator, Fairness Floor ($\lambda$) & Safeguards**
   - Reviewers adjust **Budget**, **Risk Exponent ($\alpha$)**, **Base Safety Floor ($\lambda$)**, **Per-Rescuer Cap %**, and toggle an **Adversarial Spam Rescuer (+25 listings)** directly on 200 real anonymized listings in the browser (spam rows are tracked separately so they never inflate true rescue metrics).
   - Built-in **True A/B/C Experiment Mode** (`?group=A` Control Donate, `?group=B` Photo Coach + Card, `?group=C` Full Shelter Twin + Milestones) with an unbiased bilingual survey (zero pre-selected defaults) to empirically measure incremental fundraising lift in pilot testing.

---

## 3. Data Science Rigor: Strict Nested CV, Calibration & Fairness Ablations
All metrics come from our single-source-of-truth pipeline (`metrics_truth.json`), using only commercially permissive (`Apache 2.0 / MIT`) weights:

### Model 1: Distilled Multi-Task Vision Coach (`ConvNeXt-Tiny` → `MobileNetV3-Large`)
- **Leakage-Free CV**: 5-fold `StratifiedGroupKFold(pHash)` across 9,912 Pawpularity photos (isolating 22 exact duplicates).
- **Distillation**: Mean Baseline `20.5910` → V1 `MobileNetV3-Large` `19.0542` → `ConvNeXt-Tiny` Teacher `18.4142` → **Distilled `MobileNetV3-Large` Student `OOF RMSE = 18.4897`** (Fold 0 `17.9062`) and **12-Attr Mean `ROC-AUC = 0.8964`**.
- **Quantization Ablation**: Dynamic INT8 shrank ONNX to `3.33 MB` but caused `6.50` MAE drift; we deploy **lossless FP32 ONNX (`11.93 MB`, parity `1.14e-5`)** outputting trained `960-d` backbone features directly.
- **Held-Out 50/50 Security Benchmarks**: **Cropped-Duplicate Recall@1%FPR = `100.0%`** (`AUC = 1.0000`, threshold `0.6096` unified with frontend) and **Synthetic OOD Rejection `AUC = 1.0000`** (`threshold = 0.3193`; real-world non-pet photos are harder and will be benchmarked further in pilot).

### Cross-Dataset Observational Evidence (`14,652` Real Cover Photos)
Scoring all **14,652** real Adoption Prediction cover photos with our browser ONNX model reveals a strong observational gap: bottom-25% Pawpularity covers (`≤ 33.0`) show **`37.57%`** >100-day stay rate vs. **`15.74%`** for top-25% (`≥ 43.5`)—a **21.83 percentage-point** observational correlation *(not yet causal proof)*.

### Model 2: Strict Nested `GroupKFold(RescuerID)` Stay-Risk & Calibration Selection
With all encoders (TE, bilingual TF-IDF) and early-stopping tree counts selected strictly inside inner folds—and the final deployed browser model trained strictly on OOF-encoded features:
- `LightGBM Tabular + TF-IDF Only`: `AUC = 0.7581`, `Brier = 0.1668`, `ECE = 0.0092`
- **`LightGBM V5 Multimodal Raw (Deployed, 253.6 KB JS)`**: **`AUC = 0.7703`** (`+0.0122` lift), `Brier = 0.1636`, `LogLoss = 0.4959`, **`ECE = 0.0074`**, **`0`** extreme `0%/100%` predictions
- `Platt Scaling`: `AUC = 0.7705`, `ECE = 0.0070` · `Isotonic`: `AUC = 0.7699`, `ECE = 0.0100` (`115` extreme `0%/100%` step artifacts—rejected!) · `CatBoost V5`: **`AUC = 0.7733`**, `ECE = 0.0061`

### Model 3: 1,000-Trial Repeated Subsampling Allocation & Fairness Floor ($\lambda$)
Across **1,000 repeated subsamples** (1,000 real listings without replacement, RM 10,000 pool):
| Allocation Policy | >100d Unadopted Share (Mean, 5th–95th) | Injured Share | Need-Weighted Gini |
| :--- | :---: | :---: | :---: |
| Simulated Popularity Baseline | 24.03% (`21.79–26.33%`) | 2.18% | 0.3084 |
| Uniform Split (Primary Control) | 28.02% (`25.70–30.30%`) | 3.42% | 0.2423 |
| Risk$^{1.5}$ Only (No Care Burden) | 46.97% (`43.41–50.25%`) | 4.10% | 0.4989 |
| **PawsForward Full ($\lambda=0$, 5% Cap)** | **48.21% (`44.39–51.63%`) · +20.19 pp** | **5.09% (+24.1%)** | **0.4977** |
| **Balanced Safety Floor ($\lambda=0.30$)** | **42.15% (`38.93–45.08%`) · +14.13 pp** | **4.59%** | **0.3339 (-32.9%)** |

Adding RM care burden lifts **injured-animal funding by +24.1%** (`4.10% → 5.09%`). Introducing a **30% base safety-net floor ($\lambda=0.30$)** cuts need-weighted Gini by **32.9%** (`0.4977 → 0.3339`) while preserving **+14.13 pp** targeting lift over uniform split. Under an **80-listing spam attack**, our **5% per-rescuer cap** cuts spam share from **`25.0%` → `5.0%`**.

---

## 4. Transparent 3-Stage Cost & Limitations
- **Zero Server-Side AI Inference Cost (`$0.00/mo`)** across all stages.
- **Prototype (Live)**: `$0/mo` GitHub Pages + simulated checkout/session SHA-256 ledger.
- **Shelter Pilot (1k–5k MAU)**: `$0–$5/mo` Cloudflare Workers/D1 server-signed ledger + ~1.5% Malaysian FPX/DuitNow rail + rescuer ID verification.
- **Full Production (50k+ MAU)**: `~$20–$50/mo` managed Postgres + vet-voucher reconciliation & human review.
- **Illustrative Sensitivity (10k Monte Carlo trials, 2%–9% conv., RM 5–20)**: Median **RM 579 (~$130 USD)** net/month per 1k MAU. Next milestone: run our live A/B/C experiment (`?group=A/B/C`) with 30–100 pet owners to replace illustrative conversion assumptions with empirical donor data.
- **License**: Code under **MIT / Apache 2.0**; docs under **CC BY 4.0**.
