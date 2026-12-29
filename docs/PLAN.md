# PetFinder.my - AI Fur Good: 1st-Place Execution Plan

**Target**: Main Track 1st Place ($20,000) + Budget Deployment Award ($5,000) (and competitive for Premium Feature & Community Engagement Awards).  
**Final Deadline**: February 28, 2027, 11:59 PM UTC.

## Rubric Alignment (100 Points)
| Category | Weight | 4/4 Excellent Target |
| :--- | :---: | :--- |
| Data Science & Modeling | 30% | 3 coupled models (Multi-task Vision + GroupKFold Calibrated Risk + Anti-Fraud/Allocation Simulator), strong baselines, ablations, fairness & error analysis in reproducible Kaggle Notebook. |
| Impact & Viability | 30% | Malaysian RM cost anchors (food/deworming/sterilization), PetFinder.my drop-in widget + standalone app, 3 funding streams (micro-pay card studio, targeted rescue jar, sponsor matching), live anti-fraud safeguards. |
| Functionality & UX | 20% | Production-grade React/TS web app running real inference on fresh user photos & rescue forms + interactive anti-fraud tester. |
| Operating Cost & Margin | 10% | 100% client-side ONNX Runtime Web + static hosting = ~$0.00/month per 1,000 active users; transparent unit economics & sensitivity table (FPX/DuitNow/Stripe). |
| Writeup & Demo Video | 10% | Crisp ≤1,500-word Writeup + ≤3-minute YouTube walkthrough showing live fresh-input inference in first 20 seconds (clears Top 100 video screen). |

## Milestones (8 Weeks)
1. **Weeks 1–2 — Data & Core ML**: Download both starter datasets, EDA, leakage-free CV (`GroupKFold` by `RescuerID` for Adoption; StratifiedKFold for Pawpularity), baselines, multi-task vision model, risk calibration, fairness audit, allocation simulator.
2. **Weeks 3–4 — ONNX Export & Web App**: Quantize & export ONNX models, verify browser parity vs. PyTorch/LightGBM, build full React/TS web app (Photo Coach, Rescue Risk Estimator, PetFinder Embed Preview, Anti-Fraud Sandbox, Simulated RM Checkout).
3. **Weeks 5–6 — Verification & Deployment**: Fresh-photo stress tests, edge-case handling, static deployment (Cloudflare Pages / Vercel), end-to-end Kaggle Notebook clean run.
4. **Weeks 7–8 — Writeup, Video & Submission**: Polish 1,500-word Writeup, record 2.5–3 min demo video, license & compliance audit (commercial-only weights/data, no scraping, no raw dataset redistribution), submit 3 days early.
