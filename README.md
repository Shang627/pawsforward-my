# PawsForward MY — Zero-Server-Cost Multimodal AI Fundraising for PetFinder.my

Open-source, bilingual (**English / Bahasa Melayu**), 100% browser-side AI fundraising platform & embeddable PetFinder.my widget built for the **PetFinder.my - AI Fur Good** Kaggle Hackathon.

## Verified V3 Highlights
- **Model 1 — Distilled Multi-Task Vision Coach (`ConvNeXt-Tiny` → `MobileNetV3-Large` ONNX, `12.4 MB`)**:
  - 5-Fold `StratifiedGroupKFold(pHash)` (22 exact photo duplicates isolated): **`OOF RMSE = 18.49`** (vs `20.59` baseline; Fold 0 `17.91`), **12-Attribute Mean `ROC-AUC = 0.896`**, plus 7×7 spatial attention map (CAM) and 128-d normalized visual embedding.
  - Runs locally in the browser via ONNX Runtime Web in **34–55 ms** at **`$0.00/mo` server cost**.
- **Cross-Dataset Empirical Proof (`14,652` Real PetFinder.my Adoption Cover Photos)**:
  - Bottom-25% Vision Pawpularity (`≤ 33.0`): **`37.57%`** >100-day unadopted rate vs. Top-25% (`≥ 43.5`): **`15.74%`** (**-21.83 percentage points / 2.38× risk gap**).
- **Model 2 — Zero-API V3 Multimodal Bilingual Stay-Risk Engine (`165.1 KB` Pure JS)**:
  - Strict 5-Fold `StratifiedGroupKFold(RescuerID)` (exposing `+0.031` naive random-split leakage): **`LightGBM V3 Multimodal AUC = 0.7700`** (`+0.0122` lift over tabular+TF-IDF only `0.7578`), **`CatBoost V3 AUC = 0.7754`**, Isotonic Calibration `ECE = 0.0075`.
- **Model 3 — Dual-Layer Anti-Fraud, SHA-256 Ledger & Fair Fund Allocation**:
  - 128-d ONNX Embedding cropped-duplicate recall **`100.0%`** (`ROC-AUC = 1.0000`), OOD non-pet rejection **`AUC = 0.9962`**, browser Web Crypto `SHA-256` hash-chain ledger, and constrained RM 10,000 allocation routing **`52.73%`** to truly >100-day unadopted pets (**+110.1%** over 25.1% popularity-driven status quo) with **`1.53%`** max single-rescuer share.

## Quick Local Run & Static Deployment
```bash
cd web
npm install
npm run dev
```
- **Live Embed Widget Mode**: `/?embed=1&name=Kopi&risk=53&burden=570`
- **Deploy Free on Vercel / Cloudflare Pages**: Set Root Directory = `web`, Build Command = `npm run build`, Output Directory = `dist`.

## Repository Layout
- `web/` — Production React + TypeScript + Tailwind + ONNX Runtime Web app (with `web/public/models/` pre-exported)
- `ml/` — End-to-end training, distillation, cross-dataset multimodal fusion, and security benchmark scripts
- `notebooks/pawsforward_my_end_to_end.ipynb` — Self-contained runnable Kaggle Notebook
- `docs/` — 1,500-word Kaggle Writeup, 3-min demo video script, and diagnostic figures

## License
Code licensed under [MIT License](./LICENSE); documentation under CC BY 4.0.
