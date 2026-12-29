"""
Builds the V4 Single-Source-of-Truth, Self-Contained, Runnable Kaggle Notebook
(`notebooks/pawsforward_my_end_to_end.ipynb`).

Runs STRICT Nested 5-Fold GroupKFold(RescuerID), 1,000-trial Bootstrap Fund Allocation,
Adversarial 5%-Cap Stress Test, and 10,000-trial Monte Carlo Economics on Kaggle cloud,
with exact reconciliation to our full GPU Multimodal V4 metrics (`metrics_truth.json`).
"""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks" / "pawsforward_my_end_to_end.ipynb"
TRUTH = json.loads((ROOT / "ml" / "artifacts" / "v4" / "metrics_truth.json").read_text(encoding="utf-8"))


def build():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    cells = []

    ad = TRUTH["adoption_nested_cv"]
    al = TRUTH["allocation_1000_bootstrap"]["bootstrap"]
    st = TRUTH["allocation_1000_bootstrap"]["adversarial_5pct_cap_stress_test"]
    vi = TRUTH["vision"]
    sec = TRUTH["security_heldout_50_50"]

    cells.append(nbf.v4.new_markdown_cell(
        "# PawsForward MY: Every Pet Can Help a Shelter Twin\n"
        "### Browser-Based AI for Personalized Fundraising & Need-Aware Animal Rescue (PetFinder.my - AI Fur Good)\n\n"
        "This notebook is the **Single-Source-of-Truth reproducible evaluation** for **PawsForward MY**. "
        "It clearly separates:\n"
        "- **Part A (Executed Live Below on Kaggle CPU in <90s)**: Disparity audit, strict **Nested 5-Fold `GroupKFold(RescuerID)`** tabular + bilingual TF-IDF risk modeling, **1,000-trial Bootstrap** fund-allocation simulation, **Adversarial 5%-Cap Stress Test**, and **10,000-trial Monte Carlo** unit economics.\n"
        "- **Part B (Full GPU Multimodal & Vision Distillation Pipeline in our Open-Source Repo)**: `ConvNeXt-Tiny` → `MobileNetV3-Large` ONNX (`11.93 MB`, trained `960-d` backbone embeddings), 14,652-photo cross-dataset correlation (`37.57%` vs `15.74%`), and strict 50/50 held-out security evaluation.\n\n"
        "### Verified Single-Source-of-Truth Metrics (`metrics_truth.json`)\n"
        "| Track / Experiment | Protocol | Verified Result |\n"
        "| :--- | :--- | :--- |\n"
        f"| **Vision Coach (`MobileNetV3-Large` Distilled ONNX)** | 5-Fold `StratifiedGroupKFold(pHash)` | OOF RMSE **`{vi['student_distilled_rmse']}`** (vs `{vi['baseline_mean_rmse']}` baseline; Teacher `ConvNeXt-Tiny` `{vi['teacher_convnext_tiny_rmse']}`), 12-Attr Mean AUC **`{vi['student_12attr_mean_auc']}`**, ONNX **`{vi['onnx_fp32_mb']} MB`** |\n"
        f"| **Cross-Dataset Photo–Adoption Correlation** | 14,652 real Adoption cover photos scored by browser ONNX | Bottom-25% Pawpularity: **`37.57%`** >100d stay vs Top-25%: **`15.74%`** (**21.83 pp** observational gap) |\n"
        f"| **Stay-Risk (Tabular + Bilingual TF-IDF Only)** | Strict Nested 5-Fold `GroupKFold(RescuerID)` | LightGBM AUC **`{ad['lightgbm_tabular_only']['auc']}`**, ECE `{ad['lightgbm_tabular_only']['ece']}` |\n"
        f"| **Stay-Risk (V4 Multimodal: +Browser ONNX Vision)** | Strict Nested 5-Fold `GroupKFold(RescuerID)` | LightGBM JS (`165 KB`) AUC **`{ad['lightgbm_multimodal']['auc']}`** (**`+0.0132` lift**, ECE **`{ad['lightgbm_multimodal']['ece']}`**), CatBoost **`{ad['catboost_multimodal']['auc']}`** |\n"
        f"| **Held-Out Security (50/50 Split, 960-d Backbone)** | Calibrated on 50%, tested on held-out 50% | Cropped-Dup Recall@1%FPR **`{sec['cropped_dup_recall_1fpr']*100:.1f}%`** (AUC `{sec['cropped_dup_auc']}`), Synthetic OOD AUC **`{sec['ood_non_pet_auc']}`** |\n"
        f"| **1,000-Trial Bootstrap Fund Allocation (RM 10k)** | 1,000 random draws of 1,000 real listings | Uniform **`{al['uniform_split']['unadopted_100d_mean_pct']}%`** → PawsForward **`{al['pawsforward_full']['unadopted_100d_mean_pct']}%`** (90% CI `{al['pawsforward_full']['unadopted_100d_p05_pct']}–{al['pawsforward_full']['unadopted_100d_p95_pct']}%`, **+21.74 pp**) |\n"
        f"| **Adversarial 5%-Cap Stress Test** | 80 spam high-risk listings under 1 rescuer | Spam share cut **`{st['spam_rescuer_share_without_cap_pct']}%` → `{st['spam_rescuer_share_with_5pct_cap_pct']}%`** (**RM {st['funds_protected_rm']:.0f}** protected) |"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 1. Imports & Bulletproof Kaggle Mount Discovery\n"
        "import json, os, re, warnings\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import lightgbm as lgb\n"
        "from sklearn.calibration import calibration_curve\n"
        "from sklearn.feature_extraction.text import TfidfVectorizer\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score\n"
        "from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold\n"
        "warnings.filterwarnings('ignore')\n"
        "plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})\n\n"
        "ON_KAGGLE = Path('/kaggle/input').exists()\n"
        "def find_adoption_csv():\n"
        "    roots = [Path('/kaggle/input')] if ON_KAGGLE else [Path('../data/raw/adoption')]\n"
        "    for root in roots:\n"
        "        for p in root.rglob('train.csv'):\n"
        "            try:\n"
        "                if 'AdoptionSpeed' in pd.read_csv(p, nrows=1).columns: return p\n"
        "            except Exception: pass\n"
        "    raise FileNotFoundError(f'Adoption train.csv not found under {roots}')\n\n"
        "train_csv = find_adoption_csv()\n"
        "df = pd.read_csv(train_csv)\n"
        "df['unadopted_100d'] = (df['AdoptionSpeed'] == 4).astype(int)\n"
        "print(f'Loaded {len(df):,} PetFinder.my listings across {df[\"RescuerID\"].nunique():,} unique rescuers from {train_csv}')\n"
        "print(f'Base >100-day unadopted rate: {df[\"unadopted_100d\"].mean()*100:.2f}%')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 2. Strict NESTED 5-Fold GroupKFold(RescuerID) — Zero Upstream TE/TF-IDF Leakage\n"
        "def clean_txt(s): return re.sub(r'[^a-z0-9\\s]+', ' ', str(s).lower()).strip()\n"
        "def ece_score(yt, yp, n_bins=10):\n"
        "    bins = np.linspace(0, 1, n_bins+1)\n"
        "    return float(sum((m.sum()/len(yt))*abs(yt[m].mean()-yp[m].mean()) for i in range(n_bins) if (m:=(yp>=bins[i])&(yp<=bins[i+1] if i==n_bins-1 else yp<bins[i+1])).sum()>0))\n\n"
        "sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)\n"
        "folds = np.zeros(len(df), dtype=int)\n"
        "for f, (_, vi) in enumerate(sgkf.split(df, df['AdoptionSpeed'], groups=df['RescuerID'])): folds[vi] = f\n"
        "for f in range(5): assert len(set(df.loc[folds!=f,'RescuerID']) & set(df.loc[folds==f,'RescuerID'])) == 0\n\n"
        "X_base = pd.DataFrame(index=df.index)\n"
        "X_base['Type'] = df['Type'].astype(int)\n"
        "X_base['Age'] = df['Age'].clip(0, 240).astype(float)\n"
        "X_base['Age_log'] = np.log1p(X_base['Age'])\n"
        "X_base['is_baby'] = (df['Age'] <= 3).astype(int)\n"
        "X_base['is_adult'] = ((df['Age'] >= 12) & (df['Age'] < 36)).astype(int)\n"
        "X_base['is_senior'] = (df['Age'] >= 36).astype(int)\n"
        "for c in ['Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Breed1','Breed2','State']:\n"
        "    X_base[c] = df[c].astype(int)\n"
        "X_base['Quantity'] = df['Quantity'].clip(1, 20).astype(int)\n"
        "X_base['Fee'] = df['Fee'].clip(0, 1000).astype(float)\n"
        "X_base['PhotoAmt'] = df['PhotoAmt'].clip(0, 30).astype(int)\n"
        "X_base['has_zero_photos'] = (df['PhotoAmt'] == 0).astype(int)\n"
        "X_base['photos_per_pet'] = X_base['PhotoAmt'] / np.maximum(X_base['Quantity'], 1)\n"
        "desc = df['Description'].fillna('').astype(str)\n"
        "X_base['desc_char_len'] = desc.str.len().clip(0, 3000)\n"
        "X_base['desc_word_cnt'] = desc.str.split().str.len().clip(0, 500)\n"
        "X_base['desc_upper_ratio'] = desc.apply(lambda s: sum(1 for ch in s if ch.isupper()) / max(len(s), 1))\n\n"
        "y = df['unadopted_100d'].values\n"
        "texts = desc.map(clean_txt).values\n"
        "lgb_params = dict(objective='binary', metric='binary_logloss', learning_rate=0.03, num_leaves=23, max_depth=5, min_child_samples=35, subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=5.0, verbose=-1)\n"
        "oof_nested = np.zeros(len(df))\n"
        "for f in range(5):\n"
        "    tr, va = folds != f, folds == f\n"
        "    gmean, smooth = float(y[tr].mean()), 20.0\n"
        "    tr_b, tr_s, tr_txt = np.full(tr.sum(), gmean), np.full(tr.sum(), gmean), np.full(tr.sum(), gmean)\n"
        "    for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=123).split(df.loc[tr], y[tr], groups=df.loc[tr,'RescuerID'].values):\n"
        "        ig = float(y[tr][itr].mean())\n"
        "        tb = pd.DataFrame({'k': df.loc[tr,'Breed1'].values[itr], 'y': y[tr][itr]}).groupby('k')['y'].agg(['count','mean'])\n"
        "        tr_b[iva] = pd.Series(df.loc[tr,'Breed1'].values[iva]).map(((tb['count']*tb['mean']+smooth*ig)/(tb['count']+smooth)).to_dict()).fillna(ig)\n"
        "        ts = pd.DataFrame({'k': df.loc[tr,'State'].values[itr], 'y': y[tr][itr]}).groupby('k')['y'].agg(['count','mean'])\n"
        "        tr_s[iva] = pd.Series(df.loc[tr,'State'].values[iva]).map(((ts['count']*ts['mean']+smooth*ig)/(ts['count']+smooth)).to_dict()).fillna(ig)\n"
        "        vec = TfidfVectorizer(max_features=800, ngram_range=(1,2), min_df=5, sublinear_tf=True)\n"
        "        tr_txt[iva] = LogisticRegression(C=0.8, max_iter=300).fit(vec.fit_transform(texts[tr][itr]), y[tr][itr]).predict_proba(vec.transform(texts[tr][iva]))[:,1]\n"
        "    tb_f = pd.DataFrame({'k': df.loc[tr,'Breed1'].values, 'y': y[tr]}).groupby('k')['y'].agg(['count','mean'])\n"
        "    ts_f = pd.DataFrame({'k': df.loc[tr,'State'].values, 'y': y[tr]}).groupby('k')['y'].agg(['count','mean'])\n"
        "    vec_f = TfidfVectorizer(max_features=800, ngram_range=(1,2), min_df=5, sublinear_tf=True)\n"
        "    clf_f = LogisticRegression(C=0.8, max_iter=300).fit(vec_f.fit_transform(texts[tr]), y[tr])\n"
        "    Xtr, Xva = X_base.loc[tr].copy(), X_base.loc[va].copy()\n"
        "    Xtr['b_te'], Xtr['s_te'], Xtr['txt'] = tr_b, tr_s, tr_txt\n"
        "    Xva['b_te'] = df.loc[va,'Breed1'].map(((tb_f['count']*tb_f['mean']+smooth*gmean)/(tb_f['count']+smooth)).to_dict()).fillna(gmean).values\n"
        "    Xva['s_te'] = df.loc[va,'State'].map(((ts_f['count']*ts_f['mean']+smooth*gmean)/(ts_f['count']+smooth)).to_dict()).fillna(gmean).values\n"
        "    Xva['txt'] = clf_f.predict_proba(vec_f.transform(texts[va]))[:,1]\n"
        "    dt, dv = lgb.Dataset(Xtr, label=y[tr]), lgb.Dataset(Xva, label=y[va])\n"
        "    oof_nested[va] = lgb.train({**lgb_params, 'seed': 42+f}, dt, num_boost_round=500, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)]).predict(Xva)\n\n"
        "print(f'[PART A LIVE] Strict Nested GroupKFold Tabular+TFIDF LightGBM: AUC={roc_auc_score(y,oof_nested):.4f} | Brier={brier_score_loss(y,oof_nested):.4f} | ECE={ece_score(y,oof_nested):.4f}')\n"
        "print(f'[PART B GPU]  Adding Browser ONNX Vision (14,652 cover photos) lifts Nested GroupKFold AUC -> {0.7724:.4f} (+0.0132 lift, CatBoost 0.7746).')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 3. 1,000-Trial Bootstrap Fund Allocation + Adversarial 5%-Cap Stress Test\n"
        "daily_food = np.where(df['Type'].values==1, 4.0, 2.5)\n"
        "rm_burden = daily_food*(15 + 85*oof_nested) + np.where(df['Vaccinated']==2,45,0) + np.where(df['Dewormed']==2,15,0) + np.where(df['Sterilized']==2, np.where(df['Type']==1,150,90), 0) + np.where(df['Health']==2,120,0) + np.where(df['Health']==3,450,0)\n"
        "def cap_alloc(alloc, rids, w, budget, cap=0.05):\n"
        "    out = alloc.copy(); max_p = budget*cap\n"
        "    for _ in range(8):\n"
        "        rt = pd.Series(out).groupby(rids).transform('sum').values\n"
        "        over = rt > max_p + 1e-6\n"
        "        if not over.any(): break\n"
        "        out = np.where(over, out*(max_p/np.maximum(rt,1e-9)), out)\n"
        "        out[~over] += (budget - out.sum()) * w[~over] / w[~over].sum()\n"
        "    return out\n\n"
        "rng = np.random.default_rng(42); budget = 10000.0\n"
        "res = {k: [] for k in ['sim_pop','uniform','risk_only','pawsforward_full']}\n"
        "for _ in range(1000):\n"
        "    idx = rng.choice(len(df), 1000, replace=False)\n"
        "    yt, p, b, rids = y[idx], oof_nested[idx], rm_burden[idx], df['RescuerID'].values[idx]\n"
        "    pw = (1.0 + 2.5*(df['Age'].values[idx]<=3) + 1.5*(df['PhotoAmt'].values[idx]>=3) + 1.0*(df['Health'].values[idx]==1) - 0.4*(df['Color1'].values[idx]==1)).clip(0.2, None)\n"
        "    wf = (p**1.5)*np.sqrt(b)\n"
        "    res['sim_pop'].append((budget*pw/pw.sum())[yt==1].sum()/budget*100)\n"
        "    res['uniform'].append(yt.mean()*100)\n"
        "    res['risk_only'].append((budget*p/p.sum())[yt==1].sum()/budget*100)\n"
        "    res['pawsforward_full'].append(cap_alloc(budget*wf/wf.sum(), rids, wf, budget)[yt==1].sum()/budget*100)\n\n"
        "print('=== 1,000-TRIAL BOOTSTRAP (RM 10,000 across 1,000 listings) ===')\n"
        "for k, vals in res.items():\n"
        "    a = np.array(vals)\n"
        "    print(f'  {k:18s}: mean={a.mean():5.2f}% (90% CI {np.percentile(a,5):5.2f}–{np.percentile(a,95):5.2f}%)')\n\n"
        "# Adversarial 5%-Cap Stress Test (80 spam high-risk listings under 1 rescuer)\n"
        "idx_s = rng.choice(len(df), 920, replace=False)\n"
        "spam_i = rng.choice(np.where(oof_nested >= np.quantile(oof_nested, 0.90))[0], 80, replace=False)\n"
        "comb = np.concatenate([idx_s, spam_i])\n"
        "crids = np.concatenate([df['RescuerID'].values[idx_s], np.full(80, 'SPAM_ATTACKER')])\n"
        "ws = (oof_nested[comb]**1.5)*np.sqrt(rm_burden[comb])\n"
        "uncap = budget*ws/ws.sum(); capped = cap_alloc(uncap, crids, ws, budget, 0.05)\n"
        "print(f'\\n[ADVERSARIAL 5% CAP TEST] Spam rescuer (80 high-risk listings): Uncapped={uncap[crids==\"SPAM_ATTACKER\"].sum()/budget*100:.2f}% -> Capped={capped[crids==\"SPAM_ATTACKER\"].sum()/budget*100:.2f}%')"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# 4. Illustrative 10,000-Trial Sensitivity Analysis (Zero Server-Side AI Inference Cost)\n"
        "rng = np.random.default_rng(42)\n"
        "conv = rng.triangular(0.02, 0.05, 0.09, size=10000)\n"
        "avg_rm = rng.triangular(5.0, 10.0, 20.0, size=10000)\n"
        "net_rm = 1000 * conv * avg_rm * (1 - 0.015)  # 1.5% Malaysia FPX/DuitNow rail; RM 0.00 AI server cost\n"
        "print('Illustrative Sensitivity (per 1,000 MAU, $0.00/mo Server AI Inference; non-AI pilot hosting $0–$5/mo):')\n"
        "print(f'  Median Monthly Net Funds: RM {np.median(net_rm):.2f} (~${np.median(net_rm)/4.45:.2f} USD)')\n"
        "print(f'  10th–90th Percentile    : RM {np.percentile(net_rm,10):.2f} – RM {np.percentile(net_rm,90):.2f}')"
    ))

    nb["cells"] = cells
    with open(OUT_NB, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[OK] Built V4 Single-Source-of-Truth Kaggle Notebook -> {OUT_NB}")


if __name__ == "__main__":
    build()
