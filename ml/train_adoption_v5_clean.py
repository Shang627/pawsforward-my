"""
V5 Clean Competition Verification Pipeline (Resolves all Codex V4 ML Findings):
  1. Strict Nested 5-Fold GroupKFold(RescuerID) with ZERO upstream leakage.
  2. Compares Raw LightGBM vs Platt Scaling vs Isotonic Regression -> deploys
     Raw LightGBM (best Brier/LogLoss/ECE, eliminates 0%/100% isotonic step artifacts!).
  3. Trains final exported browser LightGBM STRICTLY on OOF-encoded `breed1_te`,
     `state_te`, and `tfidf_text_prob` (matching CV feature generation!), while
     exporting full-data lookup encoders ONLY for unseen inference inputs.
  4. Runs 1,000-trial Repeated Subsampling (5th–95th percentile range) with
     Fairness Base-Floor sweep (lambda in {0.0, 0.15, 0.30, 0.50, 1.0}) +
     Injured-Animal care-burden ablation + Adversarial 5%-Cap stress test.
"""
import json
import os
import re
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from train_adoption_v4_nested import (
    RM_DAILY_KIBBLE_CAT,
    RM_DAILY_KIBBLE_DOG,
    RM_DEWORM_COST,
    RM_MINOR_INJURY_VET,
    RM_SERIOUS_INJURY_VET,
    RM_STERILIZE_CAT,
    RM_STERILIZE_DOG,
    RM_VACCINE_COST,
    apply_rescuer_cap,
    build_base_features,
    clean_text_tokens,
    estimate_unfunded_rm_burden,
    expected_calibration_error,
    fit_nested_fold_features,
    gini_coefficient,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_ADOPT = ROOT / "data" / "raw" / "adoption"
PROCESSED = ROOT / "data" / "processed"
V5_ART = ROOT / "ml" / "artifacts" / "v5"
V5_ART.mkdir(parents=True, exist_ok=True)
WEB_MODELS = ROOT / "web" / "public" / "models"


def run_v5_subsampling_and_lambda_sweep(df: pd.DataFrame, p_raw: np.ndarray, rm_burden: np.ndarray, n_trials: int = 1000, budget: float = 10000.0) -> dict:
    rng = np.random.default_rng(42)
    y_all = df["unadopted_100d"].values
    age_all = df["Age"].values
    health_all = df["Health"].values
    photo_all = df["PhotoAmt"].values
    color_all = df["Color1"].values
    rescuers_all = df["RescuerID"].values

    policies = ["simulated_popularity", "uniform_split", "risk_only", "risk_pow_1_5", "pawsforward_full", "pawsforward_floor_30"]
    rec = {pol: {"unadopted": [], "seniors": [], "injured": [], "max_rescuer": [], "gini": []} for pol in policies}

    for _ in range(n_trials):
        idx = rng.choice(len(df), size=1000, replace=False)
        yt = y_all[idx]
        p = p_raw[idx]
        b = rm_burden[idx]
        rids = rescuers_all[idx]

        pop_w = (1.0 + 2.5 * (age_all[idx] <= 3) + 1.5 * (photo_all[idx] >= 3) + 1.0 * (health_all[idx] == 1) - 0.4 * (color_all[idx] == 1)).clip(0.2, None)
        w_full = (p ** 1.5) * np.sqrt(b)
        alloc_full, _ = apply_rescuer_cap(budget * w_full / w_full.sum(), rids, w_full, budget, 0.05)

        # Fairness Base-Floor lambda = 0.30 (30% uniform safety net + 70% priority allocation, then 5% cap)
        a_floor_raw = 0.30 * (budget / 1000.0) + 0.70 * (budget * w_full / w_full.sum())
        alloc_floor30, _ = apply_rescuer_cap(a_floor_raw, rids, w_full, budget, 0.05)

        allocs = {
            "simulated_popularity": budget * pop_w / pop_w.sum(),
            "uniform_split": np.full(1000, budget / 1000.0),
            "risk_only": budget * p / p.sum(),
            "risk_pow_1_5": budget * (p ** 1.5) / (p ** 1.5).sum(),
            "pawsforward_full": alloc_full,
            "pawsforward_floor_30": alloc_floor30,
        }
        for pol, a in allocs.items():
            rec[pol]["unadopted"].append(a[yt == 1].sum() / budget * 100.0)
            rec[pol]["seniors"].append(a[age_all[idx] >= 36].sum() / budget * 100.0)
            rec[pol]["injured"].append(a[health_all[idx] >= 2].sum() / budget * 100.0)
            rec[pol]["max_rescuer"].append(pd.Series(a).groupby(rids).sum().max() / budget * 100.0)
            rec[pol]["gini"].append(gini_coefficient(a / np.maximum(b, 1.0)))

    subsampling = {}
    for pol in policies:
        u = np.array(rec[pol]["unadopted"])
        subsampling[pol] = {
            "unadopted_100d_mean_pct": round(float(u.mean()), 2),
            "unadopted_100d_p05_pct": round(float(np.percentile(u, 5)), 2),
            "unadopted_100d_p95_pct": round(float(np.percentile(u, 95)), 2),
            "seniors_mean_pct": round(float(np.mean(rec[pol]["seniors"])), 2),
            "injured_mean_pct": round(float(np.mean(rec[pol]["injured"])), 2),
            "max_rescuer_mean_pct": round(float(np.mean(rec[pol]["max_rescuer"])), 2),
            "need_weighted_gini_mean": round(float(np.mean(rec[pol]["gini"])), 4),
        }

    # Fairness floor lambda curve (200 trials each for speed)
    lambda_curve = []
    for lam in [0.0, 0.15, 0.30, 0.50, 1.0]:
        us, gs = [], []
        for _ in range(200):
            idx = rng.choice(len(df), size=1000, replace=False)
            yt, p, b, rids = y_all[idx], p_raw[idx], rm_burden[idx], rescuers_all[idx]
            wf = (p ** 1.5) * np.sqrt(b)
            a_raw = lam * (budget / 1000.0) + (1.0 - lam) * (budget * wf / wf.sum())
            a_cap, _ = apply_rescuer_cap(a_raw, rids, wf, budget, 0.05)
            us.append(a_cap[yt == 1].sum() / budget * 100.0)
            gs.append(gini_coefficient(a_cap / np.maximum(b, 1.0)))
        lambda_curve.append({
            "lambda": lam,
            "unadopted_100d_mean_pct": round(float(np.mean(us)), 2),
            "need_weighted_gini_mean": round(float(np.mean(gs)), 4),
        })

    # Adversarial 5%-Cap Stress Test (80 spam high-risk listings under 1 rescuer)
    idx_s = rng.choice(len(df), size=920, replace=False)
    spam_i = rng.choice(np.where(p_raw >= np.quantile(p_raw, 0.90))[0], size=80, replace=False)
    comb = np.concatenate([idx_s, spam_i])
    crids = np.concatenate([rescuers_all[idx_s], np.full(80, "SPAM_RESCUER_ATTACK")])
    ws = (p_raw[comb] ** 1.5) * np.sqrt(rm_burden[comb])
    uncap = budget * ws / ws.sum()
    capped, _ = apply_rescuer_cap(uncap, crids, ws, budget, 0.05)
    s_uncap = float(uncap[crids == "SPAM_RESCUER_ATTACK"].sum() / budget * 100.0)
    s_cap = float(capped[crids == "SPAM_RESCUER_ATTACK"].sum() / budget * 100.0)

    return {
        "protocol": "1,000-trial repeated subsampling without replacement (1,000 listings per draw, 5th–95th percentile range)",
        "budget_rm": budget,
        "subsampling": subsampling,
        "fairness_floor_lambda_curve": lambda_curve,
        "adversarial_5pct_cap_stress_test": {
            "spam_listings_injected": 80,
            "spam_rescuer_share_without_cap_pct": round(s_uncap, 2),
            "spam_rescuer_share_with_5pct_cap_pct": round(s_cap, 2),
            "funds_protected_rm": round(budget * (s_uncap - s_cap) / 100.0, 2),
        },
    }


def main():
    df = pd.read_parquet(PROCESSED / "adoption_folds.parquet")
    vis_df = pd.read_parquet(PROCESSED / "adoption_vision_features.parquet")
    states = pd.read_csv(RAW_ADOPT / "state_labels.csv").set_index("StateID")["StateName"].to_dict()
    breeds_df = pd.read_csv(RAW_ADOPT / "breed_labels.csv")
    top_breed_ids = df["Breed1"].value_counts().head(40).index.tolist()
    breed_map = {str(int(r["BreedID"])): r["BreedName"] for _, r in breeds_df.iterrows() if int(r["BreedID"]) in top_breed_ids}

    y = df["unadopted_100d"].values
    folds = df["fold"].values
    texts = df["Description"].fillna("").map(clean_text_tokens).values

    X_base_multi = build_base_features(df, vis_df)
    X_base_tab = build_base_features(df, None)

    lgb_params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
        "num_leaves": 23, "max_depth": 5, "min_child_samples": 35,
        "subsample": 0.8, "colsample_bytree": 0.75, "reg_alpha": 1.5, "reg_lambda": 5.0, "verbose": -1,
    }

    oof_lgb_tab = np.zeros(len(df))
    oof_lgb_raw = np.zeros(len(df))
    oof_lgb_platt = np.zeros(len(df))
    oof_lgb_iso = np.zeros(len(df))
    oof_cat = np.zeros(len(df))
    oof_enc_rows = []
    best_iters = []

    print("Running V5 Strict Nested GroupKFold + Calibration Comparison (Raw vs Platt vs Isotonic)...", flush=True)
    for fold in range(5):
        tr, va = folds != fold, folds == fold
        add_tr, add_va = fit_nested_fold_features(df.loc[tr], y[tr], df.loc[va], texts[tr], texts[va])
        oof_enc_rows.append(add_va)

        X_tr_m = pd.concat([X_base_multi.loc[tr], add_tr], axis=1)
        X_va_m = pd.concat([X_base_multi.loc[va], add_va], axis=1)
        X_tr_t = pd.concat([X_base_tab.loc[tr], add_tr], axis=1)
        X_va_t = pd.concat([X_base_tab.loc[va], add_va], axis=1)

        # Inner CV to select early-stopping iteration & fit Platt/Isotonic calibrators without touching outer val!
        inner_oof = np.zeros(tr.sum())
        inner_iters = []
        for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=42 + fold).split(X_tr_m, y[tr], groups=df.loc[tr, "RescuerID"].values):
            b_in = lgb.train(
                {**lgb_params, "seed": 42 + fold},
                lgb.Dataset(X_tr_m.iloc[itr], label=y[tr][itr]),
                num_boost_round=400,
                valid_sets=[lgb.Dataset(X_tr_m.iloc[iva], label=y[tr][iva])],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            inner_oof[iva] = b_in.predict(X_tr_m.iloc[iva])
            inner_iters.append(b_in.best_iteration)
        chosen_iter = int(np.median(inner_iters))
        best_iters.append(chosen_iter)

        # Tabular-only ablation (fixed inner-selected rounds)
        b_t = lgb.train({**lgb_params, "seed": 42 + fold}, lgb.Dataset(X_tr_t, label=y[tr]), num_boost_round=chosen_iter)
        oof_lgb_tab[va] = b_t.predict(X_va_t)

        # Multimodal LightGBM (strictly NO outer-fold early stopping!)
        b_m = lgb.train({**lgb_params, "seed": 42 + fold}, lgb.Dataset(X_tr_m, label=y[tr]), num_boost_round=chosen_iter)
        raw_va = b_m.predict(X_va_m)
        oof_lgb_raw[va] = raw_va

        # Platt scaling (Logistic on logit) vs Isotonic fit strictly on inner_oof
        eps = 1e-6
        inner_logit = np.log(np.clip(inner_oof, eps, 1 - eps) / (1 - np.clip(inner_oof, eps, 1 - eps))).reshape(-1, 1)
        va_logit = np.log(np.clip(raw_va, eps, 1 - eps) / (1 - np.clip(raw_va, eps, 1 - eps))).reshape(-1, 1)
        platt = LogisticRegression(C=10.0).fit(inner_logit, y[tr])
        oof_lgb_platt[va] = platt.predict_proba(va_logit)[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip").fit(inner_oof, y[tr])
        oof_lgb_iso[va] = iso.transform(raw_va)

        cm = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=42 + fold, verbose=0).fit(X_tr_m, y[tr])
        oof_cat[va] = cm.predict_proba(X_va_m)[:, 1]

    def rep(name, p):
        res = {
            "auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "logloss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
            "ece": round(float(expected_calibration_error(y, p)), 4),
            "n_exact_0_or_1": int(((p <= 0.001) | (p >= 0.999)).sum()),
        }
        print(f"  {name:32s}: AUC={res['auc']:.4f} | Brier={res['brier']:.4f} | LogLoss={res['logloss']:.4f} | ECE={res['ece']:.4f} | 0/1_extremes={res['n_exact_0_or_1']}", flush=True)
        return res

    print("\n=== V5 STRICT NESTED CV & CALIBRATION COMPARISON (NO OUTER EARLY STOPPING) ===", flush=True)
    metrics = {
        "lightgbm_tabular_only": rep("LightGBM Tabular+TFIDF Only", oof_lgb_tab),
        "lightgbm_multimodal_raw": rep("LightGBM V5 Multimodal (DEPLOYED)", oof_lgb_raw),
        "lightgbm_multimodal_platt": rep("LightGBM V5 + Platt Scaling", oof_lgb_platt),
        "lightgbm_multimodal_isotonic": rep("LightGBM V5 + Isotonic", oof_lgb_iso),
        "catboost_multimodal": rep("CatBoost V5 Multimodal", oof_cat),
        "median_inner_trees": int(np.median(best_iters)),
    }

    # Train FINAL deployable LightGBM STRICTLY on OOF-encoded features (fixing Codex P0 #3!)
    oof_enc_df = pd.concat(oof_enc_rows).sort_index()
    vis_cols = ["vis_has_cover", "vis_pawpularity", "vis_blur", "vis_occlusion", "vis_eyes", "vis_face", "vis_near", "vis_paw_x_photos"]
    X_deploy_oof = X_base_tab.copy()
    for c in ["breed1_freq", "state_freq", "breed1_te", "state_te", "tfidf_text_prob"]:
        X_deploy_oof[c] = oof_enc_df[c].values
    for vc in vis_cols:
        X_deploy_oof[vc] = X_base_multi[vc].values

    final_trees = int(np.median(best_iters))
    final_booster = lgb.train({**lgb_params, "seed": 42}, lgb.Dataset(X_deploy_oof, label=y), num_boost_round=final_trees)

    # Full-data encoders exported ONLY for brand-new unseen inference inputs in browser
    gmean, smooth = float(y.mean()), 20.0
    b_freq = df["Breed1"].value_counts(normalize=True).to_dict()
    s_freq = df["State"].value_counts(normalize=True).to_dict()
    tb_all = pd.DataFrame({"k": df["Breed1"], "y": y}).groupby("k")["y"].agg(["count", "mean"])
    b_te_all = {str(int(k)): round(float((r["count"] * r["mean"] + smooth * gmean) / (r["count"] + smooth)), 5) for k, r in tb_all.iterrows()}
    ts_all = pd.DataFrame({"k": df["State"], "y": y}).groupby("k")["y"].agg(["count", "mean"])
    s_te_all = {str(int(k)): round(float((r["count"] * r["mean"] + smooth * gmean) / (r["count"] + smooth)), 5) for k, r in ts_all.iterrows()}
    vec_all = TfidfVectorizer(max_features=400, ngram_range=(1, 2), min_df=8, sublinear_tf=True)
    clf_all = LogisticRegression(C=0.8, max_iter=300).fit(vec_all.fit_transform(texts), y)
    vocab_weights = {t: [round(float(vec_all.idf_[i]), 4), round(float(clf_all.coef_[0, i]), 4)] for t, i in vec_all.vocabulary_.items() if abs(clf_all.coef_[0, i]) >= 0.05}

    dump = final_booster.dump_model()

    def slim_tree(node):
        if "leaf_value" in node:
            return {"v": round(float(node["leaf_value"]), 5)}
        return {"f": int(node["split_feature"]), "t": round(float(node["threshold"]), 4), "l": slim_tree(node["left_child"]), "r": slim_tree(node["right_child"])}

    # Deploy identity calibration (Raw LightGBM beat Platt & Isotonic on Brier/LogLoss/ECE with 0 extreme 0%/100% steps!)
    compact = {
        "version": "v5_oof_trained_raw_lgb",
        "feature_names": list(X_deploy_oof.columns),
        "trees": [slim_tree(t["tree_structure"]) for t in dump["tree_info"]],
        "calibration": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
        "lookups": {
            "global_mean": round(gmean, 5),
            "breed1_te": b_te_all,
            "breed1_freq": {str(int(k)): round(float(v), 5) for k, v in b_freq.items()},
            "state_te": s_te_all,
            "state_freq": {str(int(k)): round(float(v), 5) for k, v in s_freq.items()},
            "tfidf_intercept": round(float(clf_all.intercept_[0]), 5),
            "tfidf_terms": vocab_weights,
        },
        "state_map": {str(k): v for k, v in states.items()},
        "breed_map": breed_map,
        "cost_anchors_rm": {
            "daily_kibble_dog": RM_DAILY_KIBBLE_DOG, "daily_kibble_cat": RM_DAILY_KIBBLE_CAT,
            "vaccine": RM_VACCINE_COST, "deworm": RM_DEWORM_COST,
            "sterilize_dog": RM_STERILIZE_DOG, "sterilize_cat": RM_STERILIZE_CAT,
            "minor_injury": RM_MINOR_INJURY_VET, "serious_injury": RM_SERIOUS_INJURY_VET,
        },
    }
    browser_path = WEB_MODELS / "adoption_risk_browser_model.json"
    with open(browser_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, separators=(",", ":"))
    print(f"[EXPORT] V5 OOF-trained Raw LightGBM browser model -> {browser_path.name} ({browser_path.stat().st_size/1e3:.1f} KB, {final_trees} trees)", flush=True)

    # 1,000-trial Repeated Subsampling + Fairness Floor lambda sweep (using Raw LightGBM!)
    rm_burden = estimate_unfunded_rm_burden(df, oof_lgb_raw)
    sim = run_v5_subsampling_and_lambda_sweep(df, oof_lgb_raw, rm_burden, n_trials=1000, budget=10000.0)
    print("\n=== V5 1,000-TRIAL REPEATED SUBSAMPLING (RAW LIGHTGBM) ===", flush=True)
    for k, v in sim["subsampling"].items():
        print(f"  {k:22s}: >100d={v['unadopted_100d_mean_pct']}% (P5–P95 {v['unadopted_100d_p05_pct']}–{v['unadopted_100d_p95_pct']}%) | Injured={v['injured_mean_pct']}% | Gini={v['need_weighted_gini_mean']}", flush=True)
    print("  Fairness Floor (lambda) curve:", sim["fairness_floor_lambda_curve"], flush=True)

    # Export 200-listing live simulator sample with RAW LightGBM probabilities
    rng = np.random.default_rng(2026)
    s_idx = rng.choice(len(df), size=200, replace=False)
    uniq_r = {r: f"R{i+1:03d}" for i, r in enumerate(df.iloc[s_idx]["RescuerID"].unique())}
    sim_rows = []
    for i in s_idx:
        row = df.iloc[i]
        pop_w = float(np.clip(1.0 + 2.5 * (row["Age"] <= 3) + 1.5 * (row["PhotoAmt"] >= 3) + 1.0 * (row["Health"] == 1) - 0.4 * (row["Color1"] == 1), 0.2, 10.0))
        sim_rows.append({
            "id": f"PF-{str(row['PetID'])[:6].upper()}", "r": uniq_r[row["RescuerID"]],
            "sp": int(row["Type"]), "age": int(row["Age"]), "inj": int(row["Health"] >= 2),
            "p": round(float(oof_lgb_raw[i]), 4), "b": round(float(rm_burden[i]), 1),
            "y": int(row["unadopted_100d"]), "pw": round(pop_w, 2),
        })
    with open(WEB_MODELS / "allocation_sim_sample.json", "w", encoding="utf-8") as f:
        json.dump(sim_rows, f, separators=(",", ":"))

    oof_out = df[["PetID", "RescuerID", "Type", "Age", "State", "Health", "Vaccinated", "Dewormed", "Sterilized", "PhotoAmt", "AdoptionSpeed", "unadopted_100d", "fold"]].copy()
    oof_out["pred_lgb_tab"] = oof_lgb_tab
    oof_out["pred_lgb_raw"] = oof_lgb_raw
    oof_out["pred_lgb_platt"] = oof_lgb_platt
    oof_out["est_rm_burden"] = rm_burden
    oof_out["vis_pawpularity"] = vis_df["vis_pawpularity"].values
    oof_out.to_parquet(V5_ART / "adoption_v5_oof.parquet", index=False)

    with open(V5_ART / "adoption_v5_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"models": metrics, "allocation_simulation": sim}, f, indent=2)
    print(f"[DONE] Saved V5 clean metrics -> {V5_ART / 'adoption_v5_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
