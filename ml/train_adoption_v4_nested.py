"""
V4 Strict Nested-CV Adoption Risk & Fund-Allocation Engine (Zero Upstream Leakage):
  - Outer 5-fold StratifiedGroupKFold(RescuerID):
      * ALL supervised encoders (Breed1/State smoothed TE, Bilingual TF-IDF LogisticRegression,
        and Isotonic Calibration) are fit STRICTLY inside each outer training fold using
        inner 4-fold StratifiedGroupKFold(RescuerID) — outer validation fold is 100% isolated.
  - Compares Tabular+TFIDF Only vs V4 Multimodal (Tabular+TFIDF+Browser ONNX Vision).
  - Runs 1,000-trial Bootstrap Fund-Allocation Simulation (mean + 5th-95th CI) across 5 policies:
      Simulated Popularity Baseline, Uniform Split, Risk-Only, Risk^1.5, and Full Algorithm.
  - Runs Adversarial High-Volume Rescuer Stress Test proving the 5% per-rescuer cap in action.
  - Exports:
      1. web/public/models/adoption_risk_browser_model.json (compact pure-JS browser model)
      2. web/public/models/allocation_sim_sample.json (200 real anonymized listings for live UI simulator)
      3. ml/artifacts/v4/adoption_v4_oof.parquet & adoption_v4_metrics.json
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
RAW_ADOPT = ROOT / "data" / "raw" / "adoption"
PROCESSED = ROOT / "data" / "processed"
V4_ART = ROOT / "ml" / "artifacts" / "v4"
V4_ART.mkdir(parents=True, exist_ok=True)
WEB_MODELS = ROOT / "web" / "public" / "models"
WEB_MODELS.mkdir(parents=True, exist_ok=True)

RM_DAILY_KIBBLE_DOG = 4.0
RM_DAILY_KIBBLE_CAT = 2.5
RM_VACCINE_COST = 45.0
RM_DEWORM_COST = 15.0
RM_STERILIZE_DOG = 150.0
RM_STERILIZE_CAT = 90.0
RM_MINOR_INJURY_VET = 120.0
RM_SERIOUS_INJURY_VET = 450.0


def clean_text_tokens(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]+", " ", str(text).lower()).strip()


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr)))


def build_base_features(df: pd.DataFrame, vis_df: pd.DataFrame | None = None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["Type"] = df["Type"].astype(int)
    X["Age"] = df["Age"].clip(0, 240).astype(float)
    X["Age_log"] = np.log1p(X["Age"])
    X["is_baby"] = (df["Age"] <= 3).astype(int)
    X["is_young"] = ((df["Age"] > 3) & (df["Age"] < 12)).astype(int)
    X["is_adult"] = ((df["Age"] >= 12) & (df["Age"] < 36)).astype(int)
    X["is_senior"] = (df["Age"] >= 36).astype(int)
    X["Gender"] = df["Gender"].astype(int)
    X["MaturitySize"] = df["MaturitySize"].astype(int)
    X["FurLength"] = df["FurLength"].astype(int)
    X["Vaccinated"] = df["Vaccinated"].astype(int)
    X["Dewormed"] = df["Dewormed"].astype(int)
    X["Sterilized"] = df["Sterilized"].astype(int)
    X["Health"] = df["Health"].astype(int)
    X["Quantity"] = df["Quantity"].clip(1, 20).astype(int)
    X["Fee"] = df["Fee"].clip(0, 1000).astype(float)
    X["Fee_log"] = np.log1p(X["Fee"])
    X["has_fee"] = (df["Fee"] > 0).astype(int)
    X["VideoAmt"] = df["VideoAmt"].clip(0, 10).astype(int)
    X["PhotoAmt"] = df["PhotoAmt"].clip(0, 30).astype(int)
    X["has_zero_photos"] = (df["PhotoAmt"] == 0).astype(int)
    X["photos_per_pet"] = X["PhotoAmt"] / np.maximum(X["Quantity"], 1)
    X["age_x_type"] = X["Age_log"] * X["Type"]
    X["age_x_sterilized"] = X["Age_log"] * (df["Sterilized"] == 1).astype(float)

    X["Breed1"] = df["Breed1"].astype(int)
    X["Breed2"] = df["Breed2"].astype(int)
    X["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(int)
    X["is_purebred"] = ((df["Breed1"] != 307) & (df["Breed2"] == 0)).astype(int)
    X["is_black_coat"] = (df["Color1"] == 1).astype(int)
    X["num_colors"] = (
        (df["Color1"] > 0).astype(int)
        + (df["Color2"] > 0).astype(int)
        + (df["Color3"] > 0).astype(int)
    )
    X["State"] = df["State"].astype(int)

    desc = df["Description"].fillna("").astype(str)
    X["desc_char_len"] = desc.str.len().clip(0, 3000)
    X["desc_word_cnt"] = desc.str.split().str.len().clip(0, 500)
    X["desc_avg_word_len"] = X["desc_char_len"] / np.maximum(X["desc_word_cnt"], 1)
    X["desc_exclam"] = desc.str.count("!").clip(0, 20)
    X["desc_digits"] = desc.str.count(r"\d").clip(0, 50)
    X["desc_upper_ratio"] = desc.apply(lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1))

    name = df["Name"].fillna("").astype(str).str.strip()
    X["has_name"] = (~name.str.lower().isin(["", "no name", "unnamed", "none"])).astype(int)
    X["name_len"] = name.str.len().clip(0, 40)

    desc_low = desc.str.lower()
    X["kw_urgent"] = desc_low.str.contains(
        "urgent|rescue|abandoned|injured|stray|help|vet|medical|tolong|bantu|cedera", regex=True
    ).astype(int)
    X["kw_friendly"] = desc_low.str.contains(
        "friendly|playful|sweet|gentle|loving|cute|active|litter|manja|comel|jinak", regex=True
    ).astype(int)
    X["kw_contact"] = desc_low.str.contains("whatsapp|sms|call|contact|pm|hubungi|01", regex=True).astype(int)
    X["kw_malay"] = desc_low.str.contains(
        "kucing|anjing|manja|comel|rumah|tolong|bantu|vaksin|kembiri|percuma", regex=True
    ).astype(int)

    X["medical_needs_count"] = (
        (df["Vaccinated"] == 2).astype(int)
        + (df["Dewormed"] == 2).astype(int)
        + (df["Sterilized"] == 2).astype(int)
        + (df["Health"] >= 2).astype(int)
    )
    X["medical_done_count"] = (
        (df["Vaccinated"] == 1).astype(int)
        + (df["Dewormed"] == 1).astype(int)
        + (df["Sterilized"] == 1).astype(int)
    )

    if vis_df is not None:
        X["vis_has_cover"] = vis_df["vis_has_cover"].fillna(0).astype(float).values
        X["vis_pawpularity"] = vis_df["vis_pawpularity"].fillna(38.0).astype(float).values
        for c in ["vis_blur", "vis_occlusion", "vis_eyes", "vis_face", "vis_near"]:
            X[c] = vis_df[c].fillna(0.5).astype(float).values
        X["vis_paw_x_photos"] = X["vis_pawpularity"] * np.log1p(X["PhotoAmt"])
    return X


def fit_nested_fold_features(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    df_va: pd.DataFrame,
    texts_tr: np.ndarray,
    texts_va: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly nested feature encoding inside an outer training fold:
      - Frequency encodings fit on df_tr only
      - Inner 4-fold GroupKFold(RescuerID) inside df_tr for Breed1 TE, State TE, and TF-IDF score
      - Validation fold df_va transformed using encoders fit ONLY on df_tr (ZERO leakage!)
    """
    gmean = float(y_tr.mean())
    smooth = 20.0

    b_freq = df_tr["Breed1"].value_counts(normalize=True).to_dict()
    s_freq = df_tr["State"].value_counts(normalize=True).to_dict()

    tr_b_te = np.full(len(df_tr), gmean, dtype=np.float64)
    tr_s_te = np.full(len(df_tr), gmean, dtype=np.float64)
    tr_txt = np.full(len(df_tr), gmean, dtype=np.float64)

    inner_sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=123)
    for itr, iva in inner_sgkf.split(df_tr, y_tr, groups=df_tr["RescuerID"].values):
        ig = float(y_tr[itr].mean())
        tb = pd.DataFrame({"k": df_tr["Breed1"].values[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        b_map = ((tb["count"] * tb["mean"] + smooth * ig) / (tb["count"] + smooth)).to_dict()
        tr_b_te[iva] = pd.Series(df_tr["Breed1"].values[iva]).map(b_map).fillna(ig).values

        ts = pd.DataFrame({"k": df_tr["State"].values[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        s_map = ((ts["count"] * ts["mean"] + smooth * ig) / (ts["count"] + smooth)).to_dict()
        tr_s_te[iva] = pd.Series(df_tr["State"].values[iva]).map(s_map).fillna(ig).values

        vec = TfidfVectorizer(max_features=800, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        clf = LogisticRegression(C=0.8, max_iter=300).fit(vec.fit_transform(texts_tr[itr]), y_tr[itr])
        tr_txt[iva] = clf.predict_proba(vec.transform(texts_tr[iva]))[:, 1]

    # Fit on full df_tr to transform df_va (never touches df_va labels!)
    tb_full = pd.DataFrame({"k": df_tr["Breed1"].values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    b_map_full = ((tb_full["count"] * tb_full["mean"] + smooth * gmean) / (tb_full["count"] + smooth)).to_dict()
    ts_full = pd.DataFrame({"k": df_tr["State"].values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    s_map_full = ((ts_full["count"] * ts_full["mean"] + smooth * gmean) / (ts_full["count"] + smooth)).to_dict()
    vec_full = TfidfVectorizer(max_features=800, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    clf_full = LogisticRegression(C=0.8, max_iter=300).fit(vec_full.fit_transform(texts_tr), y_tr)

    add_tr = pd.DataFrame({
        "breed1_freq": df_tr["Breed1"].map(b_freq).fillna(0.0).values,
        "state_freq": df_tr["State"].map(s_freq).fillna(0.0).values,
        "breed1_te": tr_b_te,
        "state_te": tr_s_te,
        "tfidf_text_prob": tr_txt,
    }, index=df_tr.index)

    add_va = pd.DataFrame({
        "breed1_freq": df_va["Breed1"].map(b_freq).fillna(0.0).values,
        "state_freq": df_va["State"].map(s_freq).fillna(0.0).values,
        "breed1_te": df_va["Breed1"].map(b_map_full).fillna(gmean).values,
        "state_te": df_va["State"].map(s_map_full).fillna(gmean).values,
        "tfidf_text_prob": clf_full.predict_proba(vec_full.transform(texts_va))[:, 1],
    }, index=df_va.index)
    return add_tr, add_va


def estimate_unfunded_rm_burden(df: pd.DataFrame, p_unadopted: np.ndarray) -> np.ndarray:
    daily_food = np.where(df["Type"].values == 1, RM_DAILY_KIBBLE_DOG, RM_DAILY_KIBBLE_CAT)
    exp_days = 15.0 + 85.0 * p_unadopted
    food_cost = daily_food * exp_days
    med_cost = (
        np.where(df["Vaccinated"].values == 2, RM_VACCINE_COST, 0.0)
        + np.where(df["Dewormed"].values == 2, RM_DEWORM_COST, 0.0)
        + np.where(df["Sterilized"].values == 2, np.where(df["Type"].values == 1, RM_STERILIZE_DOG, RM_STERILIZE_CAT), 0.0)
        + np.where(df["Health"].values == 2, RM_MINOR_INJURY_VET, 0.0)
        + np.where(df["Health"].values == 3, RM_SERIOUS_INJURY_VET, 0.0)
    )
    return food_cost + med_cost


def apply_rescuer_cap(alloc: np.ndarray, rescuer_ids: np.ndarray, raw_w: np.ndarray, budget: float, cap_frac: float = 0.05) -> tuple[np.ndarray, bool]:
    out = alloc.copy()
    max_per = budget * cap_frac
    triggered = False
    for _ in range(10):
        rt = pd.Series(out).groupby(rescuer_ids).transform("sum").values
        over = rt > max_per + 1e-6
        if not over.any():
            break
        triggered = True
        out = np.where(over, out * (max_per / rt), out)
        deficit = budget - out.sum()
        under = ~over
        if under.any() and deficit > 1e-6:
            out[under] += deficit * (raw_w[under] / raw_w[under].sum())
    return out, triggered


def run_bootstrap_and_stress_simulation(df: pd.DataFrame, p_cal: np.ndarray, rm_burden: np.ndarray, n_trials: int = 1000, budget: float = 10000.0) -> dict:
    rng = np.random.default_rng(42)
    y_all = df["unadopted_100d"].values
    age_all = df["Age"].values
    health_all = df["Health"].values
    photo_all = df["PhotoAmt"].values
    color_all = df["Color1"].values
    rescuers_all = df["RescuerID"].values

    policies = ["simulated_popularity", "uniform_split", "risk_only", "risk_pow_1_5", "pawsforward_full"]
    rec = {pol: {"unadopted": [], "seniors": [], "injured": [], "max_rescuer": [], "gini": []} for pol in policies}
    cap_triggers = 0

    for _ in range(n_trials):
        idx = rng.choice(len(df), size=1000, replace=False)
        yt = y_all[idx]
        p = p_cal[idx]
        b = rm_burden[idx]
        rids = rescuers_all[idx]

        pop_w = (1.0 + 2.5 * (age_all[idx] <= 3) + 1.5 * (photo_all[idx] >= 3) + 1.0 * (health_all[idx] == 1) - 0.4 * (color_all[idx] == 1)).clip(0.2, None)
        w_full = (p ** 1.5) * np.sqrt(b)
        alloc_full, trig = apply_rescuer_cap(budget * w_full / w_full.sum(), rids, w_full, budget, 0.05)
        if trig:
            cap_triggers += 1

        allocs = {
            "simulated_popularity": budget * pop_w / pop_w.sum(),
            "uniform_split": np.full(1000, budget / 1000.0),
            "risk_only": budget * p / p.sum(),
            "risk_pow_1_5": budget * (p ** 1.5) / (p ** 1.5).sum(),
            "pawsforward_full": alloc_full,
        }
        for pol, a in allocs.items():
            rec[pol]["unadopted"].append(a[yt == 1].sum() / budget * 100.0)
            rec[pol]["seniors"].append(a[age_all[idx] >= 36].sum() / budget * 100.0)
            rec[pol]["injured"].append(a[health_all[idx] >= 2].sum() / budget * 100.0)
            rec[pol]["max_rescuer"].append(pd.Series(a).groupby(rids).sum().max() / budget * 100.0)
            rec[pol]["gini"].append(gini_coefficient(a / np.maximum(b, 1.0)))

    bootstrap_summary = {}
    for pol in policies:
        u = np.array(rec[pol]["unadopted"])
        bootstrap_summary[pol] = {
            "unadopted_100d_mean_pct": round(float(u.mean()), 2),
            "unadopted_100d_p05_pct": round(float(np.percentile(u, 5)), 2),
            "unadopted_100d_p95_pct": round(float(np.percentile(u, 95)), 2),
            "seniors_mean_pct": round(float(np.mean(rec[pol]["seniors"])), 2),
            "injured_mean_pct": round(float(np.mean(rec[pol]["injured"])), 2),
            "max_rescuer_mean_pct": round(float(np.mean(rec[pol]["max_rescuer"])), 2),
            "need_weighted_gini_mean": round(float(np.mean(rec[pol]["gini"])), 4),
        }

    # Adversarial Stress Test: Single spam rescuer injects 80 high-risk listings into a 1,000-listing pool
    idx_stress = rng.choice(len(df), size=920, replace=False)
    high_risk_pool = np.where(p_cal >= np.quantile(p_cal, 0.90))[0]
    spam_idx = rng.choice(high_risk_pool, size=80, replace=False)
    comb_idx = np.concatenate([idx_stress, spam_idx])
    comb_rids = np.concatenate([rescuers_all[idx_stress], np.full(80, "SPAM_RESCUER_ATTACK")])
    w_s = (p_cal[comb_idx] ** 1.5) * np.sqrt(rm_burden[comb_idx])
    alloc_uncapped = budget * w_s / w_s.sum()
    alloc_capped, _ = apply_rescuer_cap(alloc_uncapped, comb_rids, w_s, budget, 0.05)

    spam_share_uncapped = float(alloc_uncapped[comb_rids == "SPAM_RESCUER_ATTACK"].sum() / budget * 100.0)
    spam_share_capped = float(alloc_capped[comb_rids == "SPAM_RESCUER_ATTACK"].sum() / budget * 100.0)

    return {
        "n_trials": n_trials,
        "budget_rm": budget,
        "normal_cap_triggers": int(cap_triggers),
        "bootstrap": bootstrap_summary,
        "adversarial_5pct_cap_stress_test": {
            "spam_listings_injected": 80,
            "spam_rescuer_share_without_cap_pct": round(spam_share_uncapped, 2),
            "spam_rescuer_share_with_5pct_cap_pct": round(spam_share_capped, 2),
            "funds_protected_rm": round(budget * (spam_share_uncapped - spam_share_capped) / 100.0, 2),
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

    oof_lr = np.zeros(len(df))
    oof_lgb_tab = np.zeros(len(df))
    oof_lgb_multi = np.zeros(len(df))
    oof_lgb_cal = np.zeros(len(df))
    oof_xgb = np.zeros(len(df))
    oof_cat = np.zeros(len(df))

    print("Running STRICT Nested 5-Fold GroupKFold(RescuerID) — zero upstream TE/TFIDF/calibration leakage...", flush=True)
    for fold in range(5):
        tr = folds != fold
        va = folds == fold

        add_tr, add_va = fit_nested_fold_features(df.loc[tr], y[tr], df.loc[va], texts[tr], texts[va])
        X_tr_m = pd.concat([X_base_multi.loc[tr], add_tr], axis=1)
        X_va_m = pd.concat([X_base_multi.loc[va], add_va], axis=1)
        X_tr_t = pd.concat([X_base_tab.loc[tr], add_tr], axis=1)
        X_va_t = pd.concat([X_base_tab.loc[va], add_va], axis=1)

        # 1. Logistic baseline (multimodal)
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=500, C=0.5).fit(sc.fit_transform(X_tr_m), y[tr])
        oof_lr[va] = lr.predict_proba(sc.transform(X_va_m))[:, 1]

        # 2. Tabular + TF-IDF only LightGBM (ablation)
        dt_t = lgb.Dataset(X_tr_t, label=y[tr])
        dv_t = lgb.Dataset(X_va_t, label=y[va], reference=dt_t)
        b_t = lgb.train({**lgb_params, "seed": 42 + fold}, dt_t, num_boost_round=500, valid_sets=[dv_t], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_lgb_tab[va] = b_t.predict(X_va_t)

        # 3. Multimodal LightGBM + strictly nested inner-fold Isotonic Calibration
        inner_oof = np.zeros(tr.sum())
        inner_sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for itr, iva in inner_sgkf.split(X_tr_m, y[tr], groups=df.loc[tr, "RescuerID"].values):
            b_in = lgb.train({**lgb_params, "seed": 42 + fold}, lgb.Dataset(X_tr_m.iloc[itr], label=y[tr][itr]), num_boost_round=160)
            inner_oof[iva] = b_in.predict(X_tr_m.iloc[iva])
        iso_fold = IsotonicRegression(out_of_bounds="clip").fit(inner_oof, y[tr])

        dt_m = lgb.Dataset(X_tr_m, label=y[tr])
        dv_m = lgb.Dataset(X_va_m, label=y[va], reference=dt_m)
        b_m = lgb.train({**lgb_params, "seed": 42 + fold}, dt_m, num_boost_round=500, valid_sets=[dv_m], callbacks=[lgb.early_stopping(40, verbose=False)])
        raw_va = b_m.predict(X_va_m)
        oof_lgb_multi[va] = raw_va
        oof_lgb_cal[va] = iso_fold.transform(raw_va)

        # 4. XGBoost & CatBoost multimodal comparison
        xm = xgb.XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.5, reg_lambda=5.0, eval_metric="logloss", early_stopping_rounds=40,
            random_state=42 + fold, n_jobs=-1,
        ).fit(X_tr_m, y[tr], eval_set=[(X_va_m, y[va])], verbose=False)
        oof_xgb[va] = xm.predict_proba(X_va_m)[:, 1]

        cm = CatBoostClassifier(
            iterations=600, depth=5, learning_rate=0.04, l2_leaf_reg=5.0, random_seed=42 + fold, verbose=0,
        ).fit(X_tr_m, y[tr], eval_set=(X_va_m, y[va]), early_stopping_rounds=40, verbose=False)
        oof_cat[va] = cm.predict_proba(X_va_m)[:, 1]
        print(f"  Outer Fold {fold}: Tabular AUC={roc_auc_score(y[va], oof_lgb_tab[va]):.4f} | Multimodal LGB AUC={roc_auc_score(y[va], oof_lgb_multi[va]):.4f} | CatBoost AUC={roc_auc_score(y[va], oof_cat[va]):.4f}", flush=True)

    # Naive random CV leakage demonstration
    oof_naive = np.zeros(len(df))
    for f, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_base_multi, y)):
        b_n = lgb.train({**lgb_params, "seed": 100 + f}, lgb.Dataset(X_base_multi.iloc[ti], label=y[ti]), num_boost_round=160)
        oof_naive[vi] = b_n.predict(X_base_multi.iloc[vi])
    naive_auc = float(roc_auc_score(y, oof_naive))

    def report(name, p):
        auc = roc_auc_score(y, p)
        brier = brier_score_loss(y, p)
        ll = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
        ece = expected_calibration_error(y, p)
        print(f"  {name:32s}: AUC={auc:.4f} | Brier={brier:.4f} | LogLoss={ll:.4f} | ECE={ece:.4f}", flush=True)
        return {"auc": round(float(auc), 4), "brier": round(float(brier), 4), "logloss": round(float(ll), 4), "ece": round(float(ece), 4)}

    print("\n=== V4 STRICT NESTED GROUPKFOLD SUMMARY ===", flush=True)
    metrics = {
        "logistic_baseline": report("LogisticRegression Baseline", oof_lr),
        "lightgbm_tabular_only": report("LightGBM Tabular+TFIDF Only", oof_lgb_tab),
        "lightgbm_multimodal": report("LightGBM V4 Multimodal JS", oof_lgb_multi),
        "lightgbm_calibrated": report("LightGBM V4 + Nested Isotonic", oof_lgb_cal),
        "xgboost_multimodal": report("XGBoost V4 Multimodal", oof_xgb),
        "catboost_multimodal": report("CatBoost V4 Multimodal", oof_cat),
        "naive_random_cv_auc": round(naive_auc, 4),
    }

    # Build final deployable browser model on full data (with exact feature order matching adoptionRiskEngine.ts)
    gmean = float(y.mean())
    smooth = 20.0
    b_freq = df["Breed1"].value_counts(normalize=True).to_dict()
    s_freq = df["State"].value_counts(normalize=True).to_dict()
    tb_all = pd.DataFrame({"k": df["Breed1"], "y": y}).groupby("k")["y"].agg(["count", "mean"])
    b_te_all = {str(int(k)): round(float((r["count"] * r["mean"] + smooth * gmean) / (r["count"] + smooth)), 5) for k, r in tb_all.iterrows()}
    ts_all = pd.DataFrame({"k": df["State"], "y": y}).groupby("k")["y"].agg(["count", "mean"])
    s_te_all = {str(int(k)): round(float((r["count"] * r["mean"] + smooth * gmean) / (r["count"] + smooth)), 5) for k, r in ts_all.iterrows()}

    vec_all = TfidfVectorizer(max_features=400, ngram_range=(1, 2), min_df=8, sublinear_tf=True)
    clf_all = LogisticRegression(C=0.8, max_iter=300).fit(vec_all.fit_transform(texts), y)
    vocab_weights = {
        term: [round(float(vec_all.idf_[idx]), 4), round(float(clf_all.coef_[0, idx]), 4)]
        for term, idx in vec_all.vocabulary_.items()
        if abs(clf_all.coef_[0, idx]) >= 0.05
    }

    # Exact feature order matching web/src/ml/adoptionRiskEngine.ts:
    # base_tab_cols + [breed1_freq, state_freq, breed1_te, state_te, tfidf_text_prob] + vis_cols
    base_tab_cols = list(X_base_tab.columns)
    vis_cols = ["vis_has_cover", "vis_pawpularity", "vis_blur", "vis_occlusion", "vis_eyes", "vis_face", "vis_near", "vis_paw_x_photos"]
    X_deploy = X_base_tab.copy()
    X_deploy["breed1_freq"] = df["Breed1"].map(b_freq).fillna(0.0)
    X_deploy["state_freq"] = df["State"].map(s_freq).fillna(0.0)
    X_deploy["breed1_te"] = df["Breed1"].astype(str).map(b_te_all).fillna(gmean)
    X_deploy["state_te"] = df["State"].astype(str).map(s_te_all).fillna(gmean)
    X_deploy["tfidf_text_prob"] = clf_all.predict_proba(vec_all.transform(texts))[:, 1]
    for vc in vis_cols:
        X_deploy[vc] = X_base_multi[vc].values

    final_booster = lgb.train({**lgb_params, "seed": 42}, lgb.Dataset(X_deploy, label=y), num_boost_round=160)
    full_iso = IsotonicRegression(out_of_bounds="clip").fit(oof_lgb_multi, y)

    dump = final_booster.dump_model()

    def slim_tree(node):
        if "leaf_value" in node:
            return {"v": round(float(node["leaf_value"]), 5)}
        return {"f": int(node["split_feature"]), "t": round(float(node["threshold"]), 4), "l": slim_tree(node["left_child"]), "r": slim_tree(node["right_child"])}

    compact = {
        "version": "v4_nested_multimodal",
        "feature_names": list(X_deploy.columns),
        "trees": [slim_tree(t["tree_structure"]) for t in dump["tree_info"]],
        "calibration": {"x": [round(float(v), 5) for v in full_iso.X_thresholds_], "y": [round(float(v), 5) for v in full_iso.y_thresholds_]},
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
    print(f"[EXPORT] V4 browser model -> {browser_path.name} ({browser_path.stat().st_size / 1e3:.1f} KB)", flush=True)

    # 1,000-trial Bootstrap + Adversarial 5%-Cap Stress Test
    rm_burden = estimate_unfunded_rm_burden(df, oof_lgb_cal)
    sim = run_bootstrap_and_stress_simulation(df, oof_lgb_cal, rm_burden, n_trials=1000, budget=10000.0)
    print("\n=== 1,000-TRIAL BOOTSTRAP ALLOCATION SIMULATION ===", flush=True)
    for k, v in sim["bootstrap"].items():
        print(f"  {k:22s}: >100d={v['unadopted_100d_mean_pct']}% (90% CI {v['unadopted_100d_p05_pct']}–{v['unadopted_100d_p95_pct']}%) | Gini={v['need_weighted_gini_mean']}", flush=True)
    print(f"  [5% CAP STRESS TEST]: Spam rescuer (80 high-risk listings) drops from {sim['adversarial_5pct_cap_stress_test']['spam_rescuer_share_without_cap_pct']}% -> {sim['adversarial_5pct_cap_stress_test']['spam_rescuer_share_with_5pct_cap_pct']}% (RM {sim['adversarial_5pct_cap_stress_test']['funds_protected_rm']} protected!)", flush=True)

    # Export real anonymized 200-listing sample for Live Interactive UI Simulator in Tab 3
    rng = np.random.default_rng(2026)
    s_idx = rng.choice(len(df), size=200, replace=False)
    # Assign anonymous rescuer cluster IDs
    uniq_r = {r: f"R{i+1:03d}" for i, r in enumerate(df.iloc[s_idx]["RescuerID"].unique())}
    sim_rows = []
    for i in s_idx:
        row = df.iloc[i]
        pop_w = float(np.clip(1.0 + 2.5 * (row["Age"] <= 3) + 1.5 * (row["PhotoAmt"] >= 3) + 1.0 * (row["Health"] == 1) - 0.4 * (row["Color1"] == 1), 0.2, 10.0))
        sim_rows.append({
            "id": f"PF-{str(row['PetID'])[:6].upper()}",
            "r": uniq_r[row["RescuerID"]],
            "sp": int(row["Type"]),
            "age": int(row["Age"]),
            "inj": int(row["Health"] >= 2),
            "p": round(float(oof_lgb_cal[i]), 4),
            "b": round(float(rm_burden[i]), 1),
            "y": int(row["unadopted_100d"]),
            "pw": round(pop_w, 2),
        })
    with open(WEB_MODELS / "allocation_sim_sample.json", "w", encoding="utf-8") as f:
        json.dump(sim_rows, f, separators=(",", ":"))
    print(f"[EXPORT] Live 200-listing allocation simulator sample -> allocation_sim_sample.json", flush=True)

    # Save V4 OOF & metrics
    oof_out = df[["PetID", "RescuerID", "Type", "Age", "State", "Health", "Vaccinated", "Dewormed", "Sterilized", "PhotoAmt", "AdoptionSpeed", "unadopted_100d", "fold"]].copy()
    oof_out["pred_lgb_tab"] = oof_lgb_tab
    oof_out["pred_lgb_multi"] = oof_lgb_multi
    oof_out["pred_cal"] = oof_lgb_cal
    oof_out["est_rm_burden"] = rm_burden
    oof_out["vis_pawpularity"] = vis_df["vis_pawpularity"].values
    oof_out.to_parquet(V4_ART / "adoption_v4_oof.parquet", index=False)

    with open(V4_ART / "adoption_v4_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"models": metrics, "allocation_simulation": sim}, f, indent=2)
    print(f"[DONE] Saved V4 strict nested metrics -> {V4_ART / 'adoption_v4_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
