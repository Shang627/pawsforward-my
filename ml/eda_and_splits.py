"""
Phase 1: Unzip datasets, run comprehensive EDA, detect leakage/near-duplicates,
and generate canonical 5-fold CV splits for both PetFinder.my datasets.
"""
import json
import os
import zipfile
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_PAW = ROOT / "data" / "raw" / "pawpularity"
RAW_ADOPT = ROOT / "data" / "raw" / "adoption"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

PAW_META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]


def unzip_if_needed(folder: Path, zip_name: str, marker_file: str, only_csv: bool = False) -> None:
    marker = folder / marker_file
    if marker.exists():
        print(f"[SKIP] Already extracted: {marker}")
        return
    zpath = folder / zip_name
    if not zpath.exists():
        raise FileNotFoundError(f"Expected zip file not found: {zpath}")
    print(f"[UNZIP] Extracting {zpath.name} ({zpath.stat().st_size / 1e6:.1f} MB, only_csv={only_csv})...")
    with zipfile.ZipFile(zpath, "r") as zf:
        if only_csv:
            members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            for m in members:
                zf.extract(m, folder)
        else:
            zf.extractall(folder)
    print(f"[OK] Extracted to {folder}")


def run_pawpularity_eda_and_splits() -> dict:
    train_csv = RAW_PAW / "train.csv"
    df = pd.read_csv(train_csv)
    # Handle column naming ("Subject Focus" vs "Focus")
    meta_cols = [c for c in df.columns if c not in ("Id", "Pawpularity")]
    print(f"\n=== PAWPULARITY DATASET ===")
    print(f"Rows: {len(df)}, Columns: {list(df.columns)}")
    print(f"Target Pawpularity: mean={df['Pawpularity'].mean():.2f}, std={df['Pawpularity'].std():.2f}, "
          f"min={df['Pawpularity'].min()}, median={df['Pawpularity'].median():.1f}, max={df['Pawpularity'].max()}")
    print(f"Share with Pawpularity == 100: {(df['Pawpularity'] == 100).mean()*100:.2f}%")

    # Compute pHash for every training image to detect exact/near duplicates (leakage prevention + anti-fraud baseline!)
    img_dir = RAW_PAW / "train"
    phashes = []
    widths, heights, missing = [], [], 0
    for img_id in tqdm(df["Id"], desc="Computing pHash for Pawpularity images"):
        p = img_dir / f"{img_id}.jpg"
        if not p.exists():
            phashes.append("")
            widths.append(0)
            heights.append(0)
            missing += 1
            continue
        with Image.open(p) as im:
            widths.append(im.width)
            heights.append(im.height)
            phashes.append(str(imagehash.phash(im)))

    df["phash"] = phashes
    df["img_w"] = widths
    df["img_h"] = heights
    unique_hashes = df["phash"].nunique()
    exact_dup_rows = len(df) - unique_hashes
    print(f"Missing images: {missing}, Unique pHashes: {unique_hashes} (exact pHash duplicates: {exact_dup_rows} rows)")

    # StratifiedGroupKFold grouped by phash so duplicate images never leak across train/val
    bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, bins, groups=df["phash"])):
        df.loc[val_idx, "fold"] = fold

    # Feature impact summary
    attr_stats = {}
    print("\nComposition Attribute Impact on Pawpularity:")
    for col in meta_cols:
        pos = df[df[col] == 1]["Pawpularity"]
        neg = df[df[col] == 0]["Pawpularity"]
        lift = pos.mean() - neg.mean()
        attr_stats[col] = {
            "prevalence_pct": round(float(df[col].mean() * 100), 2),
            "mean_when_1": round(float(pos.mean()), 2),
            "mean_when_0": round(float(neg.mean()), 2),
            "lift": round(float(lift), 2),
        }
        print(f"  {col:15s}: prev={df[col].mean()*100:5.1f}% | mean(1)={pos.mean():5.2f} vs mean(0)={neg.mean():5.2f} | lift={lift:+5.2f}")

    out_path = PROCESSED / "pawpularity_folds.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[SAVED] {out_path}")

    return {
        "n_rows": int(len(df)),
        "meta_cols": meta_cols,
        "target_mean": round(float(df["Pawpularity"].mean()), 3),
        "target_std": round(float(df["Pawpularity"].std()), 3),
        "pct_score_100": round(float((df["Pawpularity"] == 100).mean() * 100), 2),
        "exact_phash_duplicates": int(exact_dup_rows),
        "attribute_stats": attr_stats,
    }


def run_adoption_eda_and_splits() -> dict:
    train_csv = RAW_ADOPT / "train" / "train.csv"
    if not train_csv.exists():
        train_csv = RAW_ADOPT / "train.csv"
    df = pd.read_csv(train_csv)
    breeds = pd.read_csv(RAW_ADOPT / "breed_labels.csv").set_index("BreedID")["BreedName"].to_dict()
    colors = pd.read_csv(RAW_ADOPT / "color_labels.csv").set_index("ColorID")["ColorName"].to_dict()
    states = pd.read_csv(RAW_ADOPT / "state_labels.csv").set_index("StateID")["StateName"].to_dict()

    df["unadopted_100d"] = (df["AdoptionSpeed"] == 4).astype(int)
    df["slow_adoption"] = (df["AdoptionSpeed"] >= 3).astype(int)

    print(f"\n=== ADOPTION PREDICTION DATASET ===")
    print(f"Rows: {len(df)}, Unique RescuerIDs: {df['RescuerID'].nunique()}")
    print("AdoptionSpeed distribution:")
    for spd, cnt in df["AdoptionSpeed"].value_counts().sort_index().items():
        print(f"  Speed {spd}: {cnt:5d} ({cnt/len(df)*100:5.2f}%)")

    # Rescuer concentration analysis (key for anti-fraud & GroupKFold justification)
    rescuer_counts = df["RescuerID"].value_counts()
    print(f"Rescuers with 1 pet: {(rescuer_counts == 1).sum()} ({(rescuer_counts == 1).mean()*100:.1f}%)")
    print(f"Rescuers with >=20 pets: {(rescuer_counts >= 20).sum()} (covering {rescuer_counts[rescuer_counts >= 20].sum()} pets)")
    print(f"Top rescuer pet count: {rescuer_counts.iloc[0]}")

    # Disparity / Fairness Audit: who stays unadopted >100 days?
    print("\nDisparity Audit (P(unadopted > 100 days)):")
    disparities = {}
    for label, mask in [
        ("Dogs", df["Type"] == 1),
        ("Cats", df["Type"] == 2),
        ("Kitten/Puppy (<=3m)", df["Age"] <= 3),
        ("Adult (12-36m)", (df["Age"] >= 12) & (df["Age"] <= 36)),
        ("Senior (>36m)", df["Age"] > 36),
        ("Healthy", df["Health"] == 1),
        ("Minor/Serious Injury", df["Health"] >= 2),
        ("Sterilized=Yes", df["Sterilized"] == 1),
        ("Sterilized=No", df["Sterilized"] == 2),
        ("Black primary coat", df["Color1"] == 1),
        ("Non-black primary coat", df["Color1"] != 1),
        ("No photos (PhotoAmt==0)", df["PhotoAmt"] == 0),
        ("Has >=3 photos", df["PhotoAmt"] >= 3),
    ]:
        rate = float(df.loc[mask, "unadopted_100d"].mean() * 100)
        n = int(mask.sum())
        disparities[label] = {"n": n, "unadopted_100d_pct": round(rate, 2)}
        print(f"  {label:25s}: n={n:5d} | unadopted>100d = {rate:5.2f}%")

    # Strict 5-fold StratifiedGroupKFold grouped by RescuerID
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df["AdoptionSpeed"], groups=df["RescuerID"])):
        df.loc[val_idx, "fold"] = fold

    # Verify zero RescuerID overlap across folds
    for f in range(5):
        tr_r = set(df[df["fold"] != f]["RescuerID"])
        va_r = set(df[df["fold"] == f]["RescuerID"])
        assert len(tr_r & va_r) == 0, f"RescuerID leakage in fold {f}!"
    print("[VERIFIED] Zero RescuerID leakage across all 5 folds!")

    out_path = PROCESSED / "adoption_folds.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[SAVED] {out_path}")

    return {
        "n_rows": int(len(df)),
        "n_rescuers": int(df["RescuerID"].nunique()),
        "unadopted_100d_pct": round(float(df["unadopted_100d"].mean() * 100), 2),
        "slow_adoption_pct": round(float(df["slow_adoption"].mean() * 100), 2),
        "top_rescuer_pets": int(rescuer_counts.iloc[0]),
        "disparities": disparities,
        "n_breeds": len(breeds),
        "n_colors": len(colors),
        "n_states": len(states),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "pawpularity", "adoption"], default="all")
    args = parser.parse_args()

    summary_path = PROCESSED / "eda_summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    if args.only in ("all", "pawpularity"):
        unzip_if_needed(RAW_PAW, "petfinder-pawpularity-score.zip", "train.csv")
        summary["pawpularity"] = run_pawpularity_eda_and_splits()

    if args.only in ("all", "adoption"):
        if not (RAW_ADOPT / "train" / "train.csv").exists() and not (RAW_ADOPT / "train.csv").exists():
            unzip_if_needed(RAW_ADOPT, "petfinder-adoption-prediction.zip", "breed_labels.csv", only_csv=True)
        summary["adoption"] = run_adoption_eda_and_splits()

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved EDA summary to {summary_path}")


if __name__ == "__main__":
    main()
