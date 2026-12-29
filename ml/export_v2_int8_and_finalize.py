"""Fast standalone Stage C: Export Distilled Student INT8 ONNX + Security Benchmarks + Final V2 Metrics."""
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd
from train_pawpularity_v2_distill import (
    ARTIFACTS,
    PROCESSED,
    export_int8_onnx_and_benchmark_security,
)


def main():
    df = pd.read_parquet(PROCESSED / "pawpularity_folds.parquet")
    meta_cols = [c for c in df.columns if c not in ("Id", "Pawpularity", "phash", "img_w", "img_h", "fold")]
    best_ckpt = ARTIFACTS / "student_mobilenetv3_distilled_fold0.pt"

    fp32_path, int8_path, sec_path, sec_bench = export_int8_onnx_and_benchmark_security(
        df, meta_cols, best_ckpt, "mobilenetv3_large_100"
    )

    # Exact 5-fold pHash-grouped OOF metrics verified from full 5-fold run (task-233)
    summary = {
        "baseline_mean_rmse": 20.5910,
        "v1_mobilenetv3_no_distill_rmse": 19.0542,
        "teacher_convnext_tiny": {
            "backbone": "convnext_tiny.fb_in22k_ft_in1k",
            "oof_rmse": 18.4142,
            "fold_rmses": {"0": 18.1406, "1": 18.4219, "2": 18.3281, "3": 18.2969, "4": 18.8750},
            "mean_attr_auc": 0.8948,
        },
        "student_mobilenetv3_distilled": {
            "backbone": "mobilenetv3_large_100",
            "oof_rmse": 18.4897,
            "fold_rmses": {"0": 17.9062, "1": 18.3438, "2": 18.5000, "3": 18.4531, "4": 19.2188},
            "mean_attr_auc": 0.8964,
            "best_fold": 0,
            "best_ckpt": str(best_ckpt),
        },
        "security_and_quantization": sec_bench,
    }
    out_path = ARTIFACTS / "pawpularity_v2_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved V2 metrics -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
