"""
Model 1: Multi-Task Vision Coach for PetFinder.my Pawpularity.
Simultaneously predicts:
  1. Pawpularity score (1-100, trained on [0,1] with BCEWithLogits + SmoothL1)
  2. 12 binary photo-composition attributes (Focus, Eyes, Face, Near, Action,
     Accessory, Group, Collage, Human, Occlusion, Info, Blur)
  3. Spatial feature map / CAM weights for browser-side visual explainability

Uses commercially permissive Apache-2.0 / MIT backbones (timm) and exports a
lightweight browser-ready ONNX model for $0-cost client-side inference.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, root_mean_squared_error
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_PAW = ROOT / "data" / "raw" / "pawpularity"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "ml" / "artifacts" / "pawpularity"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


class PawpularityDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, meta_cols: list[str], transform=None):
        self.ids = df["Id"].values
        self.targets = (df["Pawpularity"].values / 100.0).astype(np.float32)
        self.attrs = df[meta_cols].values.astype(np.float32)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_path = self.img_dir / f"{self.ids[idx]}.jpg"
        img = np.array(Image.open(img_path).convert("RGB"))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, torch.tensor(self.targets[idx]), torch.tensor(self.attrs[idx])


class MultiTaskPawNet(nn.Module):
    """Lightweight multi-task vision model returning pawpularity logit, 12 attr logits, and 7x7 CAM map."""

    def __init__(self, backbone_name: str = "mobilenetv3_large_100", pretrained: bool = True, num_attrs: int = 12):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="")
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feat_map = self.backbone.forward_features(dummy)
            in_ch = feat_map.shape[1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.25)
        self.paw_head = nn.Linear(in_ch, 1)
        self.attr_head = nn.Linear(in_ch, num_attrs)

    def forward(self, x):
        fmap = self.backbone.forward_features(x)          # [B, C, H, W]
        pooled = self.pool(fmap).flatten(1)               # [B, C]
        feat = self.drop(pooled)
        paw_logit = self.paw_head(feat).squeeze(-1)       # [B]
        attr_logits = self.attr_head(feat)                # [B, 12]
        # Lightweight Grad-free CAM: dot product of paw_head weights with spatial fmap
        w = self.paw_head.weight.view(1, -1, 1, 1)        # [1, C, 1, 1]
        cam = (fmap * w).sum(dim=1)                       # [B, H, W]
        return paw_logit, attr_logits, cam


class ExportWrapper(nn.Module):
    """Clean ONNX inference wrapper returning probabilities directly: (paw_score_0_100, attr_probs_12, cam_hw)."""

    def __init__(self, model: MultiTaskPawNet):
        super().__init__()
        self.model = model

    def forward(self, x):
        paw_logit, attr_logits, cam = self.model(x)
        paw_score = torch.sigmoid(paw_logit) * 100.0
        attr_probs = torch.sigmoid(attr_logits)
        return paw_score, attr_probs, cam


def get_transforms(img_size: int = 224):
    train_tf = A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_tf, val_tf


def train_fold(
    df: pd.DataFrame,
    meta_cols: list[str],
    fold: int,
    backbone: str,
    img_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    attr_loss_weight: float,
    device: torch.device,
):
    tr_df = df[df["fold"] != fold].reset_index(drop=True)
    va_df = df[df["fold"] == fold].reset_index(drop=True)
    train_tf, val_tf = get_transforms(img_size)
    img_dir = RAW_PAW / "train"

    tr_loader = DataLoader(
        PawpularityDataset(tr_df, img_dir, meta_cols, train_tf),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True,
        persistent_workers=True, prefetch_factor=4,
    )
    va_loader = DataLoader(
        PawpularityDataset(va_df, img_dir, meta_cols, val_tf),
        batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=4,
    )

    model = MultiTaskPawNet(backbone_name=backbone, pretrained=True, num_attrs=len(meta_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_rmse = 999.0
    best_preds = None
    best_attr_preds = None
    ckpt_path = ARTIFACTS / f"{backbone}_fold{fold}.pt"

    if ckpt_path.exists():
        print(f"  [Fold {fold}] Resuming from saved checkpoint {ckpt_path.name} (evaluating OOF)...", flush=True)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
        va_paw_preds, va_attr_preds = [], []
        with torch.no_grad():
            for imgs, _, _ in va_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    paw_logit, attr_logits, _ = model(imgs)
                va_paw_preds.append((torch.sigmoid(paw_logit) * 100.0).cpu().numpy())
                va_attr_preds.append(torch.sigmoid(attr_logits).cpu().numpy())
        va_paw_preds = np.concatenate(va_paw_preds)
        va_attr_preds = np.concatenate(va_attr_preds)
        rmse = root_mean_squared_error(va_df["Pawpularity"].values, va_paw_preds)
        aucs = [roc_auc_score(va_df[col].values, va_attr_preds[:, j]) for j, col in enumerate(meta_cols) if va_df[col].nunique() > 1]
        print(f"  [Fold {fold} | RESUMED] val_RMSE={rmse:.4f} | mean_12attr_AUC={float(np.mean(aucs)):.4f}", flush=True)
        return rmse, va_paw_preds, va_attr_preds, ckpt_path

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for imgs, y_paw, y_attr in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            y_paw = y_paw.to(device, non_blocking=True)
            y_attr = y_attr.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                paw_logit, attr_logits, _ = model(imgs)
                loss_paw = bce(paw_logit, y_paw)
                loss_attr = bce(attr_logits, y_attr)
                loss = loss_paw + attr_loss_weight * loss_attr
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * len(imgs)
        scheduler.step()
        tr_loss /= len(tr_df)

        # Validation
        model.eval()
        va_paw_preds, va_attr_preds = [], []
        with torch.no_grad():
            for imgs, _, _ in va_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    paw_logit, attr_logits, _ = model(imgs)
                va_paw_preds.append((torch.sigmoid(paw_logit) * 100.0).cpu().numpy())
                va_attr_preds.append(torch.sigmoid(attr_logits).cpu().numpy())
        va_paw_preds = np.concatenate(va_paw_preds)
        va_attr_preds = np.concatenate(va_attr_preds)
        rmse = root_mean_squared_error(va_df["Pawpularity"].values, va_paw_preds)
        aucs = []
        for j, col in enumerate(meta_cols):
            if va_df[col].nunique() > 1:
                aucs.append(roc_auc_score(va_df[col].values, va_attr_preds[:, j]))
        mean_auc = float(np.mean(aucs))
        print(f"  [Fold {fold} | Ep {epoch:02d}/{epochs}] tr_loss={tr_loss:.4f} | val_RMSE={rmse:.4f} | mean_12attr_AUC={mean_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if rmse < best_rmse:
            best_rmse = rmse
            best_preds = va_paw_preds
            best_attr_preds = va_attr_preds
            torch.save(model.state_dict(), ckpt_path)

    return best_rmse, best_preds, best_attr_preds, ckpt_path


def export_to_onnx(backbone: str, ckpt_path: Path, meta_cols: list[str], img_size: int = 224) -> Path:
    model = MultiTaskPawNet(backbone_name=backbone, pretrained=False, num_attrs=len(meta_cols))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    wrapper = ExportWrapper(model).eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    onnx_path = ARTIFACTS / f"{backbone}_multitask.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["pawpularity", "attributes", "cam"],
        dynamic_axes={"image": {0: "batch"}, "pawpularity": {0: "batch"}, "attributes": {0: "batch"}, "cam": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))

    # Parity check against PyTorch
    with torch.no_grad():
        pt_paw, pt_attr, pt_cam = wrapper(dummy)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_paw, ort_attr, ort_cam = sess.run(None, {"image": dummy.numpy()})
    max_diff = float(max(
        np.max(np.abs(pt_paw.numpy() - ort_paw)),
        np.max(np.abs(pt_attr.numpy() - ort_attr)),
        np.max(np.abs(pt_cam.numpy() - ort_cam)),
    ))
    size_mb = onnx_path.stat().st_size / 1e6
    print(f"[ONNX] Exported {onnx_path.name} ({size_mb:.2f} MB) | max parity diff vs PyTorch: {max_diff:.2e}")
    return onnx_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="mobilenetv3_large_100")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--attr_weight", type=float, default=0.35)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Multi-Task Pawpularity Vision Model ({args.backbone}) on {device}")

    df = pd.read_parquet(PROCESSED / "pawpularity_folds.parquet")
    meta_cols = [c for c in df.columns if c not in ("Id", "Pawpularity", "phash", "img_w", "img_h", "fold")]

    oof_paw = np.zeros(len(df), dtype=np.float32)
    oof_attr = np.zeros((len(df), len(meta_cols)), dtype=np.float32)
    fold_rmses = {}
    best_overall_fold = None
    best_overall_rmse = 999.0
    best_ckpt = None

    for fold in args.folds:
        print(f"\n--- Fold {fold} ---")
        rmse, preds, attr_preds, ckpt_path = train_fold(
            df, meta_cols, fold, args.backbone, args.img_size,
            args.epochs, args.batch_size, args.lr, args.attr_weight, device,
        )
        val_mask = (df["fold"] == fold).values
        oof_paw[val_mask] = preds
        oof_attr[val_mask] = attr_preds
        fold_rmses[str(fold)] = round(float(rmse), 4)
        if rmse < best_overall_rmse:
            best_overall_rmse = rmse
            best_overall_fold = fold
            best_ckpt = ckpt_path

    eval_mask = df["fold"].isin(args.folds).values
    overall_rmse = float(root_mean_squared_error(df.loc[eval_mask, "Pawpularity"].values, oof_paw[eval_mask]))
    baseline_rmse = float(root_mean_squared_error(
        df.loc[eval_mask, "Pawpularity"].values,
        np.full(eval_mask.sum(), df.loc[eval_mask, "Pawpularity"].mean()),
    ))
    per_attr_auc = {}
    for j, col in enumerate(meta_cols):
        per_attr_auc[col] = round(float(roc_auc_score(df.loc[eval_mask, col].values, oof_attr[eval_mask, j])), 4)

    print(f"\n=== {args.backbone} OOF SUMMARY ===")
    print(f"Mean-Predictor Baseline RMSE : {baseline_rmse:.4f}")
    print(f"Multi-Task Vision OOF RMSE   : {overall_rmse:.4f} (improvement: {baseline_rmse - overall_rmse:+.4f})")
    print(f"Mean 12-Attribute ROC-AUC    : {np.mean(list(per_attr_auc.values())):.4f}")
    for k, v in per_attr_auc.items():
        print(f"  AUC {k:15s}: {v:.4f}")

    # Save OOF predictions & metrics
    oof_df = df[["Id", "Pawpularity", "fold"]].copy()
    oof_df["pred_pawpularity"] = oof_paw
    for j, col in enumerate(meta_cols):
        oof_df[f"pred_{col}"] = oof_attr[:, j]
    oof_df.to_parquet(ARTIFACTS / f"{args.backbone}_oof.parquet", index=False)

    # Export best checkpoint to ONNX
    onnx_path = export_to_onnx(args.backbone, best_ckpt, meta_cols, args.img_size)

    metrics = {
        "backbone": args.backbone,
        "img_size": args.img_size,
        "folds_trained": args.folds,
        "baseline_mean_rmse": round(baseline_rmse, 4),
        "oof_rmse": round(overall_rmse, 4),
        "fold_rmses": fold_rmses,
        "mean_attr_auc": round(float(np.mean(list(per_attr_auc.values()))), 4),
        "per_attr_auc": per_attr_auc,
        "best_fold_exported": best_overall_fold,
        "onnx_file": onnx_path.name,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
    }
    with open(ARTIFACTS / f"{args.backbone}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVED] Metrics -> {ARTIFACTS / f'{args.backbone}_metrics.json'}")


if __name__ == "__main__":
    main()
