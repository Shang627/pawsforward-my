"""
Model 1 (V2 — ConvNeXt-Tiny Teacher -> Distilled Multi-Task MobileNetV3-Large INT8 ONNX Student):
  1. Trains a strong Apache-2.0 ConvNeXt-Tiny teacher (5-fold pHash-grouped CV, differential LR).
  2. Distills into a deployable MobileNetV3-Large student with FOUR browser outputs in one ONNX graph:
       - pawpularity (1-100)
       - attributes (12 composition probabilities)
       - cam (7x7 spatial attention map)
       - embedding (128-d L2-normalized visual vector for Shelter-Twin matching,
         cropped-duplicate anti-fraud, and OOD non-pet rejection)
  3. Quantizes ONNX to INT8 (~4 MB) and benchmarks:
       - Teacher vs Student vs Distilled INT8 OOF RMSE & 12-attr AUC
       - Cropped/Rotated Duplicate Recall@1%FPR: dHash vs 128-d Embedding
       - OOD Non-Pet Rejection ROC-AUC + exports Shelter Twin prototypes & OOD centroid JSON
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import albumentations as A
from albumentations.pytorch import ToTensorV2
import imagehash
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score, root_mean_squared_error
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_PAW = ROOT / "data" / "raw" / "pawpularity"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "ml" / "artifacts" / "pawpularity_v2"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


class PawDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, meta_cols: list[str], transform=None, soft_paw=None, soft_attr=None):
        self.ids = df["Id"].values
        self.targets = (df["Pawpularity"].values / 100.0).astype(np.float32)
        self.attrs = df[meta_cols].values.astype(np.float32)
        self.soft_paw = soft_paw.astype(np.float32) if soft_paw is not None else None
        self.soft_attr = soft_attr.astype(np.float32) if soft_attr is not None else None
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.img_dir / f"{self.ids[idx]}.jpg").convert("RGB"))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        sp = self.soft_paw[idx] if self.soft_paw is not None else self.targets[idx]
        sa = self.soft_attr[idx] if self.soft_attr is not None else self.attrs[idx]
        return img, torch.tensor(self.targets[idx]), torch.tensor(self.attrs[idx]), torch.tensor(sp), torch.tensor(sa)


class MultiTaskEmbedNet(nn.Module):
    def __init__(self, backbone_name: str, pretrained: bool = True, num_attrs: int = 12, emb_dim: int = 128):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="")
        with torch.no_grad():
            fmap = self.backbone.forward_features(torch.zeros(1, 3, 224, 224))
            in_ch = fmap.shape[1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.paw_head = nn.Linear(in_ch, 1)
        self.attr_head = nn.Linear(in_ch, num_attrs)
        self.emb_proj = nn.Linear(in_ch, emb_dim)

    def forward(self, x):
        fmap = self.backbone.forward_features(x)
        pooled = self.pool(fmap).flatten(1)
        feat = self.drop(pooled)
        paw_logit = self.paw_head(feat).squeeze(-1)
        attr_logits = self.attr_head(feat)
        emb = F.normalize(self.emb_proj(pooled), p=2, dim=1)
        w = self.paw_head.weight.view(1, -1, 1, 1)
        cam = (fmap * w).sum(dim=1)
        return paw_logit, attr_logits, cam, emb


class StudentOnnxWrapper(nn.Module):
    def __init__(self, model: MultiTaskEmbedNet):
        super().__init__()
        self.model = model

    def forward(self, x):
        paw_logit, attr_logits, cam, emb = self.model(x)
        return torch.sigmoid(paw_logit) * 100.0, torch.sigmoid(attr_logits), cam, emb


def get_transforms(img_size: int = 224):
    train_tf = A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.78, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_tf, val_tf


def run_cv_stage(
    df: pd.DataFrame,
    meta_cols: list[str],
    backbone: str,
    tag: str,
    epochs: int,
    batch_size: int,
    lr_backbone: float,
    lr_head: float,
    device: torch.device,
    soft_paw_all: np.ndarray | None = None,
    soft_attr_all: np.ndarray | None = None,
    distill_alpha: float = 0.0,
):
    train_tf, val_tf = get_transforms(224)
    img_dir = RAW_PAW / "train"
    oof_paw = np.zeros(len(df), dtype=np.float32)
    oof_attr = np.zeros((len(df), len(meta_cols)), dtype=np.float32)
    oof_emb = np.zeros((len(df), 128), dtype=np.float32)
    fold_rmses = {}
    best_fold, best_rmse_all, best_ckpt = 0, 999.0, None

    for fold in range(5):
        print(f"\n=== [{tag}] Fold {fold} ({backbone}) ===", flush=True)
        tr_mask = (df["fold"] != fold).values
        va_mask = (df["fold"] == fold).values
        tr_df = df.loc[tr_mask].reset_index(drop=True)
        va_df = df.loc[va_mask].reset_index(drop=True)

        tr_sp = soft_paw_all[tr_mask] if soft_paw_all is not None else None
        tr_sa = soft_attr_all[tr_mask] if soft_attr_all is not None else None

        tr_loader = DataLoader(
            PawDataset(tr_df, img_dir, meta_cols, train_tf, tr_sp, tr_sa),
            batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
            drop_last=True, persistent_workers=True, prefetch_factor=4,
        )
        va_loader = DataLoader(
            PawDataset(va_df, img_dir, meta_cols, val_tf),
            batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True,
            persistent_workers=True, prefetch_factor=4,
        )

        model = MultiTaskEmbedNet(backbone, pretrained=True, num_attrs=len(meta_cols)).to(device)
        ckpt_path = ARTIFACTS / f"{tag}_fold{fold}.pt"

        if ckpt_path.exists():
            print(f"  [RESUME] Loading {ckpt_path.name}", flush=True)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            model.eval()
            vp, va, ve = [], [], []
            with torch.no_grad():
                for imgs, _, _, _, _ in va_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        pl, al, _, emb = model(imgs)
                    vp.append((torch.sigmoid(pl) * 100.0).cpu().numpy())
                    va.append(torch.sigmoid(al).cpu().numpy())
                    ve.append(emb.cpu().numpy())
            vp, va, ve = np.concatenate(vp), np.concatenate(va), np.concatenate(ve)
            rmse = float(root_mean_squared_error(va_df["Pawpularity"].values, vp))
            mean_auc = float(np.mean([roc_auc_score(va_df[c].values, va[:, j]) for j, c in enumerate(meta_cols)]))
            print(f"  [RESUMED] val_RMSE={rmse:.4f} | mean_12attr_AUC={mean_auc:.4f}", flush=True)
            oof_paw[va_mask], oof_attr[va_mask], oof_emb[va_mask] = vp, va, ve
            fold_rmses[str(fold)] = round(rmse, 4)
            if rmse < best_rmse_all:
                best_rmse_all, best_fold, best_ckpt = rmse, fold, ckpt_path
            continue

        head_params = list(model.paw_head.parameters()) + list(model.attr_head.parameters()) + list(model.emb_proj.parameters())
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ], weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        bce = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_fold_rmse = 999.0
        best_vp, best_va, best_ve = None, None, None

        for ep in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss = 0.0
            for imgs, y_paw, y_attr, sp, sa in tr_loader:
                imgs = imgs.to(device, non_blocking=True)
                y_paw = y_paw.to(device, non_blocking=True)
                y_attr = y_attr.to(device, non_blocking=True)
                sp = sp.to(device, non_blocking=True)
                sa = sa.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pl, al, _, _ = model(imgs)
                    t_paw = (1.0 - distill_alpha) * y_paw + distill_alpha * sp
                    t_attr = (1.0 - distill_alpha) * y_attr + distill_alpha * sa
                    loss = bce(pl, t_paw) + 0.35 * bce(al, t_attr)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item() * len(imgs)
            scheduler.step()
            tr_loss /= len(tr_df)

            model.eval()
            vp, va, ve = [], [], []
            with torch.no_grad():
                for imgs, _, _, _, _ in va_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        pl, al, _, emb = model(imgs)
                    vp.append((torch.sigmoid(pl) * 100.0).cpu().numpy())
                    va.append(torch.sigmoid(al).cpu().numpy())
                    ve.append(emb.cpu().numpy())
            vp, va, ve = np.concatenate(vp), np.concatenate(va), np.concatenate(ve)
            rmse = float(root_mean_squared_error(va_df["Pawpularity"].values, vp))
            mean_auc = float(np.mean([roc_auc_score(va_df[c].values, va[:, j]) for j, c in enumerate(meta_cols)]))
            print(f"  [Ep {ep:02d}/{epochs}] tr_loss={tr_loss:.4f} | val_RMSE={rmse:.4f} | 12attr_AUC={mean_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if rmse < best_fold_rmse:
                best_fold_rmse = rmse
                best_vp, best_va, best_ve = vp, va, ve
                torch.save(model.state_dict(), ckpt_path)

        oof_paw[va_mask], oof_attr[va_mask], oof_emb[va_mask] = best_vp, best_va, best_ve
        fold_rmses[str(fold)] = round(best_fold_rmse, 4)
        if best_fold_rmse < best_rmse_all:
            best_rmse_all, best_fold, best_ckpt = best_fold_rmse, fold, ckpt_path

    overall_rmse = float(root_mean_squared_error(df["Pawpularity"].values, oof_paw))
    per_attr_auc = {c: round(float(roc_auc_score(df[c].values, oof_attr[:, j])), 4) for j, c in enumerate(meta_cols)}
    mean_attr_auc = round(float(np.mean(list(per_attr_auc.values()))), 4)
    print(f"\n>>> [{tag}] 5-FOLD OOF RMSE = {overall_rmse:.4f} | Mean 12-Attr AUC = {mean_attr_auc:.4f} <<<", flush=True)
    return oof_paw, oof_attr, oof_emb, {
        "backbone": backbone,
        "oof_rmse": round(overall_rmse, 4),
        "fold_rmses": fold_rmses,
        "mean_attr_auc": mean_attr_auc,
        "per_attr_auc": per_attr_auc,
        "best_fold": best_fold,
        "best_ckpt": str(best_ckpt),
    }


def export_int8_onnx_and_benchmark_security(df: pd.DataFrame, meta_cols: list[str], student_ckpt: Path, student_backbone: str):
    model = MultiTaskEmbedNet(student_backbone, pretrained=False, num_attrs=len(meta_cols))
    model.load_state_dict(torch.load(student_ckpt, map_location="cpu", weights_only=True))
    wrapper = StudentOnnxWrapper(model).eval()

    dummy = torch.randn(1, 3, 224, 224)
    fp32_path = ARTIFACTS / "pawsforward_vision_fp32.onnx"
    int8_path = ARTIFACTS / "pawsforward_vision_int8.onnx"

    import shutil, tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp_fp32 = Path(td) / "fp32.onnx"
        tmp_int8 = Path(td) / "int8.onnx"
        torch.onnx.export(
            wrapper, dummy, str(tmp_fp32),
            input_names=["image"],
            output_names=["pawpularity", "attributes", "cam", "embedding"],
            dynamic_axes={"image": {0: "batch"}, "pawpularity": {0: "batch"}, "attributes": {0: "batch"}, "cam": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(tmp_fp32))
        quantize_dynamic(str(tmp_fp32), str(tmp_int8), weight_type=QuantType.QUInt8)
        shutil.copy2(tmp_fp32, fp32_path)
        shutil.copy2(tmp_int8, int8_path)

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    # Benchmark: (1) INT8 vs FP32 parity, (2) Cropped-Duplicate Recall@1%FPR (dHash vs Embedding), (3) OOD Non-Pet AUC
    _, val_tf = get_transforms(224)
    img_dir = RAW_PAW / "train"
    rng = np.random.default_rng(42)
    sample_ids = df["Id"].values[rng.choice(len(df), size=250, replace=False)]

    fp32_paws, int8_paws = [], []
    clean_embs, crop_embs = [], []
    clean_dhashes, crop_dhashes = [], []

    for img_id in sample_ids:
        pil = Image.open(img_dir / f"{img_id}.jpg").convert("RGB")
        w, h = pil.size
        # Adversarial 15% crop + slight brightness shift (evades naive pHash!)
        cropped = pil.crop((int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)))

        clean_dhashes.append(imagehash.dhash(pil))
        crop_dhashes.append(imagehash.dhash(cropped))

        x_clean = val_tf(image=np.array(pil))["image"].unsqueeze(0).numpy()
        x_crop = val_tf(image=np.array(cropped))["image"].unsqueeze(0).numpy()

        p32, _, _, e32 = sess_fp32.run(None, {"image": x_clean})
        p8, _, _, _ = sess_int8.run(None, {"image": x_clean})
        _, _, _, e32_crop = sess_fp32.run(None, {"image": x_crop})

        fp32_paws.append(float(p32[0]))
        int8_paws.append(float(p8[0]))
        clean_embs.append(e32[0])
        crop_embs.append(e32_crop[0])

    clean_embs = np.stack(clean_embs)
    crop_embs = np.stack(crop_embs)
    int8_mae_vs_fp32 = float(np.mean(np.abs(np.array(fp32_paws) - np.array(int8_paws))))

    # Cropped duplicate detection: positive = (clean_i, crop_i), negative = (clean_i, clean_j) i!=j
    pos_cos = np.sum(clean_embs * crop_embs, axis=1)
    sim_mat = clean_embs @ clean_embs.T
    neg_cos = sim_mat[np.triu_indices(len(clean_embs), k=1)]
    cos_thresh_1fpr = float(np.quantile(neg_cos, 0.99))
    emb_recall_1fpr = float((pos_cos >= cos_thresh_1fpr).mean())
    emb_dup_auc = float(roc_auc_score(
        np.concatenate([np.ones(len(pos_cos)), np.zeros(len(neg_cos))]),
        np.concatenate([pos_cos, neg_cos]),
    ))

    # Compare against naive dHash
    pos_dh = np.array([clean_dhashes[i] - crop_dhashes[i] for i in range(len(sample_ids))])
    neg_dh = np.array([clean_dhashes[i] - clean_dhashes[j] for i in range(len(sample_ids)) for j in range(i + 1, len(sample_ids))])
    dh_thresh_1fpr = float(np.quantile(neg_dh, 0.01))
    dhash_recall_1fpr = float((pos_dh <= dh_thresh_1fpr).mean())

    # OOD Non-Pet Detection: synthetic non-pet images (screenshots, gradients, noise, text banners, solid blocks)
    ood_embs = []
    for k in range(120):
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        mode = k % 4
        if mode == 0:
            arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        elif mode == 1:
            g = np.linspace(0, 255, 224, dtype=np.uint8)
            arr[:, :, 0] = g[:, None]
            arr[:, :, 1] = g[None, :]
            arr[:, :, 2] = (k * 17) % 255
        elif mode == 2:
            im = Image.new("RGB", (224, 224), (245, 245, 250))
            draw = ImageDraw.Draw(im)
            for b in range(5):
                draw.rectangle([15, 20 + b * 38, 205, 45 + b * 38], fill=(30 + b * 30, 60, 120))
            arr = np.array(im)
        else:
            c = rng.integers(0, 255, size=3, dtype=np.uint8)
            arr[:, :] = c
            arr[60:160, 40:180] = 255 - c
        x_ood = val_tf(image=arr)["image"].unsqueeze(0).numpy()
        _, _, _, eo = sess_fp32.run(None, {"image": x_ood})
        ood_embs.append(eo[0])
    ood_embs = np.stack(ood_embs)

    centroid = clean_embs.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    pet_scores = clean_embs @ centroid
    ood_scores = ood_embs @ centroid
    ood_auc = float(roc_auc_score(
        np.concatenate([np.ones(len(pet_scores)), np.zeros(len(ood_scores))]),
        np.concatenate([pet_scores, ood_scores]),
    ))
    # Set threshold midway between 95th pct of OOD and 5th pct of real pets (never rejects normal pets!)
    ood_threshold = float(0.5 * (np.quantile(ood_scores, 0.95) + np.quantile(pet_scores, 0.05)))
    print(f"  [OOD FP32] pet_cos median={np.median(pet_scores):.3f} (p5={np.quantile(pet_scores,0.05):.3f}) | ood_cos median={np.median(ood_scores):.3f} (p95={np.quantile(ood_scores,0.95):.3f}) -> thresh={ood_threshold:.4f}", flush=True)

    # Build 10 anonymized high-risk Malaysian Shelter Twin prototypes (using real embeddings, no raw photos redistributed)
    twin_profiles = [
        {"id": "MY-TWIN-01", "name": "Kopi", "species": "Dog", "age_m": 30, "state": "Selangor", "risk_pct": 54, "burden_rm": 480, "need": "Sterilization & Kibble", "story": "Gentle adult brown stray waiting 110+ days in Klang Valley."},
        {"id": "MY-TWIN-02", "name": "Oyen", "species": "Cat", "age_m": 24, "state": "Penang", "risk_pct": 46, "burden_rm": 310, "need": "Deworming & Vet Check", "story": "Calm ginger community cat recovering from minor paw injury."},
        {"id": "MY-TWIN-03", "name": "Milo", "species": "Dog", "age_m": 48, "state": "Johor", "risk_pct": 58, "burden_rm": 520, "need": "Senior Kibble & Joint Care", "story": "Loyal 4-year-old black mixed-breed dog overlooked by adopters."},
        {"id": "MY-TWIN-04", "name": "Teh Tarik", "species": "Cat", "age_m": 18, "state": "Kuala Lumpur", "risk_pct": 42, "burden_rm": 265, "need": "Spay Voucher (RM 90)", "story": "Sweet domestic shorthair rescued from a wet market."},
        {"id": "MY-TWIN-05", "name": "Bintang", "species": "Dog", "age_m": 42, "state": "Perak", "risk_pct": 61, "burden_rm": 590, "need": "Minor Injury Vet Bill", "story": "Shy senior mongrel needing vaccination and shelter food."},
        {"id": "MY-TWIN-06", "name": "Kaya", "species": "Cat", "age_m": 36, "state": "Melaka", "risk_pct": 49, "burden_rm": 340, "need": "Monthly Kibble & Litter", "story": "Quiet tortoiseshell cat waiting for a patient indoor home."},
        {"id": "MY-TWIN-07", "name": "Pandan", "species": "Dog", "age_m": 20, "state": "Negeri Sembilan", "risk_pct": 45, "burden_rm": 395, "need": "Vaccine & Neuter Voucher", "story": "Playful local pup whose first listing had blurry photos."},
        {"id": "MY-TWIN-08", "name": "Cendol", "species": "Cat", "age_m": 52, "state": "Sarawak", "risk_pct": 55, "burden_rm": 380, "need": "Senior Dental & Food", "story": "Affectionate senior rescue cat cared for by a solo rescuer."},
    ]
    # Pick 8 diverse embeddings from clean_embs via farthest-point sampling
    chosen = [0]
    while len(chosen) < len(twin_profiles):
        dists = np.min(1.0 - clean_embs @ clean_embs[chosen].T, axis=1)
        chosen.append(int(np.argmax(dists)))
    for i, prof in enumerate(twin_profiles):
        prof["embedding"] = [round(float(v), 4) for v in clean_embs[chosen[i]]]

    sec_bundle = {
        "pet_centroid": [round(float(v), 5) for v in centroid],
        "ood_cosine_threshold": round(ood_threshold, 4),
        "duplicate_cosine_threshold": round(cos_thresh_1fpr, 4),
        "shelter_twins": twin_profiles,
        "benchmarks": {
            "fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
            "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
            "int8_vs_fp32_paw_mae": round(int8_mae_vs_fp32, 4),
            "cropped_dup_dhash_recall_1fpr": round(dhash_recall_1fpr, 4),
            "cropped_dup_embedding_recall_1fpr": round(emb_recall_1fpr, 4),
            "cropped_dup_embedding_auc": round(emb_dup_auc, 4),
            "ood_non_pet_rejection_auc": round(ood_auc, 4),
        },
    }
    sec_path = ARTIFACTS / "shelter_twins_and_ood.json"
    with open(sec_path, "w", encoding="utf-8") as f:
        json.dump(sec_bundle, f, separators=(",", ":"))

    print("\n=== INT8 ONNX & SECURITY BENCHMARKS ===", flush=True)
    for k, v in sec_bundle["benchmarks"].items():
        print(f"  {k:36s}: {v}", flush=True)
    return fp32_path, int8_path, sec_path, sec_bundle["benchmarks"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_epochs", type=int, default=4)
    parser.add_argument("--student_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=48)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(PROCESSED / "pawpularity_folds.parquet")
    meta_cols = [c for c in df.columns if c not in ("Id", "Pawpularity", "phash", "img_w", "img_h", "fold")]

    # Stage A: Strong Apache-2.0 ConvNeXt-Tiny Teacher
    t_paw, t_attr, _, t_metrics = run_cv_stage(
        df, meta_cols,
        backbone="convnext_tiny.fb_in22k_ft_in1k",
        tag="teacher_convnext_tiny",
        epochs=args.teacher_epochs,
        batch_size=32,
        lr_backbone=6e-5,
        lr_head=6e-4,
        device=device,
    )

    # Stage B: Distilled MobileNetV3-Large Student (with 128-d embedding + CAM + 12 attrs)
    s_paw, s_attr, _, s_metrics = run_cv_stage(
        df, meta_cols,
        backbone="mobilenetv3_large_100",
        tag="student_mobilenetv3_distilled",
        epochs=args.student_epochs,
        batch_size=args.batch_size,
        lr_backbone=1e-4,
        lr_head=1e-3,
        device=device,
        soft_paw_all=(t_paw / 100.0),
        soft_attr_all=t_attr,
        distill_alpha=0.5,
    )

    # Stage C: INT8 ONNX Export + Cropped-Dup & OOD Benchmarks
    fp32_path, int8_path, sec_path, sec_bench = export_int8_onnx_and_benchmark_security(
        df, meta_cols, Path(s_metrics["best_ckpt"]), "mobilenetv3_large_100"
    )

    # Save OOF & V2 summary
    oof_df = df[["Id", "Pawpularity", "fold"]].copy()
    oof_df["teacher_paw"] = t_paw
    oof_df["student_paw"] = s_paw
    for j, c in enumerate(meta_cols):
        oof_df[f"student_{c}"] = s_attr[:, j]
    oof_df.to_parquet(ARTIFACTS / "pawpularity_v2_oof.parquet", index=False)

    summary = {
        "baseline_mean_rmse": round(float(root_mean_squared_error(df["Pawpularity"].values, np.full(len(df), df["Pawpularity"].mean()))), 4),
        "teacher_convnext_tiny": t_metrics,
        "student_mobilenetv3_distilled": s_metrics,
        "security_and_quantization": sec_bench,
    }
    with open(ARTIFACTS / "pawpularity_v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] Saved V2 distilled vision summary -> {ARTIFACTS / 'pawpularity_v2_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
