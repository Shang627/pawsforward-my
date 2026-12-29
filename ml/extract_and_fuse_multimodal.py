"""
V3 Cross-Dataset Multimodal Bridge:
Streams cover photos (`train_images/{PetID}-1.jpg`) directly from
`petfinder-adoption-prediction.zip` (zero disk clutter!) and scores all 14,993
listings on RTX 5060 using our exact distilled browser vision model
(`student_mobilenetv3_distilled_fold0.pt`, matching `pawsforward_vision_fp32.onnx`).

Saves `data/processed/adoption_vision_features.parquet` so `train_adoption_risk.py`
can run a rigorous Zero-API Multimodal Fusion ablation (Tabular+TFIDF vs +Browser Vision)
and connect Tab 1's live ONNX photo score directly into Tab 2's Stay-Risk estimator!
"""
import io
import os
import time
import zipfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import pandas as pd
from PIL import Image
import torch

from train_pawpularity_v2_distill import MultiTaskEmbedNet

ROOT = Path(__file__).resolve().parents[1]
RAW_ADOPT = ROOT / "data" / "raw" / "adoption"
PROCESSED = ROOT / "data" / "processed"
PAW_V2_ART = ROOT / "ml" / "artifacts" / "pawpularity_v2"

ATTR_NAMES = [
    "vis_focus", "vis_eyes", "vis_face", "vis_near", "vis_action", "vis_accessory",
    "vis_group", "vis_collage", "vis_human", "vis_occlusion", "vis_info", "vis_blur",
]


def main():
    t0 = time.time()
    out_path = PROCESSED / "adoption_vision_features.parquet"
    df = pd.read_parquet(PROCESSED / "adoption_folds.parquet")
    pet_ids = df["PetID"].tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = PAW_V2_ART / "student_mobilenetv3_distilled_fold0.pt"
    model = MultiTaskEmbedNet("mobilenetv3_large_100", pretrained=False, num_attrs=12).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    val_tf = A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    zpath = RAW_ADOPT / "petfinder-adoption-prediction.zip"
    zf = zipfile.ZipFile(zpath, "r")
    namelist = set(zf.namelist())

    # Locate prefix for train_images
    sample_match = next((n for n in namelist if n.endswith("-1.jpg") and "train_images" in n), None)
    prefix = sample_match.rsplit("/", 1)[0] + "/" if sample_match and "/" in sample_match else "train_images/"
    print(f"Streaming cover photos from {zpath.name} (prefix='{prefix}') on {device}...", flush=True)

    paw_scores = np.full(len(pet_ids), np.nan, dtype=np.float32)
    attr_mat = np.full((len(pet_ids), 12), np.nan, dtype=np.float32)
    has_cover = np.zeros(len(pet_ids), dtype=np.int32)

    batch_imgs = []
    batch_indices = []
    batch_size = 128

    def flush_batch():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pl, al, _, _ = model(x)
        p_np = (torch.sigmoid(pl) * 100.0).cpu().numpy()
        a_np = torch.sigmoid(al).cpu().numpy()
        for idx, pval, aval in zip(batch_indices, p_np, a_np):
            paw_scores[idx] = pval
            attr_mat[idx] = aval
        batch_imgs.clear()
        batch_indices.clear()

    found = 0
    for i, pid in enumerate(pet_ids):
        member = f"{prefix}{pid}-1.jpg"
        if member not in namelist:
            continue
        try:
            raw = zf.read(member)
            im = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
            tensor = val_tf(image=im)["image"]
            batch_imgs.append(tensor)
            batch_indices.append(i)
            has_cover[i] = 1
            found += 1
            if len(batch_imgs) >= batch_size:
                flush_batch()
                if found % 2560 == 0:
                    print(f"  Scored {found}/{len(pet_ids)} cover photos ({time.time()-t0:.1f}s)...", flush=True)
        except Exception:
            continue
    flush_batch()
    zf.close()

    res = pd.DataFrame({
        "PetID": pet_ids,
        "vis_has_cover": has_cover,
        "vis_pawpularity": paw_scores,
    })
    for j, col in enumerate(ATTR_NAMES):
        res[col] = attr_mat[:, j]

    # Empirical proof: correlation between browser vision Pawpularity & >100d unadopted rate
    valid = res["vis_has_cover"] == 1
    y_unadopted = df["unadopted_100d"].values
    q_low = res.loc[valid, "vis_pawpularity"].quantile(0.25)
    q_high = res.loc[valid, "vis_pawpularity"].quantile(0.75)
    rate_low = y_unadopted[valid & (res["vis_pawpularity"] <= q_low)].mean() * 100
    rate_high = y_unadopted[valid & (res["vis_pawpularity"] >= q_high)].mean() * 100
    print(f"\n=== CROSS-DATASET EMPIRICAL PROOF ({found:,} cover photos scored in {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Bottom-25% Vision Pawpularity (<= {q_low:.1f}): >100d Unadopted Rate = {rate_low:.2f}%", flush=True)
    print(f"  Top-25%    Vision Pawpularity (>= {q_high:.1f}): >100d Unadopted Rate = {rate_high:.2f}%", flush=True)
    print(f"  Empirical Risk Reduction from High-Pawpularity Cover Photo: {rate_low - rate_high:+.2f} percentage points!", flush=True)

    res.to_parquet(out_path, index=False)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
