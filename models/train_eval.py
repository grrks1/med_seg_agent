"""Kvasir-SEG / ISIC 数据集固定划分、模型训练（U-Net 与 CBAM-UNet）及测试集评测脚本。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import build_overlay_image, evaluate_metrics_tool, postprocess_tool, preprocess_tool, segment_inference_tool
from config import DATA_DIR, OUTPUTS_DIR, WEIGHTS_DIR


def _to_portable_path(p: Path) -> str:
    """尽量转为相对于项目根目录的 POSIX 相对路径，确保跨电脑移动后可用。"""
    resolved = p.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_portable_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def create_fixed_split(
    images_dir: Path,
    masks_dir: Path,
    output_json: Path = DATA_DIR / "splits.json",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, List[Dict[str, str]]]:
    """按固定随机种子生成 70/15/15 的训练/验证/测试划分。"""
    image_files = sorted([p for p in images_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    pairs: List[Dict[str, str]] = []
    for img_p in image_files:
        candidates = [
            masks_dir / img_p.name,
            masks_dir / f"{img_p.stem}.png",
            masks_dir / f"{img_p.stem}.jpg",
            masks_dir / f"{img_p.stem}_mask.png",
            masks_dir / f"{img_p.stem}_segmentation.png",
        ]
        mask_p = next((c for c in candidates if c.exists()), None)
        if mask_p is not None:
            pairs.append({"image": _to_portable_path(img_p), "mask": _to_portable_path(mask_p), "id": img_p.stem})

    if not pairs:
        raise RuntimeError(f"在 {images_dir} 和 {masks_dir} 中未找到成对的图像与掩膜。")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "seed": seed,
        "total": n,
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Split] 划分完成 -> {output_json} (train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})")
    return splits


def train_pytorch_model(
    splits_json: Path,
    model_id: str = "cbam_unet_v2",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 128,
    base_ch: int = 16,
    seed: int = 42,
) -> Path:
    """在固定划分上训练 U-Net 或改进版 CBAM-UNet，并保存最佳权重与训练日志。"""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from models.unet_baseline import DiceFocalLoss, UNet

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    splits = json.loads(splits_json.read_text(encoding="utf-8"))

    class LesionDataset(Dataset):
        def __init__(self, items: List[Dict[str, str]], augment: bool = False):
            self.augment = augment
            # 预先缓存在内存，加速多 epoch 训练
            self.cache: List[Tuple[np.ndarray, np.ndarray]] = []
            for rec in items:
                img = Image.open(_resolve_portable_path(rec["image"])).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
                msk = Image.open(_resolve_portable_path(rec["mask"])).convert("L").resize((img_size, img_size), Image.Resampling.NEAREST)
                img_arr = np.array(img, dtype=np.float32) / 255.0
                msk_arr = (np.array(msk, dtype=np.float32) > 127.0).astype(np.float32)
                self.cache.append((img_arr, msk_arr))

        def __len__(self) -> int:
            return len(self.cache)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            img_arr, msk_arr = self.cache[idx]
            if self.augment:
                if random.random() < 0.5:
                    img_arr = np.ascontiguousarray(img_arr[:, ::-1, :])
                    msk_arr = np.ascontiguousarray(msk_arr[:, ::-1])
                if random.random() < 0.5:
                    img_arr = np.ascontiguousarray(img_arr[::-1, :, :])
                    msk_arr = np.ascontiguousarray(msk_arr[::-1, :])
                if random.random() < 0.3:
                    k = random.choice([1, 2, 3])
                    img_arr = np.ascontiguousarray(np.rot90(img_arr, k))
                    msk_arr = np.ascontiguousarray(np.rot90(msk_arr, k))

            img_t = torch.from_numpy(img_arr.copy()).permute(2, 0, 1)
            msk_t = torch.from_numpy(msk_arr.copy()).unsqueeze(0)
            return img_t, msk_t

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(LesionDataset(splits["train"], augment=True), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(LesionDataset(splits["val"], augment=False), batch_size=batch_size, shuffle=False, num_workers=0)

    use_cbam = model_id == "cbam_unet_v2"
    model = UNet(in_channels=3, out_channels=1, base_ch=base_ch, use_cbam=use_cbam).to(device)
    # 对比实验：标准 U-Net 使用 BCEWithLogitsLoss，改进版 CBAM-UNet 使用 Dice+Focal Loss
    criterion = DiceFocalLoss() if use_cbam else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    save_name = "cbam_unet_kvasir.pth" if use_cbam else "unet_kvasir.pth"
    save_path = WEIGHTS_DIR / save_name
    best_val_dice = -1.0
    history = []

    t_start = time.perf_counter()
    print(f"[Train] model={model_id} | use_cbam={use_cbam} | base_ch={base_ch} | img_size={img_size} | device={device} | epochs={epochs}")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * imgs.size(0)
        train_loss /= max(len(splits["train"]), 1)
        scheduler.step()

        model.eval()
        dices = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = (torch.sigmoid(model(imgs)) >= 0.5).float()
                inter = (preds * masks).sum(dim=(1, 2, 3))
                union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
                dices.extend(((2.0 * inter + 1e-6) / (union + 1e-6)).cpu().tolist())
        val_dice = float(np.mean(dices)) if dices else 0.0
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_dice": round(val_dice, 4)})
        print(f"  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f}", flush=True)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_dice": best_val_dice,
                    "model_id": model_id,
                    "base_ch": base_ch,
                    "img_size": img_size,
                    "epoch": epoch,
                },
                save_path,
            )

    elapsed = round(time.perf_counter() - t_start, 1)
    hist_path = OUTPUTS_DIR / f"history_{model_id}.json"
    hist_path.write_text(
        json.dumps({"model_id": model_id, "best_val_dice": round(best_val_dice, 4), "elapsed_sec": elapsed, "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"[Train] 完成，耗时 {elapsed}s，最佳权重 -> {save_path} (best_val_dice={best_val_dice:.4f})")
    return save_path


def _save_case_comparison(
    out_path: Path,
    img_rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    overlay_rgb: np.ndarray,
) -> None:
    """将 原图 / GT真值 / 预测掩膜 / 叠加轮廓图 横向拼接保存，用于实验与失败案例展示。"""
    gt_rgb = np.stack([gt_mask * 255] * 3, axis=2).astype(np.uint8)
    pred_rgb = np.stack([pred_mask * 255] * 3, axis=2).astype(np.uint8)
    sep = np.full((img_rgb.shape[0], 4, 3), 255, dtype=np.uint8)
    panel = np.concatenate([img_rgb, sep, gt_rgb, sep, pred_rgb, sep, overlay_rgb], axis=1)
    Image.fromarray(panel).save(out_path)


def evaluate_fixed_testset(
    splits_json: Path,
    model_id: str = "cbam_unet_v2",
    threshold: float = 0.5,
    keep_largest: bool = True,
    enhance_contrast: bool = False,
    save_cases: bool = True,
) -> Dict[str, float]:
    """在固定测试集上评估模型指标，导出逐样本 CSV、汇总 JSON 以及典型成功/失败案例图。"""
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    test_items = splits["test"]
    rows = []
    cached_for_vis = []

    t0 = time.perf_counter()
    for item in test_items:
        img_path = _resolve_portable_path(item["image"])
        msk_path = _resolve_portable_path(item["mask"])
        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        prep = preprocess_tool(img_rgb, enhance_contrast=enhance_contrast)
        inf = segment_inference_tool(prep["preprocessed_rgb"], model_id=model_id)
        post = postprocess_tool(inf["prob_map"], threshold=threshold, keep_largest=keep_largest, fill_holes=True)
        ev = evaluate_metrics_tool(post["mask"], inf["prob_map"], gt_mask_path=str(msk_path))
        gm = ev["gt_metrics"] or {}
        row = {"id": item["id"], **gm}
        rows.append(row)

        if save_cases:
            gt_img = Image.open(msk_path).convert("L").resize((256, 256), Image.Resampling.NEAREST)
            gt_arr = (np.array(gt_img) > 127).astype(np.uint8)
            cached_for_vis.append((gm.get("dice", 0.0), item["id"], prep["preprocessed_rgb"], gt_arr, post["mask"]))

    avg_ms = round((time.perf_counter() - t0) / max(len(test_items), 1) * 1000.0, 2)

    csv_path = OUTPUTS_DIR / f"eval_{model_id}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "dice", "iou", "precision", "recall", "hd95"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for k in ("dice", "iou", "precision", "recall", "hd95"):
        vals = [r[k] for r in rows if r.get(k) is not None]
        summary[f"mean_{k}"] = round(float(np.mean(vals)), 4) if vals else None
    summary["num_test_samples"] = len(rows)
    summary["avg_time_ms"] = avg_ms
    summary["model_id"] = model_id
    summary["enhance_contrast"] = enhance_contrast
    summary["keep_largest"] = keep_largest

    summary_path = OUTPUTS_DIR / f"eval_{model_id}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if save_cases and cached_for_vis:
        case_dir = OUTPUTS_DIR / f"cases_{model_id}"
        case_dir.mkdir(parents=True, exist_ok=True)
        cached_for_vis.sort(key=lambda x: x[0])
        # 保存最差 3 例（失败案例）和最好 3 例（典型成功案例）
        for rank, (dice_val, cid, img_p, gt_p, pred_p) in enumerate(cached_for_vis[:3], start=1):
            ov = build_overlay_image(img_p, pred_p)
            _save_case_comparison(case_dir / f"fail_{rank}_{cid}_dice{dice_val:.3f}.png", img_p, gt_p, pred_p, ov)
        for rank, (dice_val, cid, img_p, gt_p, pred_p) in enumerate(reversed(cached_for_vis[-3:]), start=1):
            ov = build_overlay_image(img_p, pred_p)
            _save_case_comparison(case_dir / f"best_{rank}_{cid}_dice{dice_val:.3f}.png", img_p, gt_p, pred_p, ov)

    print(f"[Eval] {model_id} 评测完成 -> {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def plot_training_curves() -> None:
    """将已训练模型的 loss 和 val_dice 曲线绘成对比图。"""
    import matplotlib.pyplot as plt

    hist_files = sorted(OUTPUTS_DIR.glob("history_*.json"))
    if not hist_files:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for hf in hist_files:
        data = json.loads(hf.read_text(encoding="utf-8"))
        label = data["model_id"]
        epochs = [h["epoch"] for h in data["history"]]
        losses = [h["train_loss"] for h in data["history"]]
        dices = [h["val_dice"] for h in data["history"]]
        axes[0].plot(epochs, losses, marker="o", markersize=3, label=label)
        axes[1].plot(epochs, dices, marker="o", markersize=3, label=label)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_fig = OUTPUTS_DIR / "training_curves.png"
    plt.savefig(out_fig)
    plt.close(fig)
    print(f"[Plot] 训练曲线已保存 -> {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kvasir-SEG 数据划分、训练与测试集评测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split")
    p_split.add_argument("--images", type=Path, required=True)
    p_split.add_argument("--masks", type=Path, required=True)
    p_split.add_argument("--out", type=Path, default=DATA_DIR / "splits.json")

    p_train = sub.add_parser("train")
    p_train.add_argument("--splits", type=Path, default=DATA_DIR / "splits.json")
    p_train.add_argument("--model", choices=["unet_v1", "cbam_unet_v2"], default="cbam_unet_v2")
    p_train.add_argument("--epochs", type=int, default=25)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=1e-3)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--splits", type=Path, default=DATA_DIR / "splits.json")
    p_eval.add_argument("--model", choices=["unet_v1", "cbam_unet_v2", "medsam_adapter", "color_otsu_baseline"], default="cbam_unet_v2")
    p_eval.add_argument("--threshold", type=float, default=0.5)
    p_eval.add_argument("--enhance", action="store_true")

    sub.add_parser("plot")

    args = parser.parse_args()
    if args.cmd == "split":
        create_fixed_split(args.images, args.masks, args.out)
    elif args.cmd == "train":
        train_pytorch_model(args.splits, model_id=args.model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.cmd == "eval":
        evaluate_fixed_testset(args.splits, model_id=args.model, threshold=args.threshold, enhance_contrast=args.enhance)
    elif args.cmd == "plot":
        plot_training_curves()


if __name__ == "__main__":
    main()
