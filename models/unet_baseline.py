"""Segmentation models: Standard U-Net, Improved CBAM-UNet, MedSAM Adapter, and Traditional Baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy import ndimage

from config import MODEL_REGISTRY

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    F = None


if TORCH_AVAILABLE:

    class DoubleConv(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class CBAMBlock(nn.Module):
        """Convolutional Block Attention Module (Channel + Spatial Attention) for lesion boundary refinement."""

        def __init__(self, channels: int, reduction: int = 8):
            super().__init__()
            hidden = max(channels // reduction, 4)
            self.mlp = nn.Sequential(
                nn.Conv2d(channels, hidden, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, channels, 1, bias=False),
            )
            self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
            max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
            ch_att = torch.sigmoid(avg_out + max_out)
            x = x * ch_att

            avg_sp = torch.mean(x, dim=1, keepdim=True)
            max_sp, _ = torch.max(x, dim=1, keepdim=True)
            sp_att = torch.sigmoid(self.spatial(torch.cat([avg_sp, max_sp], dim=1)))
            return x * sp_att

    class UNet(nn.Module):
        """Standard U-Net and CBAM-UNet (when use_cbam=True)."""

        def __init__(self, in_channels: int = 3, out_channels: int = 1, base_ch: int = 32, use_cbam: bool = False):
            super().__init__()
            self.use_cbam = use_cbam
            self.enc1 = DoubleConv(in_channels, base_ch)
            self.enc2 = DoubleConv(base_ch, base_ch * 2)
            self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
            self.enc4 = DoubleConv(base_ch * 4, base_ch * 8)

            self.pool = nn.MaxPool2d(2)
            self.bottleneck = DoubleConv(base_ch * 8, base_ch * 16)

            if use_cbam:
                self.att1 = CBAMBlock(base_ch)
                self.att2 = CBAMBlock(base_ch * 2)
                self.att3 = CBAMBlock(base_ch * 4)
                self.att4 = CBAMBlock(base_ch * 8)

            self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, kernel_size=2, stride=2)
            self.dec4 = DoubleConv(base_ch * 16, base_ch * 8)
            self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
            self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
            self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
            self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
            self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
            self.dec1 = DoubleConv(base_ch * 2, base_ch)

            self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            b = self.bottleneck(self.pool(e4))

            if self.use_cbam:
                e4 = self.att4(e4)
                e3 = self.att3(e3)
                e2 = self.att2(e2)
                e1 = self.att1(e1)

            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    class DiceFocalLoss(nn.Module):
        """Combined Dice + Focal Loss to handle class imbalance and fuzzy lesion boundaries."""

        def __init__(self, alpha: float = 0.25, gamma: float = 2.0, smooth: float = 1.0):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.smooth = smooth

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            probs = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            pt = torch.exp(-bce)
            focal = (self.alpha * (1 - pt) ** self.gamma * bce).mean()

            inter = (probs * targets).sum(dim=(2, 3))
            union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
            dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()
            return 0.5 * focal + 0.5 * dice_loss


def _otsu_threshold(values: np.ndarray) -> float:
    """Pure NumPy Otsu threshold calculation on [0, 1] float array."""
    hist, bin_edges = np.histogram(values.ravel(), bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    sum1 = np.cumsum(hist * bin_centers)
    sum_total = sum1[-1]
    mean1 = sum1 / np.maximum(weight1, 1e-8)
    mean2 = (sum_total - sum1) / np.maximum(weight2, 1e-8)
    between_var = weight1[:-1] * weight2[:-1] * (mean1[:-1] - mean2[:-1]) ** 2
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def predict_traditional_baseline(image_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """基于有效视野(FOV)掩膜与光照无关色度显著性的传统分割基线。"""
    img = image_rgb.astype(np.float32) / 255.0
    h, w, _ = img.shape

    # 过滤内窥镜四周纯黑边框和过曝高光点，仅在有效视野内统计背景与前景
    intensity = img.mean(axis=2)
    fov = (intensity > 0.08) & (intensity < 0.95)
    if fov.sum() < 100:
        fov = np.ones((h, w), dtype=bool)

    # 归一化色度特征，降低内窥镜照明不均的影响
    rgb_sum = np.maximum(img.sum(axis=2, keepdims=True), 1e-4)
    chroma = img / rgb_sum

    bg_chroma = np.median(chroma[fov], axis=0)
    bg_rgb = np.median(img[fov], axis=0)

    chroma_dist = np.linalg.norm(chroma - bg_chroma[None, None, :], axis=2)
    rgb_dist = np.linalg.norm(img - bg_rgb[None, None, :], axis=2)
    color_dist = 0.7 * (chroma_dist / (chroma_dist[fov].max() + 1e-6)) + 0.3 * (rgb_dist / (rgb_dist[fov].max() + 1e-6))
    color_dist[~fov] = 0.0

    saliency = ndimage.gaussian_filter(color_dist, sigma=max(1.5, min(h, w) / 96.0))
    saliency[~fov] = 0.0
    s_min, s_max = float(saliency[fov].min()), float(saliency[fov].max())
    if s_max - s_min < 1e-6:
        prob_map = np.zeros((h, w), dtype=np.float32)
        otsu_t = 0.5
    else:
        prob_map = np.clip((saliency - s_min) / (s_max - s_min), 0.0, 1.0)
        otsu_t = _otsu_threshold(prob_map[fov])
        prob_map = 1.0 / (1.0 + np.exp(-10.0 * (prob_map - otsu_t)))
        prob_map[~fov] = 0.0

    return prob_map.astype(np.float32), {"otsu_threshold": round(otsu_t, 4), "fallback_used": False}


def run_model_inference(
    image_rgb: np.ndarray,
    model_id: str = "cbam_unet_v2",
    bbox_prompt: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Unified inference entry point for all registered models."""
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_id '{model_id}'. Available: {list(MODEL_REGISTRY.keys())}")

    meta = dict(MODEL_REGISTRY[model_id])
    weight_path = meta.get("weight_path")

    if meta["backend"] == "traditional":
        prob_map, extra = predict_traditional_baseline(image_rgb)
        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": "cpu",
            "weight_loaded": False,
            **extra,
        }

    if not TORCH_AVAILABLE:
        prob_map, extra = predict_traditional_baseline(image_rgb)
        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": "cpu",
            "weight_loaded": False,
            "fallback_used": True,
            "fallback_reason": "PyTorch is not installed; fell back to traditional baseline for pipeline execution.",
        }

    if not weight_path or not Path(weight_path).exists():
        prob_map, extra = predict_traditional_baseline(image_rgb)
        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": "cpu",
            "weight_loaded": False,
            "fallback_used": True,
            "fallback_reason": f"Weight file not found at '{weight_path}'. Run models/train_eval.py to train, or place weights there. Fell back to traditional baseline.",
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if meta["backend"] == "pytorch":
        use_cbam = model_id == "cbam_unet_v2"
        ckpt = torch.load(weight_path, map_location=device, weights_only=False)
        base_ch = 32
        train_size = None
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            base_ch = int(ckpt.get("base_ch", 32))
            train_size = ckpt.get("img_size")
            state = ckpt["model_state_dict"]
        else:
            state = ckpt
        model = UNet(in_channels=3, out_channels=1, base_ch=base_ch, use_cbam=use_cbam).to(device)
        model.load_state_dict(state)
        model.eval()

        orig_h, orig_w = image_rgb.shape[:2]
        tensor = torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        if train_size and (orig_h != train_size or orig_w != train_size):
            tensor = F.interpolate(tensor, size=(train_size, train_size), mode="bilinear", align_corners=False)
        with torch.no_grad():
            logits = model(tensor)
            if logits.shape[-2:] != (orig_h, orig_w):
                logits = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            prob_map = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)

        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": str(device),
            "base_ch": base_ch,
            "train_img_size": train_size or orig_h,
            "weight_loaded": True,
            "weight_path": weight_path,
            "fallback_used": False,
        }

    # MedSAM adapter hook (requires segment-anything installed + medsam_vit_b.pth)
    try:
        from segment_anything import sam_model_registry, SamPredictor

        sam = sam_model_registry["vit_b"](checkpoint=weight_path).to(device)
        predictor = SamPredictor(sam)
        predictor.set_image(image_rgb)
        h, w, _ = image_rgb.shape
        box = np.array(bbox_prompt if bbox_prompt else [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)])
        masks, scores, _ = predictor.predict(box=box[None, :], multimask_output=False)
        prob_map = masks[0].astype(np.float32) * float(scores[0])
        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": str(device),
            "weight_loaded": True,
            "bbox_prompt": box.tolist(),
            "fallback_used": False,
        }
    except Exception as exc:
        prob_map, _ = predict_traditional_baseline(image_rgb)
        return prob_map, {
            "model_id": model_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "device": str(device),
            "weight_loaded": False,
            "fallback_used": True,
            "fallback_reason": f"MedSAM inference unavailable ({exc}); fell back to traditional baseline.",
        }
