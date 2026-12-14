"""Six standardized medical image segmentation tools with exception handling and traceability."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial.distance import cdist

from config import QUALITY_THRESHOLDS, REPORTS_DIR, TASK_METADATA, TRACES_DIR
from models.unet_baseline import run_model_inference

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def inspect_image_tool(image_path: str) -> Dict[str, Any]:
    """Tool 1: Validate image file format, integrity, resolution, and detect blank/corrupted inputs."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return {"ok": False, "error": f"File not found: {image_path}"}

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return {
            "ok": False,
            "error": f"Unsupported file extension '{path.suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        }

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            arr = np.array(rgb)
    except Exception as exc:
        return {"ok": False, "error": f"Corrupted or unreadable image file: {exc}"}

    h, w, c = arr.shape
    if h < 32 or w < 32:
        return {"ok": False, "error": f"Image resolution too small ({w}x{h}). Minimum required is 32x32."}

    std_val = float(arr.std())
    mean_val = float(arr.mean())
    if std_val < 2.0:
        return {
            "ok": False,
            "error": f"Abnormal uniform/blank image detected (mean={mean_val:.2f}, std={std_val:.2f}).",
        }

    return {
        "ok": True,
        "image_rgb": arr,
        "metadata": {
            "file_name": path.name,
            "file_path": str(path.resolve()),
            "sha256_prefix": _compute_file_sha256(path),
            "width": int(w),
            "height": int(h),
            "channels": int(c),
            "mean_intensity": round(mean_val, 2),
            "std_intensity": round(std_val, 2),
            "modality": TASK_METADATA["modality"],
        },
    }


def preprocess_tool(
    image_rgb: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    enhance_contrast: bool = True,
    denoise: bool = False,
) -> Dict[str, Any]:
    """Tool 2: Resize, optional CLAHE/percentile contrast enhancement, and optional denoising."""
    orig_h, orig_w = image_rgb.shape[:2]
    pil_img = Image.fromarray(image_rgb).resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
    proc = np.array(pil_img, dtype=np.uint8)
    ops_applied: List[str] = [f"resize({orig_w}x{orig_h}->{target_size[1]}x{target_size[0]})"]

    if denoise:
        if CV2_AVAILABLE:
            proc = cv2.GaussianBlur(proc, (3, 3), 0)
            ops_applied.append("gaussian_blur_cv2(3x3)")
        else:
            proc = np.stack([ndimage.gaussian_filter(proc[:, :, ch], sigma=0.8) for ch in range(3)], axis=2).astype(
                np.uint8
            )
            ops_applied.append("gaussian_filter_scipy(sigma=0.8)")

    if enhance_contrast:
        if CV2_AVAILABLE:
            lab = cv2.cvtColor(proc, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            proc = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
            ops_applied.append("clahe_lab(clip=2.0)")
        else:
            # Percentile contrast stretching fallback
            p2, p98 = np.percentile(proc, (2, 98))
            if p98 > p2:
                proc = np.clip((proc.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
            ops_applied.append("percentile_contrast_stretch(2-98)")

    return {
        "ok": True,
        "preprocessed_rgb": proc,
        "summary": {
            "original_size": [int(orig_w), int(orig_h)],
            "target_size": [int(target_size[1]), int(target_size[0])],
            "operations": ops_applied,
        },
    }


def segment_inference_tool(
    preprocessed_rgb: np.ndarray,
    model_id: str = "cbam_unet_v2",
    bbox_prompt: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Tool 3: Run lesion segmentation model and return probability map + traceable model info."""
    try:
        prob_map, model_info = run_model_inference(preprocessed_rgb, model_id=model_id, bbox_prompt=bbox_prompt)
    except Exception as exc:
        return {"ok": False, "error": f"Model inference failed: {exc}"}

    return {
        "ok": True,
        "prob_map": prob_map,
        "model_info": model_info,
    }


def postprocess_tool(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    keep_largest: bool = True,
    fill_holes: bool = True,
    min_component_pixels: int = 40,
) -> Dict[str, Any]:
    """Tool 4: Thresholding, hole filling, small noise removal, and largest-component filtering."""
    mask = (prob_map >= threshold).astype(np.uint8)
    ops_applied: List[str] = [f"threshold({threshold:.2f})"]

    if fill_holes and mask.any():
        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
        ops_applied.append("binary_fill_holes")

    labeled, num_features = ndimage.label(mask)
    if num_features > 0:
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        if keep_largest:
            largest_idx = int(np.argmax(sizes)) + 1
            mask = (labeled == largest_idx).astype(np.uint8)
            ops_applied.append(f"keep_largest_component(from_{num_features})")
        else:
            keep_mask = np.zeros_like(mask)
            kept = 0
            for idx, sz in enumerate(sizes, start=1):
                if sz >= min_component_pixels:
                    keep_mask[labeled == idx] = 1
                    kept += 1
            mask = keep_mask
            ops_applied.append(f"remove_small_objects(min={min_component_pixels}, kept={kept})")

    return {
        "ok": True,
        "mask": mask,
        "summary": {
            "threshold": round(float(threshold), 4),
            "operations": ops_applied,
            "foreground_pixels": int(mask.sum()),
        },
    }


def _compute_hd95(pred: np.ndarray, gt: np.ndarray) -> Optional[float]:
    """Compute 95th percentile Hausdorff Distance between two binary masks."""
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    if not pred_bool.any() or not gt_bool.any():
        return None
    pred_border = pred_bool ^ ndimage.binary_erosion(pred_bool)
    gt_border = gt_bool ^ ndimage.binary_erosion(gt_bool)
    pts_p = np.argwhere(pred_border)
    pts_g = np.argwhere(gt_border)
    if len(pts_p) == 0 or len(pts_g) == 0:
        return None
    dists = cdist(pts_p, pts_g)
    d_pg = dists.min(axis=1)
    d_gp = dists.min(axis=0)
    return round(float(np.percentile(np.concatenate([d_pg, d_gp]), 95)), 2)


def evaluate_metrics_tool(
    mask: np.ndarray,
    prob_map: np.ndarray,
    gt_mask_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Tool 5: Compute lesion statistics, optional GT evaluation metrics (Dice/IoU/HD95), and quality self-check."""
    h, w = mask.shape
    total_pixels = h * w
    fg_pixels = int(mask.sum())
    area_ratio = fg_pixels / float(total_pixels) if total_pixels > 0 else 0.0
    mean_conf = float(prob_map[mask > 0].mean()) if fg_pixels > 0 else 0.0

    labeled, num_regions = ndimage.label(mask)
    bbox = None
    centroid = None
    if fg_pixels > 0:
        ys, xs = np.where(mask > 0)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        centroid = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]

    warnings: List[str] = []
    suggested_action: Optional[str] = None
    if area_ratio < QUALITY_THRESHOLDS["min_area_ratio"]:
        warnings.append(f"Lesion area ratio too small ({area_ratio * 100:.2f}%): possible missed lesion.")
        suggested_action = "lower_threshold"
    elif area_ratio > QUALITY_THRESHOLDS["max_area_ratio"]:
        warnings.append(f"Lesion area ratio too large ({area_ratio * 100:.2f}%): possible over-segmentation.")
        suggested_action = "raise_threshold"
    if fg_pixels > 0 and mean_conf < QUALITY_THRESHOLDS["min_mean_confidence"]:
        warnings.append(f"Low mean lesion confidence ({mean_conf:.2f}): recommend human review.")

    gt_metrics: Optional[Dict[str, Any]] = None
    if gt_mask_path:
        gt_p = Path(gt_mask_path)
        if gt_p.exists():
            with Image.open(gt_p) as gt_img:
                gt_resized = gt_img.convert("L").resize((w, h), Image.Resampling.NEAREST)
                gt_arr = (np.array(gt_resized) > 127).astype(np.uint8)
            tp = int(np.logical_and(mask == 1, gt_arr == 1).sum())
            fp = int(np.logical_and(mask == 1, gt_arr == 0).sum())
            fn = int(np.logical_and(mask == 0, gt_arr == 1).sum())
            dice = (2.0 * tp) / max(2 * tp + fp + fn, 1)
            iou = tp / max(tp + fp + fn, 1)
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            hd95 = _compute_hd95(mask, gt_arr)
            gt_metrics = {
                "dice": round(float(dice), 4),
                "iou": round(float(iou), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "hd95": hd95,
            }

    return {
        "ok": True,
        "statistics": {
            "lesion_pixels": fg_pixels,
            "total_pixels": int(total_pixels),
            "area_ratio_percent": round(area_ratio * 100.0, 2),
            "num_regions": int(num_regions),
            "mean_confidence": round(mean_conf, 4),
            "bbox_xyxy": bbox,
            "centroid_xy": centroid,
        },
        "gt_metrics": gt_metrics,
        "quality_check": {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "suggested_action": suggested_action,
        },
    }


def build_overlay_image(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create RGB visualization with semi-transparent lesion fill and bright green contour."""
    overlay = image_rgb.astype(np.float32).copy()
    fg = mask > 0
    # Reddish-orange translucent fill
    overlay[fg, 0] = overlay[fg, 0] * 0.55 + 255.0 * 0.45
    overlay[fg, 1] = overlay[fg, 1] * 0.55 + 65.0 * 0.45
    overlay[fg, 2] = overlay[fg, 2] * 0.55 + 54.0 * 0.45

    # Draw bright green boundary contour
    if fg.any():
        border = fg ^ ndimage.binary_erosion(fg)
        border = ndimage.binary_dilation(border, iterations=1)
        overlay[border, 0] = 0
        overlay[border, 1] = 255
        overlay[border, 2] = 128

    return np.clip(overlay, 0, 255).astype(np.uint8)


def generate_report_tool(
    task_id: str,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    trace_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Tool 6: Save mask, overlay image, traceable JSON log, and Markdown clinical-assistant report."""
    task_out_dir = REPORTS_DIR / task_id
    task_out_dir.mkdir(parents=True, exist_ok=True)

    orig_path = task_out_dir / "original.png"
    mask_path = task_out_dir / "mask.png"
    overlay_path = task_out_dir / "overlay.png"
    report_md_path = task_out_dir / f"report_{task_id}.md"
    trace_json_path = TRACES_DIR / f"trace_{task_id}.json"

    overlay_rgb = build_overlay_image(image_rgb, mask)
    Image.fromarray(image_rgb).save(orig_path)
    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
    Image.fromarray(overlay_rgb).save(overlay_path)

    stats = trace_record.get("statistics", {})
    gt_metrics = trace_record.get("gt_metrics")
    model_info = trace_record.get("model_info", {})
    qc = trace_record.get("quality_check", {})

    lines = [
        f"# 医学图像病灶分割分析报告 (`{task_id}`)",
        "",
        f"- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **影像模态与任务**: {TASK_METADATA['modality']} — {TASK_METADATA['lesion_type']}",
        f"- **用户原始指令**: `{trace_record.get('user_instruction', '')}`",
        f"- **使用模型与版本**: {model_info.get('model_name', 'N/A')} (`{model_info.get('model_id')}` v{model_info.get('model_version', 'N/A')})",
        f"- **人工确认状态**: {trace_record.get('human_confirmation_status', 'N/A')}",
        "",
        "## 1. 病灶定量统计",
        f"- 病灶像素面积: `{stats.get('lesion_pixels', 0)}` px (占比 `{stats.get('area_ratio_percent', 0)}%`)",
        f"- 连通区域数量: `{stats.get('num_regions', 0)}`",
        f"- 平均预测置信度: `{stats.get('mean_confidence', 0)}`",
        f"- 外接矩形 (x1, y1, x2, y2): `{stats.get('bbox_xyxy')}`",
        "",
    ]

    if gt_metrics:
        lines.extend(
            [
                "## 2. 真值对比评估指标 (Ground Truth)",
                f"- **Dice**: `{gt_metrics.get('dice')}`",
                f"- **IoU**: `{gt_metrics.get('iou')}`",
                f"- **Precision**: `{gt_metrics.get('precision')}`",
                f"- **Recall**: `{gt_metrics.get('recall')}`",
                f"- **HD95**: `{gt_metrics.get('hd95')}` px",
                "",
            ]
        )

    lines.append("## 3. 质量自检与告警")
    if qc.get("passed", True):
        lines.append("- 质量自检通过，未检测到明显过分割或漏检异常。")
    else:
        for w_msg in qc.get("warnings", []):
            lines.append(f"- [告警] {w_msg}")

    lines.extend(["", "## 4. 工具调用追溯日志"])
    for idx, step in enumerate(trace_record.get("steps", []), start=1):
        lines.append(
            f"{idx}. `{step['tool']}` | 状态: `{step['status']}` | 耗时: `{step['duration_ms']} ms` | 详情: `{json.dumps(step.get('summary', {}), ensure_ascii=False)}`"
        )

    lines.extend(
        [
            "",
            "---",
            "> **声明**：本报告由课程项目智能体原型自动生成，仅用于计算机视觉算法研究与教学演示，不作为临床诊断依据。",
        ]
    )

    report_md = "\n".join(lines)
    report_md_path.write_text(report_md, encoding="utf-8")

    # Persist full JSON trace
    trace_payload = dict(trace_record)
    trace_payload["artifacts"] = {
        "original": str(orig_path),
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "report_md": str(report_md_path),
        "trace_json": str(trace_json_path),
    }
    trace_json_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "overlay_rgb": overlay_rgb,
        "report_md": report_md,
        "artifacts": trace_payload["artifacts"],
    }
