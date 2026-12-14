"""Global configuration and model registry for the Medical Lesion Segmentation Agent."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEMO_DATA_DIR = DATA_DIR / "demo_samples"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
TRACES_DIR = OUTPUTS_DIR / "traces"

for _dir in (DATA_DIR, DEMO_DATA_DIR, WEIGHTS_DIR, OUTPUTS_DIR, REPORTS_DIR, TRACES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Default imaging modality & task metadata
TASK_METADATA = {
    "modality": "Colonoscopy RGB (2D Endoscopy)",
    "lesion_type": "Colorectal Polyp (Compatible with ISIC Skin Lesion)",
    "dataset_reference": "Kvasir-SEG (Jha et al., MMM 2020) / ISIC 2018",
    "default_image_size": (256, 256),
}

# Model registry for full traceability (version, architecture, weight path)
MODEL_REGISTRY = {
    "cbam_unet_v2": {
        "name": "CBAM-UNet (Improved Attention Baseline)",
        "version": "2.0.0",
        "backend": "pytorch",
        "weight_path": str(WEIGHTS_DIR / "cbam_unet_kvasir.pth"),
        "description": "Improved U-Net with CBAM channel/spatial attention and Dice+Focal loss.",
    },
    "unet_v1": {
        "name": "Standard U-Net Baseline",
        "version": "1.0.0",
        "backend": "pytorch",
        "weight_path": str(WEIGHTS_DIR / "unet_kvasir.pth"),
        "description": "Classic 4-stage encoder-decoder U-Net baseline for 2D lesion segmentation.",
    },
    "medsam_adapter": {
        "name": "MedSAM Promptable Adapter",
        "version": "1.0.0-adapter",
        "backend": "medsam",
        "weight_path": str(WEIGHTS_DIR / "medsam_vit_b.pth"),
        "description": "Adapter for MedSAM (ViT-B) supporting bounding-box prompt inference.",
    },
    "color_otsu_baseline": {
        "name": "Lab-Contrast + Otsu Traditional Baseline",
        "version": "1.0.0",
        "backend": "traditional",
        "weight_path": None,
        "description": "Zero-dependency traditional baseline using color-contrast saliency and Otsu thresholding.",
    },
}

# Quality self-check thresholds (used by the agent's self-correction & human-in-the-loop)
QUALITY_THRESHOLDS = {
    "min_area_ratio": 0.003,   # < 0.3% area triggers possible missed-lesion warning
    "max_area_ratio": 0.75,    # > 75% area triggers possible over-segmentation warning
    "min_mean_confidence": 0.45,
}

# Optional LLM configuration (OpenAI / DeepSeek / Qwen compatible)
LLM_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY", ""),
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
}
