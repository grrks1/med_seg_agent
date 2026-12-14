"""Generate realistic synthetic colonoscopy polyp demo samples + abnormal test cases for instant verification."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEMO_DATA_DIR


def _make_polyp_sample(
    seed: int,
    size: int = 256,
    center: tuple[float, float] = (0.5, 0.5),
    radii: tuple[float, float] = (0.18, 0.14),
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    yn, xn = yy / float(size), xx / float(size)

    # Mucosa pink-orange background with gentle radial illumination falloff
    dist_center = np.sqrt((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
    vignette = np.clip(1.0 - 0.55 * dist_center, 0.45, 1.0)
    bg = np.zeros((size, size, 3), dtype=np.float32)
    bg[:, :, 0] = 205 * vignette
    bg[:, :, 1] = 128 * vignette
    bg[:, :, 2] = 115 * vignette
    bg += rng.normal(0, 4.5, size=(size, size, 3))

    # Irregular elliptical polyp lesion
    angle = np.arctan2(yn - center[1], xn - center[0])
    wobble = 1.0 + 0.12 * np.sin(3 * angle + seed) + 0.08 * np.cos(5 * angle - seed)
    ell = ((xn - center[0]) / (radii[0] * wobble)) ** 2 + ((yn - center[1]) / (radii[1] * wobble)) ** 2
    mask = (ell <= 1.0).astype(np.uint8)

    # Distinct reddish-crimson polyp texture with subtle highlight
    lesion = np.zeros_like(bg)
    lesion[:, :, 0] = 155 + 25 * (1.0 - np.clip(ell, 0, 1))
    lesion[:, :, 1] = 52 + 18 * (1.0 - np.clip(ell, 0, 1))
    lesion[:, :, 2] = 62 + 15 * (1.0 - np.clip(ell, 0, 1))
    lesion += rng.normal(0, 6.0, size=(size, size, 3))

    img = bg.copy()
    img[mask > 0] = lesion[mask > 0]
    return np.clip(img, 0, 255).astype(np.uint8), (mask * 255).astype(np.uint8)


def generate_demo_suite() -> None:
    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("polyp_case_01", 101, (0.48, 0.52), (0.20, 0.16)),
        ("polyp_case_02", 202, (0.60, 0.42), (0.15, 0.13)),
        ("polyp_case_03", 303, (0.38, 0.58), (0.22, 0.17)),
        ("polyp_case_04", 404, (0.52, 0.46), (0.12, 0.10)),
        ("polyp_case_05", 505, (0.44, 0.44), (0.18, 0.19)),
    ]
    for name, seed, center, radii in specs:
        img, msk = _make_polyp_sample(seed=seed, center=center, radii=radii)
        Image.fromarray(img).save(DEMO_DATA_DIR / f"{name}.png")
        Image.fromarray(msk).save(DEMO_DATA_DIR / f"{name}_mask.png")

    # Abnormal test cases for agent exception-handling verification
    blank = np.zeros((256, 256, 3), dtype=np.uint8)
    Image.fromarray(blank).save(DEMO_DATA_DIR / "abnormal_blank.png")
    (DEMO_DATA_DIR / "abnormal_corrupted.png").write_bytes(b"NOT_A_VALID_PNG_IMAGE_BYTES")
    (DEMO_DATA_DIR / "abnormal_unsupported.txt").write_text("invalid file format", encoding="utf-8")

    print(f"[Demo] Created 5 polyp cases + 3 abnormal test files in {DEMO_DATA_DIR}")


if __name__ == "__main__":
    generate_demo_suite()
