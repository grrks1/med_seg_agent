"""智能体工作流自动化评测脚本（20条用例，优先使用 Kvasir-SEG 真实测试集样本）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.workflow import SegmentationAgent
from config import DATA_DIR, DEMO_DATA_DIR, OUTPUTS_DIR
from tests.create_demo_data import generate_demo_suite


def _load_eval_samples() -> List[Tuple[str, str]]:
    """优先从 Kvasir-SEG 固定测试集取 5 张真实样本；若尚未划分则回退到演示样本。"""
    splits_path = DATA_DIR / "splits.json"
    if splits_path.exists():
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        test_items = splits.get("test", [])
        if len(test_items) >= 5:
            out = []
            for item in test_items[:5]:
                img_p = Path(item["image"])
                msk_p = Path(item["mask"])
                if not img_p.is_absolute():
                    img_p = PROJECT_ROOT / img_p
                if not msk_p.is_absolute():
                    msk_p = PROJECT_ROOT / msk_p
                if img_p.exists() and msk_p.exists():
                    out.append((str(img_p), str(msk_p)))
            if len(out) >= 5:
                return out

    if not (DEMO_DATA_DIR / "polyp_case_01.png").exists():
        generate_demo_suite()
    return [
        (str(DEMO_DATA_DIR / f"polyp_case_0{i}.png"), str(DEMO_DATA_DIR / f"polyp_case_0{i}_mask.png"))
        for i in range(1, 6)
    ]


def run_workflow_benchmark() -> Dict[str, Any]:
    if not (DEMO_DATA_DIR / "abnormal_blank.png").exists():
        generate_demo_suite()

    samples = _load_eval_samples()
    (p1, m1), (p2, m2), (p3, m3), (p4, m4), (p5, m5) = samples
    agent = SegmentationAgent()

    test_cases: List[Dict[str, Any]] = [
        {"name": "NL_01_default_cbam", "img": p1, "gt": m1, "instr": "用cbam改进模型分割息肉并生成报告", "expect_status": "completed", "expect_model": "cbam_unet_v2"},
        {"name": "NL_02_unet_baseline", "img": p2, "gt": m2, "instr": "请使用标准U-Net模型分割病灶，阈值0.45", "expect_status": "completed", "expect_model": "unet_v1", "expect_th": 0.45},
        {"name": "NL_03_otsu_traditional", "img": p3, "gt": m3, "instr": "使用传统otsu方法分割，开启高斯去噪", "expect_status": "completed", "expect_model": "color_otsu_baseline"},
        {"name": "NL_04_medsam_adapter", "img": p4, "gt": m4, "instr": "调用MedSAM分割当前结肠镜图像", "expect_status": "completed", "expect_model": "medsam_adapter"},
        {"name": "NL_05_skip_contrast", "img": p5, "gt": m5, "instr": "不增强对比度，保留最大连通域并输出报告", "expect_status": "completed", "expect_model": "cbam_unet_v2"},
        {"name": "NL_06_multi_lesion", "img": p1, "gt": m1, "instr": "保留全部多病灶连通域，阈值0.55", "expect_status": "completed", "expect_th": 0.55},
        {"name": "NL_07_skip_report", "img": p2, "gt": m2, "instr": "快速分割息肉，不生成报告", "expect_status": "completed"},
        {"name": "NL_08_english_prompt", "img": p3, "gt": m3, "instr": "Run unet with denoise and threshold=0.40", "expect_status": "completed", "expect_model": "unet_v1", "expect_th": 0.40},
        {"name": "NL_09_high_threshold_self_correct", "img": p4, "gt": m4, "instr": "用cbam模型分割，阈值0.90", "expect_status": "completed"},
        {"name": "NL_10_low_threshold_self_correct", "img": p5, "gt": m5, "instr": "用cbam模型分割，阈值0.10", "expect_status": "completed"},
        {"name": "FORM_11_basic", "img": p1, "gt": m1, "instr": "", "form": {"model_id": "cbam_unet_v2", "threshold": 0.5}, "expect_status": "completed", "expect_model": "cbam_unet_v2"},
        {"name": "FORM_12_cbam_denoise", "img": p2, "gt": m2, "instr": "", "form": {"model_id": "cbam_unet_v2", "denoise": True, "threshold": 0.55}, "expect_status": "completed", "expect_model": "cbam_unet_v2"},
        {"name": "FORM_13_no_gt", "img": p3, "gt": None, "instr": "", "form": {"model_id": "unet_v1", "keep_largest": True}, "expect_status": "completed"},
        {"name": "HITL_14_two_stage_confirm", "img": p4, "gt": m4, "instr": "检查图像并用cbam分割", "two_stage": True, "expect_status": "completed"},
        {"name": "HITL_15_override_on_confirm", "img": p5, "gt": m5, "instr": "用unet分割", "two_stage": True, "confirm_override": {"threshold": 0.45}, "expect_status": "completed"},
        {"name": "ERR_16_missing_file", "img": str(DEMO_DATA_DIR / "not_exist.png"), "gt": None, "instr": "分割这张图", "expect_status": "failed"},
        {"name": "ERR_17_blank_image", "img": str(DEMO_DATA_DIR / "abnormal_blank.png"), "gt": None, "instr": "分割全黑异常图", "expect_status": "failed"},
        {"name": "ERR_18_corrupted_png", "img": str(DEMO_DATA_DIR / "abnormal_corrupted.png"), "gt": None, "instr": "分割损坏文件", "expect_status": "failed"},
        {"name": "ERR_19_wrong_extension", "img": str(DEMO_DATA_DIR / "abnormal_unsupported.txt"), "gt": None, "instr": "分割文本文件", "expect_status": "failed"},
        {"name": "ERR_20_empty_instruction_valid_img", "img": p1, "gt": m1, "instr": "", "expect_status": "completed"},
    ]

    results = []
    passed = 0
    dice_scores = []

    for tc in test_cases:
        if tc.get("two_stage"):
            st = agent.start_prepare_stage(image_path=tc["img"], user_instruction=tc["instr"], gt_mask_path=tc["gt"])
            assert st.status == "awaiting_confirmation", f"{tc['name']} 未停留在人工确认阶段"
            st = agent.execute_after_confirmation(st, confirmed_overrides=tc.get("confirm_override"))
        else:
            st = agent.run_all(
                image_path=tc["img"],
                user_instruction=tc["instr"],
                form_overrides=tc.get("form"),
                gt_mask_path=tc["gt"],
            )

        ok = st.status == tc["expect_status"]
        if ok and "expect_model" in tc:
            ok = ok and (st.plan.get("model_id") == tc["expect_model"])
        if ok and "expect_th" in tc:
            ok = ok and (
                st.plan.get("threshold") == tc["expect_th"]
                or st.plan.get("threshold_retried_from") == tc["expect_th"]
            )

        if ok:
            passed += 1
        if st.gt_metrics and st.gt_metrics.get("dice") is not None:
            dice_scores.append(st.gt_metrics["dice"])

        results.append(
            {
                "case": tc["name"],
                "passed": ok,
                "status": st.status,
                "model_id": st.plan.get("model_id"),
                "dice": st.gt_metrics.get("dice") if st.gt_metrics else None,
                "steps_count": len(st.steps),
                "error": st.error_message,
            }
        )

    summary = {
        "total_cases": len(test_cases),
        "passed_cases": passed,
        "workflow_success_rate_percent": round(passed / len(test_cases) * 100.0, 2),
        "mean_case_dice": round(sum(dice_scores) / len(dice_scores), 4) if dice_scores else None,
        "details": results,
    }

    out_path = OUTPUTS_DIR / "agent_workflow_benchmark.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Agent Workflow Benchmark ===")
    print(f"Passed: {passed}/{len(test_cases)} ({summary['workflow_success_rate_percent']}%)")
    print(f"Mean Case Dice (on cases with GT): {summary['mean_case_dice']}")
    print(f"Report saved to: {out_path}")
    return summary


if __name__ == "__main__":
    run_workflow_benchmark()
