"""Instruction planner: supports optional LLM JSON tool planning with deterministic rule-based fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from config import LLM_CONFIG, MODEL_REGISTRY


DEFAULT_PLAN: Dict[str, Any] = {
    "model_id": "cbam_unet_v2",
    "enhance_contrast": True,
    "denoise": False,
    "threshold": 0.50,
    "keep_largest": True,
    "fill_holes": True,
    "auto_retry": True,
    "generate_report": True,
    "planner_mode": "rule_based",
    "tool_sequence": [
        "inspect_image_tool",
        "preprocess_tool",
        "segment_inference_tool",
        "postprocess_tool",
        "evaluate_metrics_tool",
        "generate_report_tool",
    ],
}


def parse_instruction_rule_based(instruction: str) -> Dict[str, Any]:
    """Deterministic Chinese/English natural-language parser so the agent works offline with 100% stability."""
    text = (instruction or "").strip()
    lower = text.lower()
    plan = dict(DEFAULT_PLAN)
    plan["planner_mode"] = "rule_based"
    plan["parsed_notes"] = []

    # 1. Model selection
    if any(k in lower for k in ["medsam", "sam", "提示"]):
        plan["model_id"] = "medsam_adapter"
        plan["parsed_notes"].append("模型选择: MedSAM 适配器")
    elif any(k in lower for k in ["otsu", "传统", "baseline", "颜色"]):
        plan["model_id"] = "color_otsu_baseline"
        plan["parsed_notes"].append("模型选择: 传统颜色显著性+Otsu基线")
    elif any(k in lower for k in ["cbam", "改进", "注意力", "attention"]):
        plan["model_id"] = "cbam_unet_v2"
        plan["parsed_notes"].append("模型选择: 改进版 CBAM-UNet")
    elif any(k in lower for k in ["unet", "u-net"]):
        plan["model_id"] = "unet_v1"
        plan["parsed_notes"].append("模型选择: 标准 U-Net")

    # 2. Preprocessing switches
    if any(k in lower for k in ["不增强", "关闭对比度", "无增强", "no clahe", "skip enhance"]):
        plan["enhance_contrast"] = False
        plan["parsed_notes"].append("预处理: 关闭对比度增强")
    elif any(k in lower for k in ["增强", "clahe", "对比度"]):
        plan["enhance_contrast"] = True
        plan["parsed_notes"].append("预处理: 开启 CLAHE 对比度增强")

    if any(k in lower for k in ["去噪", "平滑", "滤波", "denoise"]):
        plan["denoise"] = True
        plan["parsed_notes"].append("预处理: 开启高斯去噪")

    # 3. Threshold extraction (e.g., "阈值0.45", "threshold=0.6")
    m = re.search(r"(?:阈值|threshold)\s*[=：:为]?\s*(0?\.\d+|1\.0)", lower)
    if m:
        val = float(m.group(1))
        if 0.05 <= val <= 0.95:
            plan["threshold"] = round(val, 2)
            plan["parsed_notes"].append(f"后处理阈值: {plan['threshold']}")

    # 4. Post-processing switches
    if any(k in lower for k in ["多病灶", "保留全部", "不限最大", "all components", "multiple"]):
        plan["keep_largest"] = False
        plan["parsed_notes"].append("后处理: 保留多个病灶连通域")
    elif any(k in lower for k in ["最大连通", "去噪点", "主病灶", "largest"]):
        plan["keep_largest"] = True
        plan["parsed_notes"].append("后处理: 保留最大连通域")

    if any(k in lower for k in ["不填充", "no fill"]):
        plan["fill_holes"] = False

    if any(k in lower for k in ["不生成报告", "无需报告", "skip report"]):
        plan["generate_report"] = False
        plan["tool_sequence"] = [t for t in plan["tool_sequence"] if t != "generate_report_tool"]

    return plan


def parse_instruction_with_llm(
    instruction: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Optional LLM-backed instruction parser; falls back cleanly to rule-based parser on any error."""
    key = api_key or LLM_CONFIG["api_key"]
    if not key:
        return parse_instruction_rule_based(instruction)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=base_url or LLM_CONFIG["base_url"])
        system_prompt = (
            "You are a medical image segmentation agent planner. "
            "Parse the user's instruction into a strict JSON object with keys: "
            "model_id (one of: cbam_unet_v2, unet_v1, medsam_adapter, color_otsu_baseline), "
            "enhance_contrast (bool), denoise (bool), threshold (float between 0.1 and 0.9), "
            "keep_largest (bool), fill_holes (bool), auto_retry (bool), generate_report (bool)."
        )
        resp = client.chat.completions.create(
            model=model_name or LLM_CONFIG["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instruction},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=12,
        )
        raw = json.loads(resp.choices[0].message.content)
        plan = dict(DEFAULT_PLAN)
        if raw.get("model_id") in MODEL_REGISTRY:
            plan["model_id"] = raw["model_id"]
        for bkey in ("enhance_contrast", "denoise", "keep_largest", "fill_holes", "auto_retry", "generate_report"):
            if isinstance(raw.get(bkey), bool):
                plan[bkey] = raw[bkey]
        if isinstance(raw.get("threshold"), (int, float)) and 0.05 <= float(raw["threshold"]) <= 0.95:
            plan["threshold"] = round(float(raw["threshold"]), 2)
        if not plan["generate_report"]:
            plan["tool_sequence"] = [t for t in plan["tool_sequence"] if t != "generate_report_tool"]
        plan["planner_mode"] = f"llm({model_name or LLM_CONFIG['model']})"
        plan["parsed_notes"] = ["由大语言模型解析生成工具调用计划"]
        return plan
    except Exception as exc:
        fallback = parse_instruction_rule_based(instruction)
        fallback["planner_mode"] = "rule_based_fallback"
        fallback["parsed_notes"].append(f"LLM 解析不可用，已自动切换规则引擎 ({exc})")
        return fallback
