"""Traceable medical segmentation agent workflow with Human-in-the-Loop confirmation & Self-Correction."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from agent.planner import parse_instruction_rule_based, parse_instruction_with_llm
from agent.tools import (
    build_overlay_image,
    evaluate_metrics_tool,
    generate_report_tool,
    inspect_image_tool,
    postprocess_tool,
    preprocess_tool,
    segment_inference_tool,
)


@dataclass
class WorkflowState:
    """Holds full state and traceable execution log for a single segmentation task."""

    task_id: str
    user_instruction: str
    image_path: str
    gt_mask_path: Optional[str] = None
    plan: Dict[str, Any] = field(default_factory=dict)
    status: str = "initialized"  # initialized | awaiting_confirmation | completed | failed
    error_message: Optional[str] = None
    human_confirmation_status: str = "pending"
    steps: List[Dict[str, Any]] = field(default_factory=list)

    # Intermediate & final artifacts in memory
    image_rgb: Optional[np.ndarray] = None
    preprocessed_rgb: Optional[np.ndarray] = None
    prob_map: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    overlay_rgb: Optional[np.ndarray] = None

    # Metadata & evaluation outputs
    image_metadata: Dict[str, Any] = field(default_factory=dict)
    model_info: Dict[str, Any] = field(default_factory=dict)
    statistics: Dict[str, Any] = field(default_factory=dict)
    gt_metrics: Optional[Dict[str, Any]] = None
    quality_check: Dict[str, Any] = field(default_factory=dict)
    report_md: str = ""
    artifacts: Dict[str, str] = field(default_factory=dict)

    def to_trace_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": self.status,
            "error_message": self.error_message,
            "user_instruction": self.user_instruction,
            "human_confirmation_status": self.human_confirmation_status,
            "plan": self.plan,
            "image_metadata": self.image_metadata,
            "model_info": self.model_info,
            "statistics": self.statistics,
            "gt_metrics": self.gt_metrics,
            "quality_check": self.quality_check,
            "steps": self.steps,
            "artifacts": self.artifacts,
        }


class SegmentationAgent:
    """Orchestrates medical lesion segmentation tools with human confirmation and self-correction."""

    def _record_step(
        self,
        state: WorkflowState,
        tool_name: str,
        status: str,
        start_t: float,
        params: Dict[str, Any],
        summary: Dict[str, Any],
    ) -> None:
        state.steps.append(
            {
                "tool": tool_name,
                "status": status,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "duration_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
                "params": params,
                "summary": summary,
            }
        )

    def start_prepare_stage(
        self,
        image_path: str,
        user_instruction: str = "",
        form_overrides: Optional[Dict[str, Any]] = None,
        gt_mask_path: Optional[str] = None,
        use_llm: bool = False,
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
    ) -> WorkflowState:
        """Stage 1: Parse instruction, inspect image, preprocess, and pause for Human-in-the-Loop confirmation."""
        task_id = f"seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        state = WorkflowState(
            task_id=task_id,
            user_instruction=user_instruction or "表单模式发起任务",
            image_path=image_path,
            gt_mask_path=gt_mask_path,
        )

        # Step 0: Plan
        t0 = time.perf_counter()
        if use_llm:
            plan = parse_instruction_with_llm(
                user_instruction,
                api_key=llm_api_key,
                base_url=llm_base_url,
                model_name=llm_model,
            )
        else:
            plan = parse_instruction_rule_based(user_instruction)

        if form_overrides:
            plan.update({k: v for k, v in form_overrides.items() if v is not None})
            plan["planner_mode"] = "form_config" if not user_instruction else f"{plan['planner_mode']}+form_override"

        state.plan = plan
        self._record_step(
            state,
            "instruction_planner",
            "success",
            t0,
            {"instruction": state.user_instruction},
            {"model_id": plan["model_id"], "threshold": plan["threshold"], "mode": plan["planner_mode"]},
        )

        # Step 1: Inspect Image
        t1 = time.perf_counter()
        insp = inspect_image_tool(image_path)
        if not insp["ok"]:
            state.status = "failed"
            state.error_message = insp["error"]
            self._record_step(state, "inspect_image_tool", "failed", t1, {"image_path": image_path}, {"error": insp["error"]})
            return state

        state.image_rgb = insp["image_rgb"]
        state.image_metadata = insp["metadata"]
        self._record_step(state, "inspect_image_tool", "success", t1, {"image_path": image_path}, insp["metadata"])

        # Step 2: Preprocess
        t2 = time.perf_counter()
        pre_params = {
            "enhance_contrast": bool(plan.get("enhance_contrast", True)),
            "denoise": bool(plan.get("denoise", False)),
        }
        prep = preprocess_tool(state.image_rgb, **pre_params)
        state.preprocessed_rgb = prep["preprocessed_rgb"]
        self._record_step(state, "preprocess_tool", "success", t2, pre_params, prep["summary"])

        state.status = "awaiting_confirmation"
        return state

    def execute_after_confirmation(
        self,
        state: WorkflowState,
        confirmed_overrides: Optional[Dict[str, Any]] = None,
        confirmation_note: str = "用户已确认参数并继续执行",
    ) -> WorkflowState:
        """Stage 2: Run inference, post-processing, quality self-check (+ auto-retry), and report export."""
        if state.status == "failed" or state.preprocessed_rgb is None:
            return state

        if confirmed_overrides:
            state.plan.update({k: v for k, v in confirmed_overrides.items() if v is not None})
        state.human_confirmation_status = confirmation_note

        # Step 3: Model Inference
        t3 = time.perf_counter()
        model_id = state.plan.get("model_id", "cbam_unet_v2")
        inf = segment_inference_tool(state.preprocessed_rgb, model_id=model_id)
        if not inf["ok"]:
            state.status = "failed"
            state.error_message = inf["error"]
            self._record_step(state, "segment_inference_tool", "failed", t3, {"model_id": model_id}, {"error": inf["error"]})
            return state

        state.prob_map = inf["prob_map"]
        state.model_info = inf["model_info"]
        self._record_step(state, "segment_inference_tool", "success", t3, {"model_id": model_id}, inf["model_info"])

        # Step 4 & 5: Post-process + Evaluate (+ Self-Correction retry if needed)
        threshold = float(state.plan.get("threshold", 0.5))
        keep_largest = bool(state.plan.get("keep_largest", True))
        fill_holes = bool(state.plan.get("fill_holes", True))

        def _post_and_eval(th: float, tag: str = "") -> Dict[str, Any]:
            tp = time.perf_counter()
            post_params = {"threshold": th, "keep_largest": keep_largest, "fill_holes": fill_holes}
            post = postprocess_tool(state.prob_map, **post_params)
            self._record_step(state, f"postprocess_tool{tag}", "success", tp, post_params, post["summary"])

            te = time.perf_counter()
            ev = evaluate_metrics_tool(post["mask"], state.prob_map, gt_mask_path=state.gt_mask_path)
            self._record_step(
                state,
                f"evaluate_metrics_tool{tag}",
                "success",
                te,
                {"has_gt": bool(state.gt_mask_path)},
                {"area_ratio_percent": ev["statistics"]["area_ratio_percent"], "qc_passed": ev["quality_check"]["passed"]},
            )
            return {"post": post, "eval": ev}

        res = _post_and_eval(threshold)
        qc = res["eval"]["quality_check"]

        # Self-Correction: automatically adjust threshold once if quality check flags anomaly
        if not qc["passed"] and state.plan.get("auto_retry", True) and qc.get("suggested_action"):
            new_th = max(0.20, round(threshold - 0.15, 2)) if qc["suggested_action"] == "lower_threshold" else min(0.85, round(threshold + 0.15, 2))
            if new_th != threshold:
                state.plan["threshold_retried_from"] = threshold
                state.plan["threshold"] = new_th
                res = _post_and_eval(new_th, tag="_self_correction")

        state.mask = res["post"]["mask"]
        state.statistics = res["eval"]["statistics"]
        state.gt_metrics = res["eval"]["gt_metrics"]
        state.quality_check = res["eval"]["quality_check"]
        state.overlay_rgb = build_overlay_image(state.preprocessed_rgb, state.mask)

        # Step 6: Generate Report & Trace JSON
        if state.plan.get("generate_report", True):
            t6 = time.perf_counter()
            rep = generate_report_tool(
                task_id=state.task_id,
                image_rgb=state.preprocessed_rgb,
                mask=state.mask,
                trace_record=state.to_trace_dict(),
            )
            state.report_md = rep["report_md"]
            state.artifacts = rep["artifacts"]
            self._record_step(
                state,
                "generate_report_tool",
                "success",
                t6,
                {"task_id": state.task_id},
                {"report_md": rep["artifacts"]["report_md"], "trace_json": rep["artifacts"]["trace_json"]},
            )

        state.status = "completed"
        return state

    def run_all(
        self,
        image_path: str,
        user_instruction: str = "",
        form_overrides: Optional[Dict[str, Any]] = None,
        gt_mask_path: Optional[str] = None,
        use_llm: bool = False,
    ) -> WorkflowState:
        """Convenience method for automated batch testing (auto-confirms Stage 1)."""
        state = self.start_prepare_stage(
            image_path=image_path,
            user_instruction=user_instruction,
            form_overrides=form_overrides,
            gt_mask_path=gt_mask_path,
            use_llm=use_llm,
        )
        if state.status == "awaiting_confirmation":
            state = self.execute_after_confirmation(state, confirmation_note="自动确认（批处理测试模式）")
        return state
