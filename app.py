import json
import tempfile
from pathlib import Path

import streamlit as st

from agent.workflow import SegmentationAgent
from config import DATA_DIR, DEMO_DATA_DIR, MODEL_REGISTRY, PROJECT_ROOT, TASK_METADATA

st.set_page_config(
    page_title="结肠镜息肉分割智能体系统",
    layout="wide",
)


def _save_upload(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getvalue())
    tmp.flush()
    tmp.close()
    return tmp.name


def _collect_sample_files():
    """优先加载 Kvasir-SEG 测试集样本，便于直接演示真实病例。"""
    samples = []
    splits_file = DATA_DIR / "splits.json"
    if splits_file.exists():
        splits = json.loads(splits_file.read_text(encoding="utf-8"))
        for item in splits.get("test", [])[:20]:
            img_p = Path(item["image"])
            if not img_p.is_absolute():
                img_p = PROJECT_ROOT / img_p
            msk_p = Path(item["mask"])
            if not msk_p.is_absolute():
                msk_p = PROJECT_ROOT / msk_p
            if img_p.exists():
                samples.append((f"[测试集] {img_p.name}", str(img_p), str(msk_p) if msk_p.exists() else None))

    # 若未下载完整 Kvasir-SEG 数据集，则回退展示内置演示病例
    if not samples:
        for p in sorted(DEMO_DATA_DIR.glob("*.png")):
            if p.stem.endswith("_mask") or p.stem.startswith("abnormal_"):
                continue
            msk_p = p.with_name(f"{p.stem}_mask.png")
            samples.append((f"[示例病例] {p.name}", str(p), str(msk_p) if msk_p.exists() else None))

    # 补充异常测试文件用于演示异常拦截
    for p in sorted(DEMO_DATA_DIR.glob("abnormal_*")):
        if p.is_file():
            samples.append((f"[异常样例] {p.name}", str(p), None))
    return samples


def main() -> None:
    st.title("医学图像病灶分割智能体系统")
    st.caption(
        f"当前任务：{TASK_METADATA['modality']} / {TASK_METADATA['lesion_type']}（数据集：{TASK_METADATA['dataset_reference']}）"
    )

    if "agent" not in st.session_state:
        st.session_state.agent = SegmentationAgent()
    if "workflow_state" not in st.session_state:
        st.session_state.workflow_state = None
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.subheader("任务输入")
        input_mode = st.radio("发起方式", ["自然语言", "参数表单"], horizontal=True)

        use_llm = False
        llm_api_key = ""
        llm_base_url = "https://api.openai.com/v1"
        llm_model = "gpt-4o-mini"

        if input_mode == "自然语言":
            user_instruction = st.text_area(
                "任务指令",
                value="检查输入图像，做对比度增强后用 cbam_unet 分割息肉，保留最大连通域，阈值设为0.5，最后导出报告",
                height=100,
            )
            with st.expander("LLM 接口配置（可选）"):
                use_llm = st.checkbox("使用外部 LLM 解析指令（未配置时默认走本地规则）", value=False)
                llm_api_key = st.text_input("API Key", type="password")
                llm_base_url = st.text_input("Base URL", value=llm_base_url)
                llm_model = st.text_input("模型名", value=llm_model)
            form_overrides = None
        else:
            user_instruction = "表单方式发起分割任务"
            model_id = st.selectbox(
                "分割模型",
                options=list(MODEL_REGISTRY.keys()),
                format_func=lambda k: f"{MODEL_REGISTRY[k]['name']} (v{MODEL_REGISTRY[k]['version']})",
            )
            enhance_contrast = st.checkbox("对比度增强 (CLAHE)", value=True)
            denoise = st.checkbox("高斯去噪", value=False)
            threshold = st.slider("二值化阈值", 0.10, 0.90, 0.50, 0.05)
            keep_largest = st.checkbox("保留最大连通域", value=True)
            fill_holes = st.checkbox("孔洞填充", value=True)
            auto_retry = st.checkbox("质量异常自动重调阈值", value=True)
            generate_report = st.checkbox("保存结果与追溯日志", value=True)
            form_overrides = {
                "model_id": model_id,
                "enhance_contrast": enhance_contrast,
                "denoise": denoise,
                "threshold": threshold,
                "keep_largest": keep_largest,
                "fill_holes": fill_holes,
                "auto_retry": auto_retry,
                "generate_report": generate_report,
            }

        st.divider()
        st.subheader("图像载入")
        source_mode = st.radio("来源", ["测试集样例", "本地上传"], horizontal=True)
        image_path = None
        gt_mask_path = None

        if source_mode == "测试集样例":
            samples = _collect_sample_files()
            if not samples:
                st.warning("尚未检测到测试样例，请先完成数据集划分或生成异常测试文件。")
            else:
                labels = [s[0] for s in samples]
                idx = st.selectbox("选择图像", range(len(labels)), format_func=lambda i: labels[i])
                _, image_path, gt_mask_path = samples[idx]
                if gt_mask_path:
                    st.caption(f"已关联标注真值：{Path(gt_mask_path).name}")
        else:
            up_img = st.file_uploader("上传影像文件", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
            up_gt = st.file_uploader("可选：上传标注掩膜 (GT)", type=["png", "jpg", "jpeg", "bmp"])
            if up_img is not None:
                image_path = _save_upload(up_img)
            if up_gt is not None:
                gt_mask_path = _save_upload(up_gt)

        require_confirm = st.checkbox("推理前需要人工确认", value=True)
        run_btn = st.button("开始执行", type="primary", use_container_width=True)

        if st.session_state.history:
            st.divider()
            st.subheader("本次会话记录")
            for item in reversed(st.session_state.history[-6:]):
                st.caption(f"{item['task_id']} | {item['status']} | {item['model_id']}")

    if run_btn:
        if not image_path:
            st.error("请先选择或上传待分割图像。")
        else:
            agent: SegmentationAgent = st.session_state.agent
            state = agent.start_prepare_stage(
                image_path=image_path,
                user_instruction=user_instruction,
                form_overrides=form_overrides,
                gt_mask_path=gt_mask_path,
                use_llm=use_llm,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
            )
            if state.status == "awaiting_confirmation" and not require_confirm:
                state = agent.execute_after_confirmation(state, confirmation_note="自动确认")
            st.session_state.workflow_state = state
            if state.status in ("completed", "failed"):
                st.session_state.history.append(
                    {"task_id": state.task_id, "status": state.status, "model_id": state.plan.get("model_id", "-")}
                )

    state = st.session_state.workflow_state
    if state is None:
        st.info("在左侧输入指令或设置参数，载入测试图像后点击“开始执行”。")
        return

    if state.status == "failed":
        st.error(f"任务终止：{state.error_message}")
        st.subheader("执行日志")
        st.json(state.steps)
        return

    if state.status == "awaiting_confirmation":
        st.warning("已完成文件检查与预处理，请核对预处理图像和模型参数后继续。")
        c1, c2, c3 = st.columns([1, 1, 1.2])
        with c1:
            st.image(state.image_rgb, caption="原始图像", use_container_width=True)
        with c2:
            st.image(state.preprocessed_rgb, caption="预处理结果", use_container_width=True)
        with c3:
            st.markdown("#### 参数确认")
            conf_model = st.selectbox(
                "模型选择",
                options=list(MODEL_REGISTRY.keys()),
                index=list(MODEL_REGISTRY.keys()).index(state.plan["model_id"]),
                format_func=lambda k: MODEL_REGISTRY[k]["name"],
            )
            conf_thresh = st.slider("二值化阈值", 0.10, 0.90, float(state.plan["threshold"]), 0.05)
            conf_largest = st.checkbox("仅保留最大连通域", value=bool(state.plan["keep_largest"]))
            if st.button("确认并执行分割", type="primary", use_container_width=True):
                state = st.session_state.agent.execute_after_confirmation(
                    state,
                    confirmed_overrides={
                        "model_id": conf_model,
                        "threshold": conf_thresh,
                        "keep_largest": conf_largest,
                    },
                    confirmation_note=f"人工确认 (model={conf_model}, threshold={conf_thresh})",
                )
                st.session_state.workflow_state = state
                st.session_state.history.append(
                    {"task_id": state.task_id, "status": state.status, "model_id": state.plan.get("model_id", "-")}
                )
                st.rerun()
        return

    st.success(f"任务完成 | 编号：{state.task_id} | 确认状态：{state.human_confirmation_status}")

    if state.model_info.get("fallback_used"):
        st.info(f"模型说明：{state.model_info.get('fallback_reason')}")

    qc = state.quality_check
    if not qc.get("passed", True):
        for w_msg in qc.get("warnings", []):
            st.warning(f"质量检查提示：{w_msg}")

    st.subheader("分割结果对比")
    col1, col2, col3, col4 = st.columns(4)
    col1.image(state.image_rgb, caption="原图", use_container_width=True)
    col2.image(state.preprocessed_rgb, caption="预处理图", use_container_width=True)
    col3.image((state.mask * 255).astype("uint8"), caption="预测掩膜", use_container_width=True)
    col4.image(state.overlay_rgb, caption="叠加轮廓图", use_container_width=True)

    st.subheader("定量统计")
    stats = state.statistics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("病灶面积占比", f"{stats.get('area_ratio_percent', 0)}%")
    m2.metric("病灶像素数", f"{stats.get('lesion_pixels', 0)} px")
    m3.metric("连通区域数", f"{stats.get('num_regions', 0)}")
    m4.metric("平均置信度", f"{stats.get('mean_confidence', 0):.3f}")

    if state.gt_metrics:
        st.markdown("**与标注真值 (GT) 对比指标**")
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Dice", f"{state.gt_metrics['dice']:.4f}")
        g2.metric("IoU", f"{state.gt_metrics['iou']:.4f}")
        g3.metric("Precision", f"{state.gt_metrics['precision']:.4f}")
        g4.metric("Recall", f"{state.gt_metrics['recall']:.4f}")
        g5.metric("HD95 (px)", f"{state.gt_metrics['hd95']}")

    st.subheader("操作日志与报告")
    tab_log, tab_report, tab_json = st.tabs(["工具调用记录", "分析报告", "追溯文件 (JSON)"])

    with tab_log:
        st.dataframe(
            [
                {
                    "序号": i + 1,
                    "工具": s["tool"],
                    "状态": s["status"],
                    "时间": s["timestamp"],
                    "耗时(ms)": s["duration_ms"],
                    "参数": json.dumps(s["params"], ensure_ascii=False),
                }
                for i, s in enumerate(state.steps)
            ],
            use_container_width=True,
        )

    with tab_report:
        if state.report_md:
            st.markdown(state.report_md)
            st.download_button(
                "下载报告 (.md)",
                data=state.report_md.encode("utf-8"),
                file_name=f"report_{state.task_id}.md",
                mime="text/markdown",
            )
        else:
            st.info("本次任务未勾选报告导出。")

    with tab_json:
        trace_str = json.dumps(state.to_trace_dict(), ensure_ascii=False, indent=2)
        st.code(trace_str, language="json")
        st.download_button(
            "下载追溯日志 (.json)",
            data=trace_str.encode("utf-8"),
            file_name=f"trace_{state.task_id}.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
