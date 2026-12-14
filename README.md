# 医学图像病灶分割智能体系统

本仓库为计算机视觉课程项目（题目 7：医学图像病灶分割智能体设计与实现）的代码与实验记录。系统以结肠镜息肉分割（Kvasir-SEG 数据集）为任务场景，将图像检查、预处理、模型推理、后处理、定量评估与报告归档封装为可调用工具，通过自然语言或表单方式驱动完整工作流，并支持人工确认与过程日志追溯。

## 目录结构

```text
med_seg_agent/
├── app.py                        # Streamlit Web 界面
├── config.py                     # 路径、模型版本与告警阈值配置
├── requirements.txt              # 运行依赖
├── agent/
│   ├── tools.py                  # 6 个分割与辅助工具函数
│   ├── planner.py                # 自然语言规则解析与可选 LLM 解析
│   └── workflow.py               # 智能体状态管理、人工确认与异常自检重试
├── models/
│   ├── unet_baseline.py          # 标准 U-Net、CBAM-UNet、MedSAM 适配与传统基线
│   └── train_eval.py             # 数据划分、训练、测试集评测与曲线绘制
├── tests/
│   ├── create_demo_data.py       # 生成异常测试文件（纯黑图、损坏文件、非法格式）
│   └── eval_agent_workflow.py    # 20 条智能体工作流自动化测试脚本
├── data/
│   ├── Kvasir-SEG/               # 公开结肠镜息肉数据集（1000 张）
│   └── splits.json               # 固定随机种子(42)的 700/150/150 划分文件
├── weights/
│   ├── unet_kvasir.pth           # 标准 U-Net 训练权重
│   └── cbam_unet_kvasir.pth      # 改进版 CBAM-UNet 训练权重
├── docs/
│   └── experiment_log.md         # 数据划分说明与实验记录
└── outputs/                      # 测试集评测结果、训练曲线、案例对比图与追溯日志
```

## 环境与启动

安装依赖：
```bash
pip install -r requirements.txt
```

启动 Web 界面：
```bash
streamlit run app.py
```

运行 20 条智能体工作流测试：
```bash
python tests/eval_agent_workflow.py
```

复现训练与评测：
```bash
python models/train_eval.py split --images data/Kvasir-SEG/images --masks data/Kvasir-SEG/masks
python models/train_eval.py train --model unet_v1 --epochs 20 --batch-size 16
python models/train_eval.py train --model cbam_unet_v2 --epochs 20 --batch-size 16
python models/train_eval.py eval --model unet_v1
python models/train_eval.py eval --model cbam_unet_v2
python models/train_eval.py plot
```

## 主要实验结果（Kvasir-SEG 固定测试集，150 张）

| 模型 | 说明 | Mean Dice | Mean IoU | Precision | Recall | HD95 (px) | 单张耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 传统基线 (`color_otsu_baseline`) | FOV 掩膜 + 色度显著性 + Otsu | 0.1943 | 0.1333 | 0.2655 | 0.1979 | 110.20 | 35.12 ms |
| 标准 U-Net (`unet_v1`) | 4 级编解码 + BCE Loss | 0.7361 | 0.6470 | 0.8131 | 0.7493 | 36.03 | 95.05 ms |
| 改进 CBAM-UNet (`cbam_unet_v2`) | 跳跃连接加 CBAM + Dice-Focal Loss | **0.8125** | **0.7278** | **0.8732** | **0.8180** | **32.69** | 98.13 ms |

智能体工作流测试（`tests/eval_agent_workflow.py`）：20 条测试用例全部通过（通过率 100%，含自然语言解析、表单模式、人工确认两阶段、异常文件拦截与阈值自检重调）。

## 数据与开源引用说明

1. **Kvasir-SEG**：Jha D, Smedsrud P H, Riegler M A, et al. *Kvasir-SEG: A Segmented Polyp Dataset*. MMM 2020. (`https://datasets.simula.no/kvasir-seg/`)
2. **U-Net**：Ronneberger O, Fischer P, Brox T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
3. **CBAM**：Woo S, Park J, Lee J Y, et al. *CBAM: Convolutional Block Attention Module*. ECCV 2018.
4. **MedSAM**：Ma J, He Y, Li F, et al. *Segment Anything in Medical Images*. Nature Communications, 2024.
