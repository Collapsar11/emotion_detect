# Thesis 目录说明

本目录分为三部分：

- `notebooks/`：实验记录、分析、汇报材料
- `scripts/`：可直接运行的数据处理/实验脚本
- `data/`：处理后的数据与结果文件

## 1) notebooks（做什么）

- `notebooks/new_data_end_to_end_workflow.ipynb`
  - 新数据一键流程（推荐主入口）
  - 从原始采集到切窗、baseline、校准对比，一次跑完

- `notebooks/workflow.ipynb`
  - 给导师汇报用总览
  - 讲清楚做了什么、为什么这么做、下一步计划

- `notebooks/bimodal_thesis_plan.ipynb`
  - 方法规划与实验矩阵
  - 定义 manifest、特征、校准、评估路线

- `notebooks/0404.ipynb`
  - 2026-04-04 的实验记录与结果分析

- `notebooks/calibration_mode_comparison.ipynb`
  - 校准模式对比（无校准 / 只校准音频 / 音频+IMU都校准）

- `notebooks/audio_only_calibration_workflow.ipynb`
  - 只校准音频的单独流程（历史版本，可选）

- `notebooks/multimodal_calm_detector.ipynb`
  - calm-only 数据质检工具（不是论文主模型）

## 2) scripts（怎么跑）

- `scripts/prepare_windowed_emotion_dataset.py`
  - 长录音切窗
  - 默认 6s 窗口 + 3s 步长，样本不足时自动加密

- `scripts/run_windowed_baselines.py`
  - 无校准 baseline：
  - Audio-only / IMU-only / Early-fusion

- `scripts/run_windowed_calibration_baselines.py`
  - 校准 baseline，支持：
  - `--calibration-mode audio_only`
  - `--calibration-mode both`

## 3) data（结果放哪里）

- `data/windowed_20260403_0403/`
  - 当前已处理数据与实验产物
  - 主要包含 manifest、特征、预测结果、对比结果

## 推荐使用顺序

1. 先跑 `notebooks/new_data_end_to_end_workflow.ipynb`
2. 再看 `notebooks/0404.ipynb`（结果解释）
3. 汇报时使用 `notebooks/workflow.ipynb`

## 常用命令

```bash
cd /Users/shiluxin/Desktop/AIOT/project
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate casia

python proposal/thesis/scripts/prepare_windowed_emotion_dataset.py
python proposal/thesis/scripts/run_windowed_baselines.py
python proposal/thesis/scripts/run_windowed_calibration_baselines.py --calibration-mode audio_only
```
