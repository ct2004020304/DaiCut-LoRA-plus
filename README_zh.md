# DaiCut-LoRA++ 代码仓库

本仓库提供论文中主要算法与实验流程的可复现实现，包括：

- DaiPC-300+ 数据筛选与 V2_clean 数据集构建
- Stable Diffusion 1.5 LoRA 训练与候选图像生成
- 剪纸结构指标提取
- 固定权重 DaiCut-Score（DCS）
- Adaptive DaiCut-Score（ADCS）网格搜索权重学习
- DCS-GS / ADCS-GS 候选图像排序与选择
- 人工评价数据清洗、聚合、配对检验与相关性分析
- 消融实验、留一验证和论文结果复现

## 1. 安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e .
```

LoRA 训练与生成需要额外依赖：

```bash
pip install -e ".[training]"
```

## 2. 计算结构指标与固定 DaiCut-Score

```bash
python scripts/compute_metrics.py \
  --input-dir path/to/candidate_images \
  --output outputs/metrics_with_dcs.csv
```

固定 DCS 使用以下六个归一化分量：

```text
DCS = 0.15 SF + 0.15 SB + 0.15 SE + 0.10 SK + 0.20 SC + 0.25 SS
```

默认归一化参数位于 `configs/default.yaml`，与论文实验数据的计算规则一致。

## 3. 学习 ADCS 权重

输入 CSV 至少应包含：

```text
foreground_score, background_score, edge_score,
skeleton_score, connectivity_score, symmetry_score,
average_score
```

执行：

```bash
python scripts/learn_adcs.py \
  --input-csv data/paper_results/adcs_image_level_data.csv \
  --target average_score \
  --step 0.05 \
  --output-dir outputs/adcs \
  --loocv
```

算法在非负、和为 1 的单纯形网格上搜索权重：

```text
w* = argmax Corr(Xw, y)
subject to w_j >= 0 and sum(w_j) = 1
```

支持 Pearson 和 Spearman 两种优化目标。

## 4. 候选选择（DCS-GS / ADCS-GS）

固定权重选择：

```bash
python scripts/select_candidates.py \
  --input-csv outputs/metrics_with_dcs.csv \
  --group-column theme \
  --top-k 1 \
  --output-dir outputs/dcs_gs
```

使用 ADCS 权重选择：

```bash
python scripts/select_candidates.py \
  --input-csv outputs/metrics_with_dcs.csv \
  --group-column theme \
  --weights-json outputs/adcs/adcs_pearson_weights.json \
  --top-k 1 \
  --output-dir outputs/adcs_gs
```

## 5. 构建 V2_clean 数据集

```bash
python scripts/prepare_v2_dataset.py \
  --source-dir path/to/clean_images \
  --review-csv path/to/manual_review.csv \
  --output-dir path/to/v2_clean
```

原始目录不会被修改，程序只复制人工标记为 `yes/selected/通过` 的图像。

## 6. LoRA 训练

训练目录中的图像可以配同名 `.txt` caption：

```text
train/
├── image_001.png
├── image_001.txt
├── image_002.png
└── image_002.txt
```

执行：

```bash
accelerate config
accelerate launch scripts/train_lora.py \
  --pretrained-model runwayml/stable-diffusion-v1-5 \
  --train-dir path/to/v2_clean \
  --output-dir outputs/DaiPC_LoRA_v2_clean \
  --resolution 512 \
  --rank 16 \
  --learning-rate 1e-4 \
  --max-train-steps 3000
```

训练参数必须根据论文最终实验记录调整。不要把模型权重直接提交到 GitHub；`.gitignore` 已忽略 `*.safetensors`。

## 7. 生成候选池

先创建 `prompts.json`：

```json
{
  "building": "Dai paper-cut style traditional Dai building, red paper cutting, white background",
  "elephant": "Dai paper-cut style elephant, red paper cutting, white background"
}
```

然后运行：

```bash
python scripts/generate_candidates.py \
  --lora-path outputs/DaiPC_LoRA_v2_clean \
  --prompts-json prompts.json \
  --output-dir outputs/candidates \
  --candidates-per-theme 16 \
  --lora-scale 0.8
```

## 8. 人工评价分析

公开仓库前必须移除 IP 哈希、User-Agent、自由文本备注等字段：

```bash
python scripts/analyze_human_evaluation.py \
  --submissions path/to/human_evaluation.csv \
  --mapping path/to/private_method_key.csv \
  --image-level data/paper_results/adcs_image_level_data.csv \
  --output-dir outputs/human_evaluation
```

只提交程序生成的匿名化或聚合结果，不要提交原始网站日志。

## 9. 复现论文中的 ADCS 数值

```bash
python scripts/reproduce_paper_results.py
```

预期近似输出：

```text
Fixed DCS Pearson     0.4228
Fixed DCS Spearman    0.3993
ADCS-Pearson Pearson  0.5963
ADCS-Spearman         0.6620
```

## 10. 测试

```bash
pip install -e ".[dev]"
pytest -q
```

## 11. 公开仓库前检查

- 不提交未经授权的傣族剪纸原始图像。
- 不提交评分人的 IP 哈希、设备信息、联系方式或自由文本备注。
- 不提交 `.safetensors`、checkpoint 和基础模型。
- 将 `CITATION.cff` 中的作者和 GitHub 地址替换为真实信息。
- 根据论文最终版本更新训练参数和引用信息。

## 12. 研究边界

ADCS 权重来自有限人工评价样本。仓库额外提供留一验证功能，用于评估权重在未参与拟合图像上的稳定性。论文中应区分“校准集相关性”与“独立验证性能”，避免过度表述。
