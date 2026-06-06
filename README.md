# LSR-SIR · 可控文本生成与模型行为分析

基于 GPT-2 中文轻量模型（`uer/gpt2-chinese-cluecorpussmall`）在唐宋古典诗词上的微调实验，系统对比采样策略与温度参数对生成质量的影响，并提供 Web 交互演示。

## 效果预览

### Web 交互演示

| 欢迎界面 | 对话生成 |
|:---:|:---:|
| ![欢迎界面](docs/screenshots/demo_welcome.png) | ![对话生成](docs/screenshots/demo_generation.png) |

启动方式：

```bash
bash start_demo.sh
# 浏览器访问 http://localhost:7860
```

### 实验结果图表

| 训练曲线 | 采样策略对比 |
|:---:|:---:|
| ![训练历史](results/figures/01_training_history.png) | ![策略对比](results/figures/02_strategy_comparison.png) |

| 温度分析 | 质量-多样性权衡 |
|:---:|:---:|
| ![温度分析](results/figures/03_temperature_analysis.png) | ![权衡散点图](results/figures/04_temperature_tradeoff.png) |

| 隐藏状态分析 | 综合评分热力图 |
|:---:|:---:|
| ![隐藏状态](results/figures/05_hidden_state_analysis.png) | ![热力图](results/figures/07_comprehensive_heatmap.png) |

## 核心功能

| 模块 | 说明 |
|------|------|
| 数据准备 | 198 首唐宋诗词，滑窗增强至 203 条样本 |
| 模型微调 | 全参数微调，验证集 PPL 57.89 → 21.77（↓62.4%） |
| 生成实验 | 6 种采样策略 × 7 个温度值，五维度评估 |
| 可视化 | 自动生成 7 张实验图表 |
| Web 演示 | 对话式古诗词续写，实时调参 |

## 目录结构

```
├── src/                  # 核心脚本
├── web/                  # Web 前端页面
├── data/                 # 训练/验证数据
├── results/
│   ├── figures/          # 实验图表 (PNG)
│   ├── metrics/          # 量化指标 (JSON)
│   └── texts/            # 生成文本 (JSON)
├── docs/screenshots/     # 演示截图
├── start_demo.sh         # 启动 Web 演示
└── doc/require.md        # 项目需求说明
```

> 微调模型权重（约 390MB）未纳入仓库，请本地训练后生成至 `models/gpt2_chinese_poetry/`。

## 快速开始

### 环境

- Python 3.9+
- PyTorch >= 2.6
- transformers >= 4.50
- flask, matplotlib, seaborn

```bash
pip install torch transformers flask flask-cors matplotlib seaborn numpy pandas
```

### 完整实验流程

```bash
# 一键运行（数据准备 → 训练 → 实验 → 可视化）
TOKENIZERS_PARALLELISM=false python src/run_experiment.py

# 跳过训练（需已有 models/gpt2_chinese_poetry/）
python src/run_experiment.py --skip-train
```

### 分步运行

```bash
python src/data_preparation.py
python src/model_training.py
TOKENIZERS_PARALLELISM=false python src/generation_analysis.py
python src/visualization.py
```

## 关键实验结论

**微调效果**：验证集 PPL 从 57.89 降至 21.77，改善 62.4%。

**推荐生成配置**：Top-K+P 混合采样，温度 T ≈ 0.9~1.0。

| 策略 | Distinct-2 | 重复率 | 特点 |
|------|-----------|--------|------|
| Top-K+P | 0.805 | 0.052 | 综合最优 |
| 贪婪搜索 | 0.703 | 0.016 | PPL 最低，多样性不足 |
| 束搜索(B=5) | 0.229 | 0.767 | 严重重复退化 |

## License

MIT
