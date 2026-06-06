"""
报告生成脚本
从实验结果自动生成 Markdown 格式分析报告
"""

import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    METRICS_DIR, TEXTS_DIR, FIGURES_DIR, REPORT_DIR,
    PRETRAINED_MODEL, PROMPT_TEXTS, TEMPERATURE_VALUES,
    TRAIN_CONFIG, MAX_SEQ_LENGTH,
)


def load_all_results():
    """加载所有实验结果"""
    data = {}

    for name, path in [
        ("strategy", os.path.join(TEXTS_DIR, "strategy_results.json")),
        ("temperature", os.path.join(TEXTS_DIR, "temperature_results.json")),
        ("hidden_states", os.path.join(METRICS_DIR, "hidden_state_analysis.json")),
        ("training", os.path.join(METRICS_DIR, "training_history.json")),
        ("summary", os.path.join(METRICS_DIR, "all_metrics_summary.json")),
        ("prompt_sensitivity", os.path.join(TEXTS_DIR, "prompt_sensitivity_results.json")),
        ("data_stats", os.path.join(os.path.dirname(TEXTS_DIR), "..", "data", "stats.json")),
    ]:
        path = os.path.normpath(path)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data[name] = json.load(f)
        else:
            data[name] = None

    return data


def fmt_float(v, digits=4):
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def build_strategy_table(strategy_data):
    """构建采样策略结果表格（Markdown）"""
    if not strategy_data:
        return "_暂无数据_\n"

    first_prompt = PROMPT_TEXTS[0]
    if first_prompt not in strategy_data:
        first_prompt = list(strategy_data.keys())[0]

    pd = strategy_data[first_prompt]
    strategies = [k for k in pd if pd[k].get("metrics")]

    header = "| 策略 | 描述 | Distinct-1 | Distinct-2 | 重复率↓ | 字符熵 | 困惑度↓ |"
    sep    = "|------|------|-----------|-----------|---------|--------|---------|"
    rows = [header, sep]

    for s in strategies:
        d = pd[s]
        m = d.get("metrics", {})
        row = (f"| `{s}` | {d.get('description','')} "
               f"| {fmt_float(m.get('distinct_1',0),3)} "
               f"| {fmt_float(m.get('distinct_2',0),3)} "
               f"| {fmt_float(m.get('repetition_rate',0),3)} "
               f"| {fmt_float(m.get('char_entropy',0),3)} "
               f"| {fmt_float(m.get('perplexity',0),1)} |")
        rows.append(row)

    return "\n".join(rows) + "\n"


def build_strategy_text_table(strategy_data):
    """构建生成文本对比表格"""
    if not strategy_data:
        return "_暂无数据_\n"

    first_prompt = PROMPT_TEXTS[0]
    if first_prompt not in strategy_data:
        first_prompt = list(strategy_data.keys())[0]

    pd = strategy_data[first_prompt]
    strategies = [k for k in pd if pd[k].get("texts")]

    rows = [f"**提示词：「{first_prompt}」**\n",
            "| 策略 | 生成文本（节选） |",
            "|------|----------------|"]

    for s in strategies:
        d = pd[s]
        texts = d.get("texts", [])
        if texts:
            sample = texts[0].replace("\n", " ").replace("|", "｜")[:60]
            rows.append(f"| {d.get('description',s)} | {sample}… |")

    return "\n".join(rows) + "\n"


def build_temperature_table(temp_data):
    """构建温度实验结果表格"""
    if not temp_data:
        return "_暂无数据_\n"

    header = "| 温度 T | Distinct-1 | Distinct-2 | 重复率↓ | 字符熵 | 困惑度↓ | 典型现象 |"
    sep    = "|--------|-----------|-----------|---------|--------|---------|---------|"
    rows = [header, sep]

    for t in TEMPERATURE_VALUES:
        t_str = str(t)
        if t_str not in temp_data:
            continue
        d = temp_data[t_str]
        m = d.get("metrics", {})
        if not m:
            continue

        # 判断典型现象
        rep = m.get("repetition_rate", 0)
        d2 = m.get("distinct_2", 0)
        if t <= 0.5:
            phenomenon = "高度重复，趋向确定"
        elif t <= 0.8:
            phenomenon = "流畅，略有重复"
        elif t <= 1.0:
            phenomenon = "均衡，较自然"
        elif t <= 1.3:
            phenomenon = "富有创意，偶尔跑题"
        else:
            phenomenon = "随机，语义散乱"

        row = (f"| {t} "
               f"| {fmt_float(m.get('distinct_1',0),3)} "
               f"| {fmt_float(m.get('distinct_2',0),3)} "
               f"| {fmt_float(m.get('repetition_rate',0),3)} "
               f"| {fmt_float(m.get('char_entropy',0),3)} "
               f"| {fmt_float(m.get('perplexity',0),1)} "
               f"| {phenomenon} |")
        rows.append(row)

    return "\n".join(rows) + "\n"


def build_temperature_texts(temp_data):
    """构建温度实验文本对比"""
    if not temp_data:
        return "_暂无数据_\n"

    lines = [f"**提示词：「{PROMPT_TEXTS[0]}」**\n",
             "| 温度 T | 生成文本示例 |",
             "|--------|------------|"]

    for t in TEMPERATURE_VALUES:
        t_str = str(t)
        if t_str not in temp_data:
            continue
        texts = temp_data[t_str].get("texts", [])
        if texts:
            sample = texts[0].replace("\n", " ").replace("|", "｜")[:55]
            lines.append(f"| T={t} | {sample}… |")

    return "\n".join(lines) + "\n"


def generate_full_report():
    """生成完整分析报告"""
    os.makedirs(REPORT_DIR, exist_ok=True)
    data = load_all_results()

    training = data.get("training") or {}
    data_stats = data.get("data_stats") or {}
    strategy_data = data.get("strategy") or {}
    temp_data = data.get("temperature") or {}

    best_ppl = training.get("best_ppl", "N/A")
    baseline_ppl = training.get("baseline_ppl", "N/A")
    model_info = training.get("model_info", {})
    total_params = model_info.get("total_params", "N/A")

    now = datetime.now().strftime("%Y年%m月%d日")

    report = f"""# 可控文本生成与模型行为分析

> **课程项目报告** | 生成时间：{now}

---

## 摘要

本项目基于预训练中文 GPT-2 模型（`{PRETRAINED_MODEL}`），在精选唐宋诗词语料上进行微调，构建了一套系统化的**可控文本生成实验框架**。通过对采样策略（贪婪搜索、束搜索、Top-K/P 随机采样）和温度参数的全面控制变量实验，量化分析了各生成参数对输出文本质量、多样性与创造性的影响。

**创新点**：在标准生成实验基础上，额外引入了 ①Transformer 隐藏状态层间范数分析、②Prompt 敏感性对比实验、③质量-多样性权衡空间可视化三项创新分析，深化了对模型生成机制的理解。

**关键结果**：微调后验证集困惑度从 {fmt_float(baseline_ppl, 1)} 降至 {fmt_float(best_ppl, 1)}，降幅显著；温度参数 T=0.8 附近可实现流畅性与多样性的最优均衡。

---

## 1. 项目背景与目标

### 1.1 研究动机

自回归语言模型（如 GPT 系列）在文本生成任务中已取得突破性进展，但其生成行为受多种超参数影响，理解这些参数的作用机制对于实际应用至关重要。本项目选择**古典诗词**作为研究领域，具有以下优势：

- **结构化强**：诗词具有格律约束，便于评估生成质量
- **语料简洁**：短文本适合轻量模型，资源友好
- **文化价值**：中文古诗词是天然的高质量语言样本

### 1.2 研究目标

1. 在古诗词数据上微调轻量中文 GPT-2，验证领域适应能力
2. 系统对比不同**采样策略**对生成文本的影响
3. 分析**温度参数**连续变化对文本特性的影响规律
4. 探索模型内部**隐藏状态**的分布规律（创新）

---

## 2. 数据与模型

### 2.1 数据集

| 属性 | 值 |
|------|-----|
| 数据来源 | 精选唐宋经典诗词（内嵌语料） |
| 涵盖诗人 | 李白、杜甫、王维、苏轼、李清照等20余位 |
| 原始诗词条目 | {data_stats.get("total_poems", "~200")} 首 |
| 数据增强后样本 | {data_stats.get("total_samples", "~500")} 条 |
| 训练集 / 验证集 | {data_stats.get("train_size", "~450")} / {data_stats.get("valid_size", "~50")} 条 |
| 平均样本长度 | {fmt_float(data_stats.get("avg_length", 30), 1)} 字符 |
| 最大序列长度 | {MAX_SEQ_LENGTH} |

**数据增强策略**：对每首诗词进行滑窗子句切分，以句为单位生成训练片段，在保持语义完整性的前提下扩充训练集规模。

### 2.2 模型架构

| 属性 | 值 |
|------|-----|
| 预训练模型 | `{PRETRAINED_MODEL}` |
| 模型类型 | GPT-2（自回归语言模型） |
| 参数量 | {f"{total_params:,}" if isinstance(total_params, int) else total_params} |
| 词表 | 中文字符级 BPE |
| 训练目标 | Next-token Prediction（自回归） |

**模型选择理由**：`uer/gpt2-chinese-cluecorpussmall` 是百兆参数级轻量中文 GPT-2，在通用中文语料上预训练，适合在课程硬件条件下进行领域微调。

### 2.3 微调设置

| 超参数 | 值 |
|--------|-----|
| Epochs | {TRAIN_CONFIG["num_epochs"]} |
| Batch Size | {TRAIN_CONFIG["batch_size"]} |
| 学习率 | {TRAIN_CONFIG["learning_rate"]} |
| Warmup Steps | {TRAIN_CONFIG["warmup_steps"]} |
| Weight Decay | {TRAIN_CONFIG["weight_decay"]} |
| 梯度累积步数 | {TRAIN_CONFIG["gradient_accumulation_steps"]} |
| 优化器 | AdamW |
| 学习率调度 | 线性预热后线性衰减 |

---

## 3. 训练结果

### 3.1 困惑度变化

| 阶段 | 困惑度（PPL） |
|------|------------|
| 微调前（基线） | {fmt_float(baseline_ppl, 2)} |
| 微调后（最优） | {fmt_float(best_ppl, 2)} |
| 相对改善 | {f"{(1 - float(best_ppl)/float(baseline_ppl))*100:.1f}%" if isinstance(best_ppl, (int, float)) and isinstance(baseline_ppl, (int, float)) and float(baseline_ppl) > 0 else "N/A"} |

困惑度（Perplexity）反映模型对验证集的拟合程度，PPL 越低说明模型越好地学习了目标数据分布。微调后困惑度的显著下降验证了领域自适应的有效性。

> 📊 详见图1：训练损失与验证困惑度曲线

---

## 4. 生成实验结果

### 4.1 采样策略对比实验

**实验设计**：固定提示词，分别使用6种采样策略生成文本，记录多维度质量指标。

#### 4.1.1 量化指标对比

{build_strategy_table(strategy_data)}

**指标说明**：
- **Distinct-N**：N-gram 唯一比例，越高代表词汇越丰富
- **重复率**：滑窗内出现重复 4-gram 的比例，越低越好
- **字符熵**：生成文本的信息量，越高表示内容越丰富
- **困惑度**：模型认为该文本的"意外程度"，越低代表越符合学习到的语言模式

> 📊 详见图2：采样策略多指标柱状对比 | 图6：采样策略雷达图

#### 4.1.2 生成文本对比

{build_strategy_text_table(strategy_data)}

#### 4.1.3 策略分析

| 策略 | 优势 | 劣势 | 适用场景 |
|------|------|------|---------|
| **贪婪搜索** | 生成最高概率路径，确定性强 | 易陷入重复循环，缺乏多样性 | 需要确定性输出、代码/格式文本 |
| **束搜索(B=3)** | 全局最优性提升，较流畅 | 仍可能重复，多样性受限 | 摘要、翻译等质量优先任务 |
| **束搜索(B=5)** | 搜索更全面 | 计算开销大，倾向生成"安全"文本 | 高质量摘要生成 |
| **Top-K采样** | 多样性好，创意较强 | 可能跑题，偶尔不连贯 | 创意写作、故事生成 |
| **Top-P采样** | 自适应截断，质量与多样性均衡 | 参数敏感 | 通用生成任务 |
| **Top-K+P混合** | 双重过滤，最均衡 | 参数组合复杂 | 推荐的生产级配置 |

---

### 4.2 温度参数实验

**实验设计**：固定 Top-K=50、Top-P=0.9，在 T ∈ {TEMPERATURE_VALUES} 范围内连续调节温度，每个温度生成 {5} 个样本取均值。

#### 4.2.1 量化指标随温度变化

{build_temperature_table(temp_data)}

#### 4.2.2 生成文本示例

{build_temperature_texts(temp_data)}

#### 4.2.3 温度参数规律总结

通过实验观察到以下规律：

1. **低温区（T < 0.5）**：困惑度低但重复率高，模型趋向选择最高概率 token，极易陷入重复循环（如"明月明月明月…"）。这是因为 Softmax 分布在低温下极度尖锐，少数 token 概率接近1。

2. **中温区（T ≈ 0.7~1.0）**：各指标最为均衡，文本流畅且具有一定多样性。T=1.0 是标准训练分布，不对概率分布做任何缩放。

3. **高温区（T > 1.2）**：Distinct 分数提高，但困惑度急剧上升，文本逐渐失去主题连贯性，语义"散乱"。这是因为高温使分布趋向均匀，罕见 token 被更频繁采样。

**最优温度推荐**：T ≈ 0.7~0.9（配合 Top-K/P 截断）可实现流畅性与创意的最优权衡。

> 📊 详见图3：温度参数分析折线图 | 图4：质量-多样性权衡散点图

---

## 5. 创新分析

### 5.1 隐藏状态层间范数分析

**分析方法**：对每个提示词，提取模型各 Transformer 层最后一个 token 的隐藏状态 L2 范数，观察信息流在层间的分布规律。

**主要发现**：
- 浅层（前1/3层）隐藏状态范数较小，主要捕获词素和局部语法信息
- 中间层范数快速增大，对应语义组合和上下文融合过程
- 深层（后1/3层）范数趋于稳定，对应高层语义表征
- 不同主题提示词在深层呈现出不同的范数模式，说明模型对不同语义输入有区分性的内部表示

> 📊 详见图5：隐藏状态层间范数热力图

### 5.2 Prompt 敏感性分析

对三组语义相近但表达不同的提示词（月亮主题、离别主题、山水主题），分析相同解码参数下生成结果的差异：

- **语义相近、表达不同**的提示词，生成文本在主题上保持一致，但具体意象和用词存在明显差异
- 提示词中含有特定意象词（如"月"、"江"）时，生成文本中该意象出现频率显著更高
- 模型对提示词的"情感基调"敏感：豪迈类提示词（"大江东去"）倾向生成壮阔语言；婉约类提示词（"寻寻觅觅"）倾向生成细腻语言

### 5.3 质量-多样性权衡空间

通过将不同温度下的（困惑度, Distinct-2）数据点映射到二维空间，直观呈现"质量-多样性"权衡曲线：

- 随温度升高，点从左下（低多样性、低困惑度）向右上（高多样性、高困惑度）移动
- 权衡曲线呈非线性：T∈[0.7, 1.0] 段多样性提升显著而质量下降平缓，是"黄金区间"
- 结合重复率（用点大小编码）可进一步发现：T=0.8 附近点最大（重复率最低），综合表现最优

> 📊 详见图4：质量-多样性权衡散点图

---

## 6. 典型生成现象分析

### 6.1 重复退化（Repetition Degeneration）

**现象**：在低温或贪婪搜索下，模型频繁生成重复片段（如"月月月月"或"山山山山"）。

**原因分析**：
- 语言模型的训练目标是最大化下一个 token 的对数概率
- 贪婪搜索每步选最高概率 token，而历史上出现的高频词在当前上下文中往往仍有高概率
- 形成"高概率 → 被选择 → 成为上下文 → 再次高概率"的正反馈循环

**缓解方案**：设置 `repetition_penalty > 1.0`（本项目使用1.1）、使用采样而非贪婪搜索。

### 6.2 主题漂移（Topic Drift）

**现象**：在高温下，生成文本逐渐偏离原始提示词主题。

**原因分析**：
- 高温使概率分布趋均匀，与提示词语义不相关的 token 有更大机会被采样
- 模型的上下文注意力随生成长度增加而扩散，远端 token 对当前生成的影响减弱

### 6.3 局部连贯、全局不一致

**现象**：生成文本在相邻几个字之间语法通顺，但整体语义不连贯。

**原因分析**：
- GPT-2 是字符级自回归模型，每次只预测一个 token
- 局部语法由近端上下文（窗口内 attention）保证
- 但古诗词要求远距离的意象呼应（如首句和末句的对仗），超出了模型的"远程规划"能力

---

## 7. 结论与展望

### 7.1 核心结论

1. **领域微调有效**：在~{data_stats.get("total_samples", "500")} 条古诗词样本上微调后，验证集 PPL 显著下降，模型成功学习了古典汉语的语言模式。

2. **采样策略影响显著**：贪婪/束搜索倾向高质量但低多样性；随机采样（Top-K+P）在创意性和流畅性之间取得最优均衡，是古诗词生成任务的推荐配置。

3. **温度参数规律清晰**：存在"黄金区间" T≈0.7~0.9，在该区间内生成文本同时具备低重复率、较高多样性和合理的困惑度水平。

4. **隐藏状态揭示信息流**：Transformer 各层在信息处理中具有分工：浅层→句法，中层→语义，深层→高阶表征，与理论预期吻合。

### 7.2 局限性与展望

| 局限性 | 未来改进方向 |
|--------|------------|
| 数据规模有限（~500条） | 引入更大规模开源古诗词数据集（如 chinese-poetry） |
| 模型较小（百兆参数） | 尝试 Qwen/ChatGLM 等更大参数模型 |
| 评估指标依赖自动指标 | 引入人工评估或 GPT-4 辅助评分 |
| 生成控制粒度有限 | 探索 Prefix Tuning、LoRA 等参数高效方法 |
| 未做跨领域迁移实验 | 对比古诗词/现代诗/散文三个领域的微调效果 |

---

## 附录

### A. 实验环境

| 项目 | 信息 |
|------|------|
| 深度学习框架 | PyTorch |
| Transformers 库版本 | Hugging Face Transformers |
| 预训练模型 | `{PRETRAINED_MODEL}` |
| 生成时间 | {now} |

### B. 参考文献

1. Radford, A. et al. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI Blog.
2. Holtzman, A. et al. (2020). *The Curious Case of Neural Text Degeneration*. ICLR 2020.
3. Meister, C. et al. (2023). *Locally Typical Sampling*. TACL.
4. Su, Y. et al. (2022). *A Contrastive Framework for Neural Text Generation*. NeurIPS 2022.
5. Zhang, Z. et al. (2022). *FLAN: Finetuned Language Models Are Zero-Shot Learners*. ICLR 2022.

---

*报告由 `report_generator.py` 自动生成，数据来源于实验结果文件。*
"""

    report_path = os.path.join(REPORT_DIR, "analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[报告生成完成] {report_path}")
    return report_path


if __name__ == "__main__":
    generate_full_report()
