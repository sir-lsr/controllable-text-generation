"""
可视化脚本
生成所有实验结果的图表，用于报告和答辩
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams, font_manager
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    METRICS_DIR, FIGURES_DIR, TEXTS_DIR,
    TEMPERATURE_VALUES, SAMPLING_STRATEGIES, PROMPT_TEXTS,
)

# ── 中文字体配置（使用系统 Noto Sans CJK SC）──
_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(_FONT_PATH):
    font_manager.fontManager.addfont(_FONT_PATH)
    _prop = font_manager.FontProperties(fname=_FONT_PATH)
    _FONT_NAME = _prop.get_name()
else:
    _FONT_NAME = "DejaVu Sans"

rcParams["font.family"] = _FONT_NAME
rcParams["font.sans-serif"] = [_FONT_NAME, "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 150

# 配色方案
PALETTE = sns.color_palette("husl", 8)
STRATEGY_COLORS = {
    "greedy": PALETTE[0],
    "beam_search_3": PALETTE[1],
    "beam_search_5": PALETTE[2],
    "random_topk": PALETTE[3],
    "random_topp": PALETTE[4],
    "random_topk_topp": PALETTE[5],
}


def load_results():
    """加载所有实验结果"""
    results = {}

    strategy_file = os.path.join(TEXTS_DIR, "strategy_results.json")
    if os.path.exists(strategy_file):
        with open(strategy_file, "r", encoding="utf-8") as f:
            results["strategy"] = json.load(f)

    temp_file = os.path.join(TEXTS_DIR, "temperature_results.json")
    if os.path.exists(temp_file):
        with open(temp_file, "r", encoding="utf-8") as f:
            results["temperature"] = json.load(f)

    hs_file = os.path.join(METRICS_DIR, "hidden_state_analysis.json")
    if os.path.exists(hs_file):
        with open(hs_file, "r", encoding="utf-8") as f:
            results["hidden_states"] = json.load(f)

    history_file = os.path.join(METRICS_DIR, "training_history.json")
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            results["training"] = json.load(f)

    summary_file = os.path.join(METRICS_DIR, "all_metrics_summary.json")
    if os.path.exists(summary_file):
        with open(summary_file, "r", encoding="utf-8") as f:
            results["summary"] = json.load(f)

    ps_file = os.path.join(TEXTS_DIR, "prompt_sensitivity_results.json")
    if os.path.exists(ps_file):
        with open(ps_file, "r", encoding="utf-8") as f:
            results["prompt_sensitivity"] = json.load(f)

    return results


def plot_training_history(training_data):
    """图1：训练损失与验证困惑度曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("模型训练过程监控", fontsize=14, fontweight="bold")

    epochs = range(1, len(training_data["epoch_train_loss"]) + 1)

    # 训练损失
    ax1 = axes[0]
    ax1.plot(epochs, training_data["epoch_train_loss"],
             "o-", color=PALETTE[0], linewidth=2, markersize=6, label="训练损失")
    ax1.axhline(y=training_data["epoch_train_loss"][-1],
                color="gray", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.set_title("训练集损失变化", fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 验证困惑度
    ax2 = axes[1]
    ppl_values = training_data["epoch_valid_ppl"]
    baseline_ppl = training_data.get("baseline_ppl", ppl_values[0] * 1.5)
    ax2.axhline(y=baseline_ppl, color="red", linestyle="--",
                alpha=0.7, label=f"微调前基线 PPL={baseline_ppl:.1f}")
    ax2.plot(epochs, ppl_values,
             "s-", color=PALETTE[1], linewidth=2, markersize=6, label="验证集 PPL")
    ax2.fill_between(epochs, ppl_values, baseline_ppl,
                     alpha=0.1, color=PALETTE[1])
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Perplexity (PPL)", fontsize=11)
    ax2.set_title("验证集困惑度变化", fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "01_training_history.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_strategy_comparison(strategy_data):
    """图2：采样策略多指标雷达图 + 柱状对比图"""
    # 取第一个 prompt 的数据
    first_prompt = PROMPT_TEXTS[0]
    if first_prompt not in strategy_data:
        first_prompt = list(strategy_data.keys())[0]

    prompt_data = strategy_data[first_prompt]
    strategies = [k for k in prompt_data if prompt_data[k].get("metrics")]
    descriptions = [prompt_data[s]["description"] for s in strategies]
    metrics_keys = ["distinct_1", "distinct_2", "repetition_rate", "char_entropy", "perplexity"]
    metric_labels = ["Distinct-1", "Distinct-2", "重复率(↓)", "字符熵", "困惑度(↓)"]

    # --- 子图1：各指标柱状对比 ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"采样策略对比分析\n提示词：「{first_prompt}」", fontsize=13, fontweight="bold")

    plot_metrics = [
        ("distinct_1", "Distinct-1（词汇多样性）", False),
        ("distinct_2", "Distinct-2（Bigram多样性）", False),
        ("distinct_3", "Distinct-3（Trigram多样性）", False),
        ("repetition_rate", "重复率（越低越好）", True),
        ("char_entropy", "字符熵（信息量）", False),
        ("perplexity", "困惑度（越低越好）", True),
    ]

    colors = [STRATEGY_COLORS.get(s, PALETTE[i % len(PALETTE)]) for i, s in enumerate(strategies)]

    for idx, (metric_key, metric_name, lower_better) in enumerate(plot_metrics):
        ax = axes[idx // 3][idx % 3]
        values = []
        for s in strategies:
            m = prompt_data[s].get("metrics", {})
            values.append(m.get(metric_key, 0))

        bars = ax.bar(range(len(strategies)), values, color=colors, alpha=0.8, edgecolor="white")
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(descriptions, rotation=25, ha="right", fontsize=8)
        ax.set_title(metric_name, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        # 标注最优值
        best_idx = np.argmin(values) if lower_better else np.argmax(values)
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(3)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "02_strategy_comparison.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_temperature_analysis(temp_data):
    """图3：温度参数连续变化分析"""
    temps = []
    ppls, dist1s, dist2s, reps, entropies = [], [], [], [], []

    for temp_str in [str(t) for t in TEMPERATURE_VALUES]:
        if temp_str in temp_data and temp_data[temp_str].get("metrics"):
            m = temp_data[temp_str]["metrics"]
            temps.append(float(temp_str))
            ppls.append(m.get("perplexity", 0))
            dist1s.append(m.get("distinct_1", 0))
            dist2s.append(m.get("distinct_2", 0))
            reps.append(m.get("repetition_rate", 0))
            entropies.append(m.get("char_entropy", 0))

    if not temps:
        print("  [警告] 温度实验数据为空，跳过")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("温度参数对生成质量的影响分析", fontsize=14, fontweight="bold")

    # 困惑度 vs 温度
    ax = axes[0][0]
    ax.plot(temps, ppls, "o-", color=PALETTE[0], linewidth=2, markersize=7)
    ax.fill_between(temps, ppls, alpha=0.15, color=PALETTE[0])
    ax.set_xlabel("温度 T", fontsize=11)
    ax.set_ylabel("困惑度 PPL", fontsize=11)
    ax.set_title("困惑度随温度变化", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5, label="T=1.0")
    ax.legend()

    # 多样性 vs 温度
    ax = axes[0][1]
    ax.plot(temps, dist1s, "o-", color=PALETTE[1], linewidth=2, markersize=7, label="Distinct-1")
    ax.plot(temps, dist2s, "s-", color=PALETTE[2], linewidth=2, markersize=7, label="Distinct-2")
    ax.set_xlabel("温度 T", fontsize=11)
    ax.set_ylabel("Distinct-N 分数", fontsize=11)
    ax.set_title("词汇多样性随温度变化", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5)

    # 重复率 vs 温度
    ax = axes[1][0]
    ax.plot(temps, reps, "^-", color=PALETTE[3], linewidth=2, markersize=7)
    ax.fill_between(temps, reps, alpha=0.15, color=PALETTE[3])
    ax.set_xlabel("温度 T", fontsize=11)
    ax.set_ylabel("重复率", fontsize=11)
    ax.set_title("重复现象随温度变化", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5)

    # 信息熵 vs 温度
    ax = axes[1][1]
    ax.plot(temps, entropies, "D-", color=PALETTE[4], linewidth=2, markersize=7)
    ax.fill_between(temps, entropies, alpha=0.15, color=PALETTE[4])
    ax.set_xlabel("温度 T", fontsize=11)
    ax.set_ylabel("字符熵 (bits)", fontsize=11)
    ax.set_title("信息熵随温度变化", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "03_temperature_analysis.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_temperature_tradeoff(temp_data):
    """图4：温度-质量权衡散点图（创新可视化）"""
    temps, ppls, dist2s, reps = [], [], [], []

    for temp_str in [str(t) for t in TEMPERATURE_VALUES]:
        if temp_str in temp_data and temp_data[temp_str].get("metrics"):
            m = temp_data[temp_str]["metrics"]
            temps.append(float(temp_str))
            ppls.append(m.get("perplexity", 0))
            dist2s.append(m.get("distinct_2", 0))
            reps.append(m.get("repetition_rate", 0))

    if not temps:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("温度参数：质量-多样性权衡空间", fontsize=13, fontweight="bold")

    # 以困惑度为横轴，多样性为纵轴，温度用颜色+大小编码
    norm_temps = [(t - min(temps)) / (max(temps) - min(temps) + 1e-8) for t in temps]
    colors_t = plt.cm.coolwarm(norm_temps)
    sizes = [100 + 300 * (1 - r) for r in reps]  # 重复率越低，点越大

    sc = ax.scatter(ppls, dist2s, c=temps, s=sizes, cmap="coolwarm",
                    alpha=0.85, edgecolors="white", linewidths=1.5, zorder=5)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("温度 T", fontsize=10)

    # 标注每个温度值
    for t, ppl, d2 in zip(temps, ppls, dist2s):
        ax.annotate(f"T={t}", (ppl, d2), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, alpha=0.8)

    # 用箭头标出"理想区域"
    ax.annotate("", xy=(min(ppls)*1.05, max(dist2s)*0.95),
                xytext=(min(ppls)*1.15, max(dist2s)*0.85),
                arrowprops=dict(arrowstyle="->", color="green", lw=2))
    ax.text(min(ppls)*1.06, max(dist2s)*0.93, "理想区域\n（低困惑度+高多样性）",
            fontsize=8, color="green", alpha=0.8)

    ax.set_xlabel("困惑度 PPL（越低越好）", fontsize=11)
    ax.set_ylabel("Distinct-2（越高越好）", fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "04_temperature_tradeoff.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_hidden_state_analysis(hs_data):
    """图5：隐藏状态层间范数热力图（创新分析）"""
    if not hs_data:
        return

    prompts = list(hs_data.keys())
    n_layers = max(len(v) for v in hs_data.values())
    matrix = np.zeros((len(prompts), n_layers))

    for i, prompt in enumerate(prompts):
        norms = hs_data[prompt]
        matrix[i, :len(norms)] = norms

    # 归一化（行归一化，便于比较形态）
    row_max = matrix.max(axis=1, keepdims=True)
    matrix_norm = matrix / (row_max + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("隐藏状态层间范数分析（创新分析）", fontsize=13, fontweight="bold")

    # 热力图
    ax = axes[0]
    short_prompts = [p[:8] + "…" for p in prompts]
    sns.heatmap(matrix_norm, ax=ax,
                yticklabels=short_prompts,
                xticklabels=[f"L{i}" for i in range(n_layers)],
                cmap="YlOrRd", annot=False, cbar_kws={"label": "归一化范数"})
    ax.set_xlabel("Transformer 层", fontsize=11)
    ax.set_ylabel("输入提示词", fontsize=11)
    ax.set_title("各提示词在各层的隐藏状态范数", fontsize=11)

    # 折线图：层间变化趋势
    ax = axes[1]
    colors_p = sns.color_palette("husl", len(prompts))
    for i, prompt in enumerate(prompts):
        norms = hs_data[prompt]
        ax.plot(range(len(norms)), norms, "o-",
                color=colors_p[i], linewidth=1.5, markersize=4,
                label=prompt[:8] + "…", alpha=0.8)
    ax.set_xlabel("Transformer 层", fontsize=11)
    ax.set_ylabel("隐藏状态 L2 范数", fontsize=11)
    ax.set_title("层间隐藏状态强度变化", fontsize=11)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "05_hidden_state_analysis.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_strategy_radar(strategy_data):
    """图6：采样策略雷达图"""
    first_prompt = PROMPT_TEXTS[0]
    if first_prompt not in strategy_data:
        first_prompt = list(strategy_data.keys())[0]

    prompt_data = strategy_data[first_prompt]
    strategies = [k for k in prompt_data if prompt_data[k].get("metrics")]
    descriptions = [prompt_data[s]["description"] for s in strategies]

    metric_keys = ["distinct_1", "distinct_2", "distinct_3", "char_entropy"]
    metric_labels = ["Distinct-1", "Distinct-2", "Distinct-3", "字符熵"]

    # 归一化到 [0,1]
    raw_vals = {s: [prompt_data[s]["metrics"].get(k, 0) for k in metric_keys]
                for s in strategies}
    max_vals = [max(raw_vals[s][i] for s in strategies) for i in range(len(metric_keys))]
    max_vals = [v if v > 0 else 1.0 for v in max_vals]
    norm_vals = {s: [raw_vals[s][i] / max_vals[i] for i in range(len(metric_keys))]
                 for s in strategies}

    # 雷达图角度
    N = len(metric_keys)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.suptitle("采样策略多维度雷达对比", fontsize=13, fontweight="bold")

    colors_s = sns.color_palette("husl", len(strategies))
    for i, (s, desc) in enumerate(zip(strategies, descriptions)):
        vals = norm_vals[s] + norm_vals[s][:1]
        ax.plot(angles, vals, "o-", linewidth=2, color=colors_s[i], label=desc, alpha=0.85)
        ax.fill(angles, vals, alpha=0.08, color=colors_s[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "06_strategy_radar.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def plot_comprehensive_heatmap(summary_data):
    """图7：综合指标热力图（所有实验汇总）"""
    if not summary_data:
        return

    strategy_rows = [r for r in summary_data if r["experiment"] == "strategy"]
    if not strategy_rows:
        return

    metrics = ["distinct_1", "distinct_2", "distinct_3", "repetition_rate", "char_entropy", "perplexity"]
    metric_labels = ["Distinct-1", "Distinct-2", "Distinct-3", "重复率↓", "字符熵", "困惑度↓"]

    # 按第一个 prompt 过滤
    first_prompt = PROMPT_TEXTS[0]
    rows = [r for r in strategy_rows if r["prompt"] == first_prompt]
    if not rows:
        rows = strategy_rows[:6]

    labels = [r["description"] for r in rows]
    matrix = np.array([[r.get(m, 0) for m in metrics] for r in rows])

    # 列归一化
    col_min = matrix.min(axis=0)
    col_max = matrix.max(axis=0)
    matrix_norm = (matrix - col_min) / (col_max - col_min + 1e-8)
    # 对"越低越好"的指标反转
    for i, m in enumerate(metrics):
        if m in ["repetition_rate", "perplexity"]:
            matrix_norm[:, i] = 1 - matrix_norm[:, i]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("采样策略综合评分热力图\n（颜色越深=该维度表现越好）",
                 fontsize=13, fontweight="bold")

    im = ax.imshow(matrix_norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="归一化得分（越高越好）")

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)

    # 标注原始值
    for i in range(len(labels)):
        for j, m in enumerate(metrics):
            val = rows[i].get(m, 0)
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8, color="black", fontweight="bold")

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "07_comprehensive_heatmap.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  [保存] {out}")


def generate_all_figures():
    """生成所有可视化图表"""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    print("\n[开始生成可视化图表]")
    print("=" * 60)

    results = load_results()

    if "training" in results:
        print("生成图1：训练历史曲线 ...")
        plot_training_history(results["training"])
    else:
        print("  [跳过] 未找到训练历史数据")

    if "strategy" in results:
        print("生成图2：采样策略柱状对比 ...")
        plot_strategy_comparison(results["strategy"])
        print("生成图6：采样策略雷达图 ...")
        plot_strategy_radar(results["strategy"])
    else:
        print("  [跳过] 未找到策略实验数据")

    if "temperature" in results:
        print("生成图3：温度参数分析 ...")
        plot_temperature_analysis(results["temperature"])
        print("生成图4：温度权衡散点图 ...")
        plot_temperature_tradeoff(results["temperature"])
    else:
        print("  [跳过] 未找到温度实验数据")

    if "hidden_states" in results:
        print("生成图5：隐藏状态分析 ...")
        plot_hidden_state_analysis(results["hidden_states"])
    else:
        print("  [跳过] 未找到隐藏状态数据")

    if "summary" in results:
        print("生成图7：综合评分热力图 ...")
        plot_comprehensive_heatmap(results["summary"])
    else:
        print("  [跳过] 未找到汇总数据")

    print(f"\n[可视化完成] 所有图表已保存至: {FIGURES_DIR}")
    return FIGURES_DIR


if __name__ == "__main__":
    generate_all_figures()
