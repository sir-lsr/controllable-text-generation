"""
BioRender-style principle figures for publication.
Run: python src/generate_paper_figures.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "report", "figures")
os.makedirs(OUT, exist_ok=True)

# ── BioRender-inspired palette ──
BR = {
    "bg":       "#FFFFFF",
    "teal":     "#2E86AB",
    "teal_l":   "#A8DADC",
    "lavender": "#7B68EE",
    "lav_l":    "#C8BFE7",
    "coral":    "#F4A261",
    "coral_l":  "#FDE8D0",
    "green":    "#52B788",
    "green_l":  "#D8F3DC",
    "blue":     "#4EA8DE",
    "blue_l":   "#CAE9FF",
    "purple":   "#9B5DE5",
    "purple_l": "#E0AAFF",
    "gray":     "#6C757D",
    "gray_l":   "#F8F9FA",
    "gray_m":   "#E9ECEF",
    "dark":     "#343A40",
    "red":      "#E63946",
    "orange":   "#F77F00",
}

FONT_CN = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_CN):
    font_manager.fontManager.addfont(FONT_CN)
    FP_CN = font_manager.FontProperties(fname=FONT_CN)
    FN_CN = FP_CN.get_name()
else:
    FN_CN = "DejaVu Sans"

plt.rcParams.update({
    "font.family": [FN_CN, "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": BR["bg"],
    "figure.facecolor": BR["bg"],
})


def _shadow(ax, x, y, w, h, r=0.12, off=0.04):
    s = FancyBboxPatch(
        (x + off, y - off), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor="#00000008", edgecolor="none", zorder=1,
    )
    ax.add_patch(s)


def br_box(ax, x, y, w, h, text, fill, accent=None, fs=9, tc="white", zorder=3, r=0.12):
    _shadow(ax, x, y, w, h, r)
    accent = accent or fill
    # left accent stripe
    stripe = FancyBboxPatch(
        (x, y), 0.08, h,
        boxstyle=f"round,pad=0,rounding_size={r * 0.3}",
        facecolor=accent, edgecolor="none", zorder=zorder,
    )
    ax.add_patch(stripe)
    body = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fill, edgecolor=BR["gray_m"], linewidth=1.0, zorder=zorder,
    )
    ax.add_patch(body)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="600", zorder=zorder + 1, linespacing=1.35)
    return body


def br_arrow(ax, x1, y1, x2, y2, color=BR["dark"], lw=1.4, style="-|>", zorder=2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1), zorder=zorder,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                        shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0"),
    )


def br_title(ax, title, subtitle=None, y=0.97):
    ax.text(0.5, y, title, transform=ax.transAxes, ha="center", va="top",
            fontsize=13, fontweight="bold", color=BR["dark"])
    if subtitle:
        ax.text(0.5, y - 0.055, subtitle, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, color=BR["gray"], style="italic")


def fig_autoregressive():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    br_title(ax, "图2-1  自回归文本生成过程",
             "Autoregressive Text Generation — one token per step")

    br_box(ax, 0.3, 2.9, 1.5, 0.75, "提示词\nPrompt", BR["lav_l"], BR["lavender"], fs=8.5, tc=BR["dark"])
    tokens = ["Token 1", "Token 2", "Token 3", "…", "输出序列"]
    xs = [2.2, 3.5, 4.8, 6.1, 7.6]
    cols = [BR["blue_l"], BR["blue_l"], BR["blue_l"], BR["gray_l"], BR["coral_l"]]
    acc = [BR["blue"], BR["blue"], BR["blue"], BR["gray"], BR["coral"]]
    for i, (t, x, f, a) in enumerate(zip(tokens, xs, cols, acc)):
        br_box(ax, x, 2.9, 1.1, 0.75, t, f, a, fs=8, tc=BR["dark"])
        if i == 0:
            br_arrow(ax, 1.8, 3.28, 2.2, 3.28)
        elif i < len(tokens) - 1:
            br_arrow(ax, xs[i-1] + 1.1, 3.28, x, 3.28)

    br_box(ax, 3.2, 1.35, 3.6, 1.0,
           "GPT-2 解码器\nP(wₜ | w₁, …, wₜ₋₁)", BR["green_l"], BR["green"], fs=10, tc=BR["dark"])
    for x in [2.75, 4.0, 5.25]:
        br_arrow(ax, x, 2.9, 5.0, 2.35, color=BR["teal"])

    # feedback loop
    ax.annotate("", xy=(1.0, 2.9), xytext=(5.0, 1.35),
                arrowprops=dict(arrowstyle="-|>", color=BR["lavender"], lw=1.2,
                                connectionstyle="arc3,rad=0.35", linestyle="--"))
    ax.text(2.0, 2.1, "已生成序列\n反馈为上下文", fontsize=7.5, color=BR["lavender"], ha="center")

    ax.text(5.0, 0.35,
            "每步将已生成序列作为输入，预测下一个 Token，循环直至终止",
            ha="center", fontsize=9, color=BR["gray"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BR["gray_l"], edgecolor=BR["gray_m"]))

    fig.savefig(os.path.join(OUT, "principle_autoregressive.png"))
    plt.close(fig)


def fig_gpt2_architecture():
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 9); ax.axis("off")
    br_title(ax, "图2-2  GPT-2 解码器架构示意图",
             "Decoder-only Transformer — 12 layers, d=768, 12 heads")

    cx = 3.75
    br_box(ax, cx - 1.1, 7.8, 2.2, 0.65, "输入 Token", BR["gray_l"], BR["gray"], fs=9, tc=BR["dark"])
    br_arrow(ax, cx, 7.8, cx, 7.45)

    br_box(ax, cx - 1.5, 6.55, 3.0, 0.8, "词嵌入 + 位置嵌入\nToken & Positional Embedding",
           BR["lav_l"], BR["lavender"], fs=8.5, tc=BR["dark"])
    br_arrow(ax, cx, 6.55, cx, 6.2)

    # Transformer block detail (expanded)
    block_y = 3.8
    _shadow(ax, cx - 2.5, block_y, 5.0, 2.3, r=0.15, off=0.05)
    frame = FancyBboxPatch(
        (cx - 2.5, block_y), 5.0, 2.3,
        boxstyle="round,pad=0.03,rounding_size=0.15",
        facecolor=BR["blue_l"], edgecolor=BR["blue"], linewidth=1.5, alpha=0.5, zorder=2,
    )
    ax.add_patch(frame)
    ax.text(cx, 5.85, "Transformer Decoder Block  ×12", ha="center", fontsize=10,
            fontweight="bold", color=BR["blue"], zorder=3)

    br_box(ax, cx - 2.2, 4.75, 4.4, 0.7,
           "因果多头自注意力  Masked Multi-Head Self-Attention",
           "#FFFFFF", BR["teal"], fs=8, tc=BR["dark"])
    br_arrow(ax, cx, 4.75, cx, 4.55)
    br_box(ax, cx - 2.2, 3.85, 4.4, 0.65,
           "前馈网络  FFN (GELU, 768→3072→768)",
           "#FFFFFF", BR["teal"], fs=8, tc=BR["dark"])

    # residual skip
    ax.annotate("", xy=(cx + 2.6, 4.1), xytext=(cx + 2.6, 5.5),
                arrowprops=dict(arrowstyle="-|>", color=BR["gray"], lw=1.2,
                                connectionstyle="arc3,rad=0"))
    ax.text(cx + 2.85, 4.85, "残差\n连接", fontsize=7, color=BR["gray"], ha="left", va="center")

    # stack indicator
    for dy in [0.15, 0.30, 0.45]:
        _shadow(ax, cx - 2.5 + dy, block_y - dy, 5.0, 2.3, r=0.15, off=0.02)

    br_arrow(ax, cx, 3.8, cx, 3.35)

    for label, fill, acc, y in [
        ("Layer Norm", BR["purple_l"], BR["purple"], 2.55),
        ("LM Head  (Softmax)", BR["green_l"], BR["green"], 1.65),
        ("下一 Token 概率分布", BR["coral_l"], BR["coral"], 0.75),
    ]:
        br_box(ax, cx - 1.4, y, 2.8, 0.65, label, fill, acc, fs=8.5, tc=BR["dark"])
        if y > 0.75:
            br_arrow(ax, cx, y, cx, y - 0.35)

    # causal mask icon
    mask_x, mask_y = 0.55, 4.5
    ax.text(mask_x + 0.55, 5.55, "因果掩码", fontsize=7.5, color=BR["teal"], ha="center", fontweight="bold")
    for i in range(4):
        for j in range(4):
            c = BR["teal"] if j <= i else BR["gray_m"]
            ax.add_patch(FancyBboxPatch(
                (mask_x + j * 0.28, mask_y + (3 - i) * 0.28), 0.24, 0.24,
                boxstyle="square,pad=0", facecolor=c, edgecolor="white", linewidth=0.5,
            ))

    fig.savefig(os.path.join(OUT, "principle_gpt2_architecture.png"))
    plt.close(fig)


def fig_decoding_strategies():
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    fig.patch.set_facecolor(BR["bg"])
    fig.suptitle("图2-3  三种解码策略对比", fontsize=13, fontweight="bold",
                 color=BR["dark"], y=1.02)
    fig.text(0.5, 0.97, "Decoding Strategies: Greedy vs Beam vs Stochastic Sampling",
             ha="center", fontsize=8.5, color=BR["gray"], style="italic")

    panels = [
        ("A  贪婪搜索", "Greedy Search",
         [0.45, 0.25, 0.15, 0.08, 0.04, 0.03],
         "select", [0], "每步取概率最高 Token\n局部最优，易重复"),
        ("B  束搜索 (B=3)", "Beam Search",
         [0.55, 0.20, 0.12, 0.07, 0.04, 0.02],
         "beam", [0, 1, 2], "保留 B 条候选序列\n易陷入高概率重复"),
        ("C  随机采样", "Top-K + Top-P",
         [0.22, 0.20, 0.18, 0.16, 0.14, 0.10],
         "sample", [], "按概率分布随机采样\n多样性好，质量可控"),
    ]
    bar_colors = [BR["teal"], BR["lavender"], BR["green"], BR["coral"], BR["gray"], BR["blue"]]

    for ax, (panel, en, probs, mode, highlight, desc) in zip(axes, panels):
        ax.set_facecolor(BR["bg"])
        bars = ax.bar(range(6), probs, color=bar_colors, width=0.65,
                      edgecolor="white", linewidth=0.8, alpha=0.92, zorder=3)
        for i in highlight:
            bars[i].set_edgecolor(BR["red"])
            bars[i].set_linewidth(2.5)

        if mode == "select":
            ax.annotate("选中", xy=(0, 0.45), xytext=(1.0, 0.52),
                        arrowprops=dict(arrowstyle="-|>", color=BR["red"], lw=1.2),
                        fontsize=8, color=BR["red"], fontweight="bold")
        elif mode == "sample":
            ax.axhline(0.08, color=BR["red"], ls="--", lw=1.0, alpha=0.7)
            ax.text(5.3, 0.09, "Top-K", fontsize=7, color=BR["red"], ha="right")

        ax.set_title(f"{panel}\n{en}", fontsize=9.5, fontweight="bold", color=BR["dark"], pad=8)
        ax.set_xlabel("候选 Token 排名", fontsize=8, color=BR["gray"])
        ax.set_ylabel("概率", fontsize=8, color=BR["gray"])
        ax.set_ylim(0, 0.68)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BR["gray_m"])
        ax.spines["bottom"].set_color(BR["gray_m"])
        ax.tick_params(colors=BR["gray"], labelsize=7.5)
        ax.set_xticks(range(6))
        ax.set_xticklabels([f"#{i+1}" for i in range(6)])
        ax.grid(axis="y", color=BR["gray_m"], linewidth=0.5, alpha=0.6, zorder=0)
        ax.text(0.5, -0.32, desc, transform=ax.transAxes, ha="center", fontsize=7.5,
                color=BR["gray"], linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BR["gray_l"], edgecolor=BR["gray_m"]))

    fig.savefig(os.path.join(OUT, "principle_decoding_strategies.png"))
    plt.close(fig)


def fig_temperature():
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.set_facecolor(BR["bg"])
    br_title(ax, "图2-4  温度参数对概率分布的影响",
             "Temperature Scaling: T↓ sharp (deterministic)  ·  T↑ flat (creative)")

    logits = np.array([3.0, 2.0, 1.0, 0.5, 0.2])
    labels = ["春", "风", "又", "绿", "江"]
    temps = [(0.3, BR["teal"], "T = 0.3"), (1.0, BR["green"], "T = 1.0"), (2.0, BR["coral"], "T = 2.0")]
    x = np.arange(len(labels))
    w = 0.24

    for i, (T, col, lab) in enumerate(temps):
        p = np.exp(logits / T); p /= p.sum()
        ax.bar(x + i * w, p, w, label=lab, color=col, alpha=0.88,
               edgecolor="white", linewidth=0.8, zorder=3)

    ax.set_xticks(x + w)
    ax.set_xticklabels(labels, fontsize=11, color=BR["dark"])
    ax.set_ylabel("采样概率", fontsize=9, color=BR["gray"])
    ax.set_xlabel("候选 Token（古诗词续写）", fontsize=9, color=BR["gray"])
    ax.set_ylim(0, 0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BR["gray_m"])
    ax.spines["bottom"].set_color(BR["gray_m"])
    ax.tick_params(colors=BR["gray"])
    ax.grid(axis="y", color=BR["gray_m"], linewidth=0.5, alpha=0.5, zorder=0)
    ax.legend(fontsize=9, frameon=True, facecolor=BR["gray_l"], edgecolor=BR["gray_m"])

    ax.text(0.98, 0.92, r"$P(w_i)=\frac{e^{\mathrm{logit}_i/T}}{\sum_j e^{\mathrm{logit}_j/T}}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=10, color=BR["dark"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BR["lav_l"], edgecolor=BR["lavender"], alpha=0.8))

    fig.savefig(os.path.join(OUT, "principle_temperature.png"))
    plt.close(fig)


def fig_system_architecture():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.5); ax.axis("off")
    br_title(ax, "图3-1  系统模块化架构", "Modular NLP Experiment Pipeline")

    # hub
    br_box(ax, 0.4, 2.1, 1.6, 1.0, "config.py\n配置中枢", BR["gray_l"], BR["gray"], fs=8.5, tc=BR["dark"])

    modules = [
        (2.3, 3.5, "data_preparation.py\n数据准备", BR["purple_l"], BR["purple"]),
        (2.3, 0.8, "model_training.py\n模型微调", BR["blue_l"], BR["blue"]),
        (5.0, 3.5, "generation_analysis.py\n生成实验", BR["green_l"], BR["green"]),
        (5.0, 0.8, "visualization.py\n可视化", BR["coral_l"], BR["coral"]),
        (7.6, 2.1, "report_generator.py\n报告生成", "#FFE5EC", BR["red"]),
    ]
    for x, y, t, f, a in modules:
        br_box(ax, x, y, 2.0, 1.0, t, f, a, fs=8.5, tc=BR["dark"])

    for x1, y1, x2, y2 in [
        (2.0, 2.6, 2.3, 2.6), (2.0, 3.8, 2.3, 3.8),
        (2.0, 1.3, 2.3, 1.3),
        (4.3, 3.8, 5.0, 3.8), (4.3, 1.3, 5.0, 1.3),
        (7.0, 3.5, 7.6, 2.8), (7.0, 1.3, 7.6, 2.3),
        (3.3, 3.5, 3.3, 1.8), (6.0, 3.5, 6.0, 1.8),
    ]:
        br_arrow(ax, x1, y1, x2, y2, color=BR["teal"])

    br_box(ax, 1.5, 0.1, 7.0, 0.55, "run_experiment.py  —  一键驱动全流程",
           BR["dark"], BR["dark"], fs=9, tc="white")

    # legend chips
    chips = [("语料 198→203", 2.4, 4.7), ("GPT-2 微调", 2.4, 0.35),
             ("6策略×7温度", 5.1, 4.7), ("7 张图表", 5.1, 0.35)]
    for txt, cx, cy in chips:
        ax.text(cx + 1.0, cy, txt, fontsize=6.5, color=BR["gray"], ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=BR["gray_l"], edgecolor="none"))

    fig.savefig(os.path.join(OUT, "principle_system_architecture.png"))
    plt.close(fig)


def fig_workflow():
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.8); ax.axis("off")
    br_title(ax, "图3-2  系统工作流程", "End-to-End Experimental Workflow")

    steps = [
        ("1", "数据准备", BR["purple_l"], BR["purple"], "train.txt\nvalid.txt"),
        ("2", "模型微调", BR["blue_l"], BR["blue"], "gpt2_chinese\n_poetry/"),
        ("3", "生成实验", BR["green_l"], BR["green"], "strategy &\ntemperature\nresults.json"),
        ("4", "可视化", BR["coral_l"], BR["coral"], "7 figures\nfigures/"),
        ("5", "报告生成", "#FFE5EC", BR["red"], "analysis_\nreport.md"),
    ]

    for i, (num, name, fill, acc, out) in enumerate(steps):
        x = 0.35 + i * 2.15
        # step circle
        ax.add_patch(Circle((x + 0.18, 2.55), 0.18, facecolor=acc, edgecolor="white", linewidth=1.5, zorder=4))
        ax.text(x + 0.18, 2.55, num, ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=5)
        br_box(ax, x, 1.55, 1.85, 0.8, name, fill, acc, fs=9.5, tc=BR["dark"])
        br_arrow(ax, x + 0.92, 1.55, x + 0.92, 1.15, color=BR["gray"])
        ax.text(x + 0.92, 0.75, out, ha="center", va="center", fontsize=7,
                color=BR["gray"],
                bbox=dict(boxstyle="round,pad=0.35", facecolor=BR["gray_l"], edgecolor=BR["gray_m"]))
        if i < len(steps) - 1:
            br_arrow(ax, x + 1.85, 1.95, x + 2.15, 1.95, color=BR["teal"], lw=1.8)

    fig.savefig(os.path.join(OUT, "principle_workflow.png"))
    plt.close(fig)


if __name__ == "__main__":
    print("Generating BioRender-style principle figures...")
    fig_autoregressive()
    fig_gpt2_architecture()
    fig_decoding_strategies()
    fig_temperature()
    fig_system_architecture()
    fig_workflow()
    print(f"[Done] Saved to {OUT}")
