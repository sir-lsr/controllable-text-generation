"""
交互式演示脚本
用于课堂演示：实时展示微调模型在不同参数下的生成效果
运行命令：
    TOKENIZERS_PARALLELISM=false /home/lsr/anaconda3/envs/badmintion/bin/python src/demo.py
"""

import os
import sys
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FINETUNED_MODEL_DIR, METRICS_DIR

# ============================================================
# 颜色输出工具
# ============================================================
class C:
    BOLD   = "\033[1m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    GRAY   = "\033[90m"
    RESET  = "\033[0m"

def title(text):
    print(f"\n{C.BOLD}{C.CYAN}{'═'*60}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'═'*60}{C.RESET}")

def section(text):
    print(f"\n{C.BOLD}{C.YELLOW}▶ {text}{C.RESET}")

def result(label, text, color=C.GREEN):
    print(f"  {C.GRAY}[{label}]{C.RESET} {color}{text}{C.RESET}")

def info(text):
    print(f"  {C.GRAY}{text}{C.RESET}")

# ============================================================
# Part 1: 展示训练结果
# ============================================================
def show_training_results():
    title("Part 1 · 训练结果回顾")

    history_file = os.path.join(METRICS_DIR, "training_history.json")
    with open(history_file, "r") as f:
        hist = json.load(f)

    baseline = hist["baseline_ppl"]
    ppls = hist["epoch_valid_ppl"]
    losses = hist["epoch_train_loss"]
    best = hist["best_ppl"]
    model_info = hist.get("model_info", {})

    section("模型信息")
    info(f"预训练模型  : {model_info.get('pretrained_model', 'uer/gpt2-chinese-cluecorpussmall')}")
    info(f"参数总量    : {model_info.get('total_params', 0):,}")
    info(f"训练设备    : {model_info.get('device', 'cuda')}")

    section("困惑度（PPL）逐轮变化")
    bar_max = 60
    for i, (ppl, loss) in enumerate(zip(ppls, losses)):
        bar_len = int((ppl / baseline) * bar_max)
        bar = "█" * bar_len + "░" * (bar_max - bar_len)
        marker = f"{C.GREEN}★ 最优{C.RESET}" if ppl == best else ""
        print(f"  Epoch {i+1}  Loss={loss:.4f}  PPL={ppl:6.2f}  [{bar}] {marker}")

    section("微调效果")
    improve = (1 - best / baseline) * 100
    print(f"  微调前基线 PPL : {C.RED}{baseline:.2f}{C.RESET}")
    print(f"  微调后最优 PPL : {C.GREEN}{best:.2f}{C.RESET}")
    print(f"  相对改善幅度   : {C.GREEN}{C.BOLD}{improve:.1f}%{C.RESET}")

    input(f"\n  {C.GRAY}[按 Enter 继续 →]{C.RESET}")


# ============================================================
# Part 2: 采样策略对比演示
# ============================================================
def show_strategy_demo(model, tokenizer, device):
    title("Part 2 · 采样策略对比演示")

    prompt = "春风又绿江南岸，"

    strategies = [
        ("贪婪搜索",         {"do_sample": False, "num_beams": 1},                   C.RED),
        ("束搜索 (beam=5)",  {"do_sample": False, "num_beams": 5},                   C.YELLOW),
        ("Top-K (K=50)",    {"do_sample": True, "top_k": 50, "temperature": 1.0},    C.CYAN),
        ("Top-P (P=0.9)",   {"do_sample": True, "top_p": 0.9, "temperature": 1.0},   C.CYAN),
        ("Top-K+P (推荐)",  {"do_sample": True, "top_k": 50, "top_p": 0.9,
                              "temperature": 0.9},                                    C.GREEN),
    ]

    section(f"提示词：「{prompt}」")
    info("正在生成（各策略对比）...\n")

    encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    for label, params, color in strategies:
        gen_params = {
            "max_new_tokens": 50,
            "repetition_penalty": 1.1,
            "pad_token_id": tokenizer.pad_token_id or 0,
            **params,
        }
        with torch.no_grad():
            output = model.generate(input_ids=input_ids, **gen_params)
        text = tokenizer.decode(output[0], skip_special_tokens=True).replace(" ", "")
        result(label, text, color)

    input(f"\n  {C.GRAY}[按 Enter 继续 →]{C.RESET}")


# ============================================================
# Part 3: 温度参数演示
# ============================================================
def show_temperature_demo(model, tokenizer, device):
    title("Part 3 · 温度参数连续变化演示")

    prompt = "床前明月光，"
    temps = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]

    section(f"提示词：「{prompt}」  策略：Top-K=50 + Top-P=0.9")
    info("低温→高度确定（重复）    高温→高度随机（发散）\n")

    encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)

    for t in temps:
        color = C.GREEN if 0.7 <= t <= 1.0 else (C.RED if t <= 0.4 or t >= 1.8 else C.YELLOW)
        marker = "  ← 推荐区间" if 0.7 <= t <= 1.0 else ""
        gen_params = {
            "do_sample": True,
            "top_k": 50,
            "top_p": 0.9,
            "temperature": t,
            "max_new_tokens": 45,
            "repetition_penalty": 1.1,
            "pad_token_id": tokenizer.pad_token_id or 0,
        }
        with torch.no_grad():
            output = model.generate(input_ids=input_ids, **gen_params)
        text = tokenizer.decode(output[0], skip_special_tokens=True).replace(" ", "")
        result(f"T={t}", text[:55] + "…", color)
        print(f"        {C.GRAY}{marker}{C.RESET}")

    input(f"\n  {C.GRAY}[按 Enter 继续 →]{C.RESET}")


# ============================================================
# Part 4: 自定义交互生成
# ============================================================
def interactive_generation(model, tokenizer, device):
    title("Part 4 · 现场自定义生成（输入你的提示词）")

    section("参数设置：Top-K=50, Top-P=0.9, T=0.9, repetition_penalty=1.1")
    info("输入 'quit' 退出\n")

    while True:
        try:
            prompt = input(f"  {C.BOLD}输入提示词 > {C.RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if prompt.lower() in ("quit", "exit", "q", "退出"):
            break
        if not prompt:
            continue

        encoding = tokenizer(prompt, return_tensors="pt")
        input_ids = encoding["input_ids"].to(device)
        gen_params = {
            "do_sample": True,
            "top_k": 50,
            "top_p": 0.9,
            "temperature": 0.9,
            "max_new_tokens": 80,
            "repetition_penalty": 1.1,
            "pad_token_id": tokenizer.pad_token_id or 0,
        }
        with torch.no_grad():
            output = model.generate(input_ids=input_ids, **gen_params)

        text = tokenizer.decode(output[0], skip_special_tokens=True).replace(" ", "")
        print(f"\n  {C.GREEN}{text}{C.RESET}\n")


# ============================================================
# 主流程
# ============================================================
def main():
    title("可控文本生成与模型行为分析  ·  演示程序")
    print(f"  {C.GRAY}模型路径: {FINETUNED_MODEL_DIR}{C.RESET}")

    # 加载模型
    section("加载微调模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(FINETUNED_MODEL_DIR).to(device)
    model.eval()
    info(f"设备: {device} | 模型加载完成 ✓")

    # 演示流程
    show_training_results()
    show_strategy_demo(model, tokenizer, device)
    show_temperature_demo(model, tokenizer, device)
    interactive_generation(model, tokenizer, device)

    title("演示结束")
    print(f"  图表文件位置: results/figures/ (7张PNG)\n"
          f"  完整报告    : report/analysis_report.md\n"
          f"  答辩讲稿    : report/slides_script.md\n")


if __name__ == "__main__":
    main()
