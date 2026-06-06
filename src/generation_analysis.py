"""
生成过程控制与分析脚本
核心创新：
1. 采样策略全矩阵实验（贪婪/束搜索/Top-K/Top-P/混合）
2. 温度参数连续变化实验
3. 多维度质量指标量化评估（困惑度、Distinct-N、重复率、熵）
4. 隐藏状态轨迹分析（创新点：追踪生成过程中隐状态的变化方向）
"""

import os
import sys
import json
import math
import torch
import numpy as np
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FINETUNED_MODEL_DIR, TEXTS_DIR, METRICS_DIR,
    PROMPT_TEXTS, SAMPLING_STRATEGIES, TEMPERATURE_VALUES,
    GENERATION_CONFIG, NUM_SAMPLES_PER_CONFIG,
)


# ===================== 质量评估工具 =====================

def compute_distinct_n(text, n):
    """计算 Distinct-N 多样性指标"""
    if len(text) < n:
        return 0.0
    ngrams = [text[i:i+n] for i in range(len(text) - n + 1)]
    return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


def compute_repetition_rate(text, window=4):
    """计算重复率（滑窗内出现重复 n-gram 的比例）"""
    if len(text) < window:
        return 0.0
    ngrams = [text[i:i+window] for i in range(len(text) - window + 1)]
    counts = Counter(ngrams)
    repeated = sum(v - 1 for v in counts.values() if v > 1)
    return repeated / len(ngrams)


def compute_char_entropy(text):
    """计算字符级信息熵"""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    entropy = -sum((c/total) * math.log2(c/total) for c in counts.values())
    return entropy


def compute_text_perplexity(model, tokenizer, text, device, max_length=128):
    """计算单个文本的困惑度"""
    model.eval()
    with torch.no_grad():
        encoding = tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        )
        input_ids = encoding["input_ids"].to(device)
        labels = input_ids.clone()
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss.item()
    return math.exp(loss)


def evaluate_text(text, model, tokenizer, device, prompt):
    """对生成文本进行多维度评估"""
    # 去掉 prompt 部分，只评估新生成内容
    generated = text[len(prompt):].strip()
    full_text = text.strip()

    metrics = {
        "length": len(generated),
        "distinct_1": compute_distinct_n(full_text, 1),
        "distinct_2": compute_distinct_n(full_text, 2),
        "distinct_3": compute_distinct_n(full_text, 3),
        "repetition_rate": compute_repetition_rate(full_text, window=4),
        "char_entropy": compute_char_entropy(full_text),
        "perplexity": compute_text_perplexity(model, tokenizer, full_text, device),
    }
    return metrics


# ===================== 生成函数 =====================

def generate_text(model, tokenizer, prompt, gen_params, device, n_samples=1):
    """生成文本（支持多次采样）"""
    model.eval()
    results = []

    encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    prompt_length = input_ids.shape[1]

    with torch.no_grad():
        params = {**GENERATION_CONFIG, **gen_params}
        if n_samples > 1 and params.get("do_sample", False):
            params["num_return_sequences"] = n_samples

        outputs = model.generate(input_ids=input_ids, **params)

    for output in outputs:
        generated_ids = output[prompt_length:]
        text = tokenizer.decode(output, skip_special_tokens=True)
        results.append(text)

    return results


def extract_hidden_states(model, tokenizer, prompt, device):
    """提取生成过程中各层隐藏状态（用于分析）"""
    model.eval()
    encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True)

    hidden_states = outputs.hidden_states  # tuple: (num_layers+1, batch, seq_len, hidden_size)
    layer_norms = []
    for layer_hs in hidden_states:
        # 取最后一个 token 的隐藏状态范数
        norm = layer_hs[0, -1, :].norm().item()
        layer_norms.append(norm)
    return layer_norms


# ===================== 实验主流程 =====================

def run_strategy_experiment(model, tokenizer, device):
    """实验1：采样策略对比实验"""
    print("\n" + "=" * 60)
    print("[实验1] 采样策略对比实验")
    print("=" * 60)

    all_results = {}

    for prompt in PROMPT_TEXTS:
        print(f"\n提示词: 「{prompt}」")
        prompt_results = {}

        for strategy_name, strategy_params in SAMPLING_STRATEGIES.items():
            gen_params = {k: v for k, v in strategy_params.items() if k != "description"}
            desc = strategy_params["description"]

            try:
                texts = generate_text(model, tokenizer, prompt, gen_params, device,
                                      n_samples=NUM_SAMPLES_PER_CONFIG if strategy_params.get("do_sample") else 1)

                sample_metrics = []
                for text in texts:
                    m = evaluate_text(text, model, tokenizer, device, prompt)
                    sample_metrics.append(m)

                # 取均值
                avg_metrics = {k: np.mean([m[k] for m in sample_metrics])
                               for k in sample_metrics[0]}

                prompt_results[strategy_name] = {
                    "description": desc,
                    "texts": texts,
                    "metrics": {k: round(float(v), 4) for k, v in avg_metrics.items()},
                }

                # 打印主样本
                print(f"  [{desc}]: {texts[0][:50]}...")

            except Exception as e:
                print(f"  [{desc}] 生成失败: {e}")
                prompt_results[strategy_name] = {"description": desc, "texts": [], "metrics": {}, "error": str(e)}

        all_results[prompt] = prompt_results

    return all_results


def run_temperature_experiment(model, tokenizer, device):
    """实验2：温度参数对比实验"""
    print("\n" + "=" * 60)
    print("[实验2] 温度参数连续变化实验")
    print("=" * 60)

    all_results = {}
    # 使用第一个 prompt 做温度实验
    prompt = PROMPT_TEXTS[0]
    print(f"使用提示词: 「{prompt}」")

    for temp in TEMPERATURE_VALUES:
        gen_params = {
            "do_sample": True,
            "top_k": 50,
            "top_p": 0.9,
            "temperature": temp,
        }
        try:
            texts = generate_text(model, tokenizer, prompt, gen_params, device,
                                  n_samples=NUM_SAMPLES_PER_CONFIG)
            sample_metrics = [evaluate_text(t, model, tokenizer, device, prompt) for t in texts]
            avg_metrics = {k: np.mean([m[k] for m in sample_metrics]) for k in sample_metrics[0]}

            all_results[str(temp)] = {
                "temperature": temp,
                "texts": texts,
                "metrics": {k: round(float(v), 4) for k, v in avg_metrics.items()},
            }
            print(f"  T={temp:.1f}: PPL={avg_metrics['perplexity']:.1f} "
                  f"Dist2={avg_metrics['distinct_2']:.3f} "
                  f"Rep={avg_metrics['repetition_rate']:.3f} | {texts[0][:40]}...")

        except Exception as e:
            print(f"  T={temp:.1f} 生成失败: {e}")
            all_results[str(temp)] = {"temperature": temp, "texts": [], "metrics": {}, "error": str(e)}

    return all_results


def run_hidden_state_analysis(model, tokenizer, device):
    """实验3（创新）：隐藏状态分析 - 对比不同提示词的隐状态模式"""
    print("\n" + "=" * 60)
    print("[实验3 创新] 隐藏状态层间范数分析")
    print("=" * 60)

    hs_results = {}
    for prompt in PROMPT_TEXTS:
        layer_norms = extract_hidden_states(model, tokenizer, prompt, device)
        hs_results[prompt] = layer_norms
        print(f"  「{prompt[:10]}...」各层范数: {[round(n, 2) for n in layer_norms]}")

    return hs_results


def run_prompt_sensitivity_experiment(model, tokenizer, device):
    """实验4（创新）：Prompt 敏感性分析 - 同一主题不同表达的生成对比"""
    print("\n" + "=" * 60)
    print("[实验4 创新] Prompt 敏感性分析")
    print("=" * 60)

    # 设计三组语义相近但表达不同的 prompt
    prompt_groups = {
        "月亮主题": [
            "床前明月光，",
            "明月几时有，",
            "举杯邀明月，",
        ],
        "离别主题": [
            "劝君更尽一杯酒，",
            "渭城朝雨浥轻尘，",
            "多情自古伤离别，",
        ],
        "山水主题": [
            "空山新雨后，",
            "山重水复疑无路，",
            "白日依山尽，",
        ],
    }

    gen_params = {
        "do_sample": True,
        "top_k": 50,
        "top_p": 0.9,
        "temperature": 0.8,
    }

    results = {}
    for group_name, prompts in prompt_groups.items():
        print(f"\n  主题: {group_name}")
        group_results = {}
        for prompt in prompts:
            texts = generate_text(model, tokenizer, prompt, gen_params, device, n_samples=1)
            m = evaluate_text(texts[0], model, tokenizer, device, prompt)
            group_results[prompt] = {
                "text": texts[0],
                "metrics": {k: round(float(v), 4) for k, v in m.items()},
            }
            print(f"    「{prompt}」-> {texts[0][:40]}...")
        results[group_name] = group_results

    return results


def save_all_results(strategy_results, temperature_results, hidden_state_results, prompt_sensitivity_results):
    """保存所有实验结果"""
    os.makedirs(TEXTS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    # 保存采样策略实验结果
    with open(os.path.join(TEXTS_DIR, "strategy_results.json"), "w", encoding="utf-8") as f:
        json.dump(strategy_results, f, ensure_ascii=False, indent=2)

    # 保存温度实验结果
    with open(os.path.join(TEXTS_DIR, "temperature_results.json"), "w", encoding="utf-8") as f:
        json.dump(temperature_results, f, ensure_ascii=False, indent=2)

    # 保存隐藏状态分析
    with open(os.path.join(METRICS_DIR, "hidden_state_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(hidden_state_results, f, ensure_ascii=False, indent=2)

    # 保存 prompt 敏感性分析
    with open(os.path.join(TEXTS_DIR, "prompt_sensitivity_results.json"), "w", encoding="utf-8") as f:
        json.dump(prompt_sensitivity_results, f, ensure_ascii=False, indent=2)

    # 汇总所有指标到一个 CSV 风格 JSON
    summary = []
    for prompt, strat_results in strategy_results.items():
        for strat_name, data in strat_results.items():
            if "metrics" in data and data["metrics"]:
                row = {
                    "experiment": "strategy",
                    "prompt": prompt,
                    "strategy": strat_name,
                    "description": data.get("description", strat_name),
                    **data["metrics"],
                    "sample_text": data["texts"][0] if data.get("texts") else "",
                }
                summary.append(row)

    for temp_str, data in temperature_results.items():
        if "metrics" in data and data["metrics"]:
            row = {
                "experiment": "temperature",
                "prompt": PROMPT_TEXTS[0],
                "strategy": f"T={temp_str}",
                "description": f"温度={temp_str}",
                **data["metrics"],
                "sample_text": data["texts"][0] if data.get("texts") else "",
            }
            summary.append(row)

    with open(os.path.join(METRICS_DIR, "all_metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[结果已保存]")
    print(f"  文本结果: {TEXTS_DIR}")
    print(f"  指标结果: {METRICS_DIR}")


def run_generation_experiments():
    """运行所有生成实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[生成实验] 使用设备: {device}")

    # 加载微调模型
    print(f"[加载微调模型] {FINETUNED_MODEL_DIR} ...")
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(FINETUNED_MODEL_DIR)
    model = model.to(device)
    model.eval()

    # 运行所有实验
    strategy_results = run_strategy_experiment(model, tokenizer, device)
    temperature_results = run_temperature_experiment(model, tokenizer, device)
    hidden_state_results = run_hidden_state_analysis(model, tokenizer, device)
    prompt_sensitivity_results = run_prompt_sensitivity_experiment(model, tokenizer, device)

    # 保存结果
    save_all_results(strategy_results, temperature_results,
                     hidden_state_results, prompt_sensitivity_results)

    return strategy_results, temperature_results, hidden_state_results, prompt_sensitivity_results


if __name__ == "__main__":
    run_generation_experiments()
