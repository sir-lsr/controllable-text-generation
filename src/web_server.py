"""
Web 演示服务器
提供 REST API 供前端调用，实现可交互的文本生成演示页面
运行命令：
    TOKENIZERS_PARALLELISM=false /home/lsr/anaconda3/envs/badmintion/bin/python src/web_server.py
访问地址：http://localhost:7860
"""

import os
import sys
import json
import math
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FINETUNED_MODEL_DIR, METRICS_DIR, TEXTS_DIR,
    FIGURES_DIR, BASE_DIR, TEMPERATURE_VALUES, PROMPT_TEXTS,
)

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Flask App ──
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "web"))
CORS(app)

# ── 全局模型（延迟加载，首次请求时初始化）──
_model = None
_tokenizer = None
_device = None


def get_model():
    global _model, _tokenizer, _device
    if _model is None:
        print("[加载模型]", FINETUNED_MODEL_DIR)
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_DIR)
        _model = AutoModelForCausalLM.from_pretrained(FINETUNED_MODEL_DIR).to(_device)
        _model.eval()
        print(f"  模型加载完成，设备: {_device}")
    return _model, _tokenizer, _device


# ── 生成函数 ──
def do_generate(prompt, strategy, temperature, max_new_tokens=80):
    model, tokenizer, device = get_model()

    STRATEGIES = {
        "greedy":         {"do_sample": False, "num_beams": 1},
        "beam3":          {"do_sample": False, "num_beams": 3},
        "beam5":          {"do_sample": False, "num_beams": 5},
        "topk":           {"do_sample": True, "top_k": 50, "temperature": temperature},
        "topp":           {"do_sample": True, "top_p": 0.9, "temperature": temperature},
        "topkp":          {"do_sample": True, "top_k": 50, "top_p": 0.9, "temperature": temperature},
    }

    params = STRATEGIES.get(strategy, STRATEGIES["topkp"])
    gen_params = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": 1.1,
        "pad_token_id": tokenizer.pad_token_id or 0,
        **params,
    }
    # 温度参数仅对随机采样策略生效
    if not params.get("do_sample"):
        gen_params.pop("temperature", None)

    encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)

    t0 = time.time()
    with torch.no_grad():
        output = model.generate(input_ids=input_ids, **gen_params)
    elapsed = round((time.time() - t0) * 1000)

    text = tokenizer.decode(output[0], skip_special_tokens=True).replace(" ", "")
    generated_part = text[len(prompt):]

    return {
        "full_text": text,
        "generated": generated_part,
        "elapsed_ms": elapsed,
        "device": str(device),
    }


# ── API 路由 ──

@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "web"), "index.html")


@app.route("/api/status")
def status():
    return jsonify({"status": "ok", "model_loaded": _model is not None})


@app.route("/api/warmup", methods=["POST"])
def warmup():
    """预热模型（前端启动时调用一次）"""
    try:
        get_model()
        return jsonify({"ok": True, "device": str(_device)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json()
    prompt = data.get("prompt", "").strip()
    strategy = data.get("strategy", "topkp")
    temperature = float(data.get("temperature", 0.9))
    max_tokens = int(data.get("max_tokens", 80))

    if not prompt:
        return jsonify({"error": "提示词不能为空"}), 400
    if max_tokens > 200:
        max_tokens = 200

    try:
        result = do_generate(prompt, strategy, temperature, max_tokens)
        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/training_history")
def training_history():
    path = os.path.join(METRICS_DIR, "training_history.json")
    if not os.path.exists(path):
        return jsonify({"error": "数据不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/strategy_results")
def strategy_results():
    path = os.path.join(TEXTS_DIR, "strategy_results.json")
    if not os.path.exists(path):
        return jsonify({"error": "数据不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 取第一个 prompt 的数据返回
    first_prompt = PROMPT_TEXTS[0]
    if first_prompt not in data:
        first_prompt = list(data.keys())[0]
    return jsonify({"prompt": first_prompt, "results": data[first_prompt]})


@app.route("/api/temperature_results")
def temperature_results():
    path = os.path.join(TEXTS_DIR, "temperature_results.json")
    if not os.path.exists(path):
        return jsonify({"error": "数据不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/metrics_summary")
def metrics_summary():
    path = os.path.join(METRICS_DIR, "all_metrics_summary.json")
    if not os.path.exists(path):
        return jsonify({"error": "数据不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/figures/<filename>")
def get_figure(filename):
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/api/prompts")
def get_prompts():
    return jsonify(PROMPT_TEXTS)


if __name__ == "__main__":
    print("=" * 55)
    print("  可控文本生成演示  Web Server")
    print("  访问地址: http://localhost:7860")
    print("=" * 55)
    app.run(host="0.0.0.0", port=7860, debug=False)
