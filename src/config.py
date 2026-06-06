"""
项目配置文件
可控文本生成与模型行为分析
"""

import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORT_DIR = os.path.join(BASE_DIR, "report")

TEXTS_DIR = os.path.join(RESULTS_DIR, "texts")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# ========== 模型配置 ==========
PRETRAINED_MODEL = "uer/gpt2-chinese-cluecorpussmall"
FINETUNED_MODEL_DIR = os.path.join(MODEL_DIR, "gpt2_chinese_poetry")

# ========== 数据配置 ==========
TRAIN_FILE = os.path.join(DATA_DIR, "train.txt")
VALID_FILE = os.path.join(DATA_DIR, "valid.txt")
RAW_DATA_FILE = os.path.join(DATA_DIR, "poetry_raw.txt")
MAX_SEQ_LENGTH = 128
TRAIN_RATIO = 0.9

# ========== 训练配置 ==========
TRAIN_CONFIG = {
    "num_epochs": 5,
    "batch_size": 8,
    "learning_rate": 5e-5,
    "warmup_steps": 100,
    "weight_decay": 0.01,
    "save_steps": 500,
    "logging_steps": 50,
    "gradient_accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "seed": 42,
}

# ========== 生成实验配置 ==========
# 测试用提示词（古诗风格）
PROMPT_TEXTS = [
    "春风又绿江南岸，",
    "床前明月光，",
    "山重水复疑无路，",
    "举头望明月，",
    "白日依山尽，",
]

# 采样策略对比实验
SAMPLING_STRATEGIES = {
    "greedy": {
        "do_sample": False,
        "num_beams": 1,
        "description": "贪婪搜索",
    },
    "beam_search_3": {
        "do_sample": False,
        "num_beams": 3,
        "description": "束搜索(beam=3)",
    },
    "beam_search_5": {
        "do_sample": False,
        "num_beams": 5,
        "description": "束搜索(beam=5)",
    },
    "random_topk": {
        "do_sample": True,
        "top_k": 50,
        "temperature": 1.0,
        "description": "随机采样(Top-K=50)",
    },
    "random_topp": {
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 1.0,
        "description": "随机采样(Top-P=0.9)",
    },
    "random_topk_topp": {
        "do_sample": True,
        "top_k": 50,
        "top_p": 0.9,
        "temperature": 1.0,
        "description": "随机采样(Top-K+Top-P)",
    },
}

# 温度参数实验
TEMPERATURE_VALUES = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0]

# 通用生成配置
GENERATION_CONFIG = {
    "max_new_tokens": 60,
    "repetition_penalty": 1.1,
    "pad_token_id": 0,
}

# 每个配置生成的样本数（用于多样性评估）
NUM_SAMPLES_PER_CONFIG = 5
