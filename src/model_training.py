"""
模型训练脚本
在古诗词数据集上微调 GPT-2 中文模型
"""

import os
import sys
import json
import math
import time
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    PRETRAINED_MODEL, FINETUNED_MODEL_DIR,
    TRAIN_FILE, VALID_FILE,
    TRAIN_CONFIG, MAX_SEQ_LENGTH,
    MODEL_DIR, METRICS_DIR,
)


class PoetryDataset(Dataset):
    """古诗词数据集"""

    def __init__(self, file_path, tokenizer, max_length=MAX_SEQ_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        for line in lines:
            encoding = tokenizer(
                line,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].squeeze()
            attention_mask = encoding["attention_mask"].squeeze()
            # 语言模型标签：与 input_ids 相同，pad 位置置为 -100
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def compute_perplexity(model, dataloader, device):
    """计算验证集困惑度"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            # 统计有效 token 数
            valid_tokens = (labels != -100).sum().item()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    perplexity = math.exp(avg_loss)
    return perplexity, avg_loss


def train_model():
    """主训练函数"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(FINETUNED_MODEL_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[训练设备] {device}")

    # 加载 tokenizer 和预训练模型
    print(f"[加载预训练模型] {PRETRAINED_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
    model = AutoModelForCausalLM.from_pretrained(PRETRAINED_MODEL)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    # 构建数据集
    print("[构建数据集] ...")
    train_dataset = PoetryDataset(TRAIN_FILE, tokenizer)
    valid_dataset = PoetryDataset(VALID_FILE, tokenizer)
    print(f"  训练集大小: {len(train_dataset)}")
    print(f"  验证集大小: {len(valid_dataset)}")

    cfg = TRAIN_CONFIG
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    # 优化器与学习率调度
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    total_steps = len(train_loader) * cfg["num_epochs"] // cfg["gradient_accumulation_steps"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=total_steps,
    )

    # 计算微调前的基线困惑度
    print("\n[计算微调前基线困惑度] ...")
    baseline_ppl, baseline_loss = compute_perplexity(model, valid_loader, device)
    print(f"  基线 PPL = {baseline_ppl:.2f}  Loss = {baseline_loss:.4f}")

    # 训练循环
    training_history = {
        "epoch_train_loss": [],
        "epoch_valid_ppl": [],
        "epoch_valid_loss": [],
        "baseline_ppl": baseline_ppl,
        "step_losses": [],
    }

    best_ppl = float("inf")
    global_step = 0

    print(f"\n[开始训练] epochs={cfg['num_epochs']} batch={cfg['batch_size']} lr={cfg['learning_rate']}")
    print("=" * 60)

    for epoch in range(cfg["num_epochs"]):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / cfg["gradient_accumulation_steps"]
            loss.backward()
            epoch_loss += outputs.loss.item()

            if (step + 1) % cfg["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % cfg["logging_steps"] == 0:
                    avg_loss = epoch_loss / (step + 1)
                    training_history["step_losses"].append({
                        "step": global_step,
                        "loss": avg_loss,
                    })

        # 每轮结束计算验证困惑度
        avg_train_loss = epoch_loss / len(train_loader)
        valid_ppl, valid_loss = compute_perplexity(model, valid_loader, device)
        elapsed = time.time() - epoch_start

        training_history["epoch_train_loss"].append(avg_train_loss)
        training_history["epoch_valid_ppl"].append(valid_ppl)
        training_history["epoch_valid_loss"].append(valid_loss)

        print(f"Epoch {epoch+1}/{cfg['num_epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Valid PPL: {valid_ppl:.2f} | "
              f"Valid Loss: {valid_loss:.4f} | "
              f"Time: {elapsed:.1f}s")

        # 保存最优模型
        if valid_ppl < best_ppl:
            best_ppl = valid_ppl
            model.save_pretrained(FINETUNED_MODEL_DIR)
            tokenizer.save_pretrained(FINETUNED_MODEL_DIR)
            print(f"  --> 保存最优模型 (PPL={best_ppl:.2f})")

    print("=" * 60)
    print(f"\n[训练完成] 最优验证 PPL = {best_ppl:.2f}")
    print(f"  模型已保存至: {FINETUNED_MODEL_DIR}")

    # 保存训练历史
    training_history["best_ppl"] = best_ppl
    training_history["model_info"] = {
        "pretrained_model": PRETRAINED_MODEL,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "device": str(device),
    }
    history_file = os.path.join(METRICS_DIR, "training_history.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(training_history, f, ensure_ascii=False, indent=2)
    print(f"  训练历史已保存: {history_file}")

    return training_history


if __name__ == "__main__":
    train_model()
