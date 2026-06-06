#!/bin/bash
# 启动 Web 演示服务器
# 用法: bash start_demo.sh

set -e
cd "$(dirname "$0")"

PYTHON=/home/lsr/anaconda3/envs/badmintion/bin/python

echo "=============================="
echo "  可控文本生成 Web 演示"
echo "  http://localhost:7860"
echo "=============================="

# 检查端口是否已占用
if lsof -ti:7860 >/dev/null 2>&1; then
  echo "[提示] 7860 端口已被占用，正在关闭旧进程..."
  kill $(lsof -ti:7860) 2>/dev/null || true
  sleep 1
fi

TOKENIZERS_PARALLELISM=false $PYTHON src/web_server.py
