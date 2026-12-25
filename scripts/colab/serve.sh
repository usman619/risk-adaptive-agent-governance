#!/bin/bash
# Usage on the Colab machine: serve.sh LAYOUT
#   large    gpt-oss-120b, with the checker if the card has 96 GB     (80 GB or more)
#   qwen     Qwen, with the checker if there is room                  (40 GB or more)
#   small    gpt-oss-20b, with the checker if there is room           (24 GB or more)
set -u
export HF_HUB_OFFLINE=1
GPT="--enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss"
QWEN="--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3"
SIZE=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

start() {  # port, share of GPU memory, model, options
  local port=$1 share=$2 model=$3; shift 3
  setsid nohup /content/venv/bin/vllm serve "$model" --port "$port" --gpu-memory-utilization "$share" \
    --max-model-len 32768 --enable-prefix-caching "$@" > "/content/serve_$port.log" 2>&1 &
  for _ in $(seq 180); do  # one at a time: vLLM measures the free memory while it starts
    curl -sf "localhost:$port/health" > /dev/null && { echo "$model ready on $port"; return; }
    kill -0 $! 2> /dev/null || break
    sleep 5
  done
  echo "$model did not start"; tail -25 "/content/serve_$port.log"; exit 1
}

pkill -f "vllm serve"; sleep 5
case $1 in
  large)
    if [ "$SIZE" -gt 90000 ]; then
      start 8001 0.19 openai/gpt-oss-safeguard-20b $GPT --max-num-seqs 16
      start 8000 0.74 openai/gpt-oss-120b $GPT --max-num-seqs 48
    else  # 80 GB: the checker does not fit next to the large model
      start 8000 0.93 openai/gpt-oss-120b $GPT --max-num-seqs 48
    fi ;;
  qwen)
    if [ "$SIZE" -gt 70000 ]; then
      start 8001 0.21 openai/gpt-oss-safeguard-20b $GPT --max-num-seqs 16
      share=0.70
    else
      share=0.98
    fi
    export VLLM_USE_RUST_FRONTEND=1  # needed for the Qwen tool format; it does not know the gpt-oss one
    start 8000 $share Qwen/Qwen3.8-27B-FP8 $QWEN --language-model-only --max-num-seqs 40 ;;
  small)
    if [ "$SIZE" -gt 38000 ]; then
      start 8001 0.44 openai/gpt-oss-safeguard-20b $GPT --max-num-seqs 16
      start 8002 0.48 openai/gpt-oss-20b $GPT --max-num-seqs 48
    else
      start 8002 0.92 openai/gpt-oss-20b $GPT --max-num-seqs 32
    fi ;;
esac
