#!/bin/bash
# Usage on the Colab machine: setup.sh MODEL [MODEL ...]
# Installs the model server and downloads the open models in the background. Progress: /content/setup.log
cat > /content/setup_job.sh <<'JOB'
set -e
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /content | tail -1
pip install -q -U uv
fetch() {
  uvx --from "huggingface_hub[hf_xet]" hf download "$1" --exclude 'original/*' --exclude 'metal/*' > /dev/null
  touch "/content/ready_$(basename "$1")"; echo "$(date +%T) downloaded $1"
}
for model in "$@"; do fetch "$model"; done &
uv venv -q --python 3.12 /content/venv
uv pip install -q --python /content/venv/bin/python vllm
/content/venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
touch /content/installed; echo "$(date +%T) installed"
wait
JOB
setsid nohup bash /content/setup_job.sh "$@" > /content/setup.log 2>&1 &
echo "setup started for $*"
