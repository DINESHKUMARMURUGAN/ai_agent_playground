#!/bin/bash

# Start script for vLLM server
set -e

echo "🚀 Starting Local LLM Server"
echo "Model: ${MODEL_NAME:-microsoft/Phi-3.5-mini-instruct}"
echo "Alias: ${MODEL_ALIAS:-phi3-mini}"
echo "Max Length: ${MAX_MODEL_LEN:-4096}"
echo "GPU Memory: ${GPU_MEMORY_UTILIZATION:-0.9}"

# Check if GPU is available
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
else
    echo "⚠️  No GPU detected - running on CPU (will be slow)"
fi

# Pre-download the model if not cached
echo "📥 Checking model cache..."
python3 -c "
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
model_name = os.getenv('MODEL_NAME', 'microsoft/Phi-3.5-mini-instruct')
print(f'Downloading {model_name} if not cached...')
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print('✅ Model cached successfully')
except Exception as e:
    print(f'❌ Error caching model: {e}')
    exit(1)
"

echo "🔥 Starting vLLM server..."
exec python3 /app/server.py