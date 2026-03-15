#!/bin/bash

# Management script for local LLM servers

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default models to run
DEFAULT_MODELS="phi3-mini,tinyllama,qwen-0.5b"

usage() {
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo "Commands:"
    echo "  start [models]     Start local LLM servers (default: $DEFAULT_MODELS)"
    echo "  stop              Stop all running servers"
    echo "  restart [models]  Restart servers"
    echo "  status            Show status of all servers"
    echo "  logs [service]    Show logs for specific service or all"
    echo "  build             Build Docker images"
    echo "  pull-models       Pre-download model files"
    echo "  test              Test the servers"
    echo "  clean             Clean up containers and volumes"
    echo ""
    echo "Examples:"
    echo "  $0 start                    # Start default models"
    echo "  $0 start phi3-mini          # Start only Phi-3"
    echo "  $0 start phi3-mini,qwen-0.5b # Start specific models"
    echo "  $0 status                   # Check status"
    echo "  $0 logs llm-server-phi3     # View logs"
}

check_requirements() {
    echo -e "${BLUE}🔍 Checking requirements...${NC}"
    
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}❌ Docker is required but not installed${NC}"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        echo -e "${RED}❌ Docker Compose is required but not installed${NC}"
        exit 1
    fi
    
    if ! docker info &> /dev/null; then
        echo -e "${RED}❌ Docker daemon is not running${NC}"
        exit 1
    fi
    
    # Check for NVIDIA Docker support
    if docker run --rm --gpus all nvidia/cuda:12.1-runtime-ubuntu22.04 nvidia-smi &> /dev/null; then
        echo -e "${GREEN}✅ NVIDIA Docker support detected${NC}"
    else
        echo -e "${YELLOW}⚠️  No GPU support detected - will run on CPU (slow)${NC}"
    fi
    
    echo -e "${GREEN}✅ All requirements met${NC}"
}

generate_compose_file() {
    local models="$1"
    local compose_file="docker-compose.generated.yml"
    
    echo -e "${BLUE}📝 Generating docker-compose file for models: $models${NC}"
    
    # Create a minimal compose file with selected models
    cat > "$compose_file" << 'EOF'
version: '3.8'

services:
EOF

    IFS=',' read -ra MODEL_ARRAY <<< "$models"
    for model in "${MODEL_ARRAY[@]}"; do
        case "$model" in
            "phi3-mini")
                cat >> "$compose_file" << 'EOF'
  llm-server-phi3:
    build: 
      context: .
      dockerfile: Dockerfile
    container_name: ai-agent-phi3
    ports:
      - "8001:8000"
    environment:
      - MODEL_NAME=microsoft/Phi-3.5-mini-instruct
      - MODEL_ALIAS=phi3-mini
      - MAX_MODEL_LEN=4096
      - GPU_MEMORY_UTILIZATION=0.3
      - TENSOR_PARALLEL_SIZE=1
    volumes:
      - ./model_cache:/app/model_cache
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

EOF
                ;;
            "tinyllama")
                cat >> "$compose_file" << 'EOF'
  llm-server-tinyllama:
    build: 
      context: .
      dockerfile: Dockerfile
    container_name: ai-agent-tinyllama
    ports:
      - "8002:8000"
    environment:
      - MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
      - MODEL_ALIAS=tinyllama
      - MAX_MODEL_LEN=2048
      - GPU_MEMORY_UTILIZATION=0.2
      - TENSOR_PARALLEL_SIZE=1
    volumes:
      - ./model_cache:/app/model_cache
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

EOF
                ;;
            "qwen-0.5b")
                cat >> "$compose_file" << 'EOF'
  llm-server-qwen:
    build: 
      context: .
      dockerfile: Dockerfile
    container_name: ai-agent-qwen
    ports:
      - "8003:8000"
    environment:
      - MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
      - MODEL_ALIAS=qwen-0.5b
      - MAX_MODEL_LEN=2048
      - GPU_MEMORY_UTILIZATION=0.2
      - TENSOR_PARALLEL_SIZE=1
    volumes:
      - ./model_cache:/app/model_cache
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

EOF
                ;;
        esac
    done

    # Add router if more than one model
    if [[ $(echo "$models" | tr ',' '\n' | wc -l) -gt 1 ]]; then
        cat >> "$compose_file" << 'EOF'
  llm-router:
    build:
      context: .
      dockerfile: Dockerfile.router
    container_name: ai-agent-router
    ports:
      - "8000:8000"
    environment:
      - PHI3_URL=http://llm-server-phi3:8000
      - TINYLLAMA_URL=http://llm-server-tinyllama:8000
      - QWEN_URL=http://llm-server-qwen:8000
    depends_on:
EOF
        IFS=',' read -ra MODEL_ARRAY <<< "$models"
        for model in "${MODEL_ARRAY[@]}"; do
            case "$model" in
                "phi3-mini") echo "      - llm-server-phi3" >> "$compose_file" ;;
                "tinyllama") echo "      - llm-server-tinyllama" >> "$compose_file" ;;
                "qwen-0.5b") echo "      - llm-server-qwen" >> "$compose_file" ;;
            esac
        done
        echo "    restart: unless-stopped" >> "$compose_file"
        echo "" >> "$compose_file"
    fi

    cat >> "$compose_file" << 'EOF'
volumes:
  model_cache:
    driver: local
EOF

    echo -e "${GREEN}✅ Generated $compose_file${NC}"
}

start_servers() {
    local models="${1:-$DEFAULT_MODELS}"
    
    check_requirements
    generate_compose_file "$models"
    
    echo -e "${BLUE}🚀 Starting local LLM servers...${NC}"
    echo -e "${BLUE}Models: $models${NC}"
    
    # Create model cache directory
    mkdir -p model_cache
    
    # Build and start services
    docker-compose -f docker-compose.generated.yml build --parallel
    docker-compose -f docker-compose.generated.yml up -d
    
    echo -e "${GREEN}✅ Servers starting up...${NC}"
    echo -e "${YELLOW}⏳ This may take a few minutes for first startup (downloading models)${NC}"
    
    # Show startup progress
    sleep 5
    show_status
}

stop_servers() {
    echo -e "${BLUE}🛑 Stopping all servers...${NC}"
    
    if [ -f "docker-compose.generated.yml" ]; then
        docker-compose -f docker-compose.generated.yml down
    fi
    
    # Also stop using original compose file if it exists
    if [ -f "docker-compose.yml" ]; then
        docker-compose down
    fi
    
    echo -e "${GREEN}✅ All servers stopped${NC}"
}

show_status() {
    echo -e "${BLUE}📊 Server Status:${NC}"
    
    # Check individual containers
    containers=("ai-agent-phi3" "ai-agent-tinyllama" "ai-agent-qwen" "ai-agent-router")
    
    for container in "${containers[@]}"; do
        if docker ps --format "table {{.Names}}" | grep -q "$container"; then
            echo -e "${GREEN}✅ $container: Running${NC}"
        elif docker ps -a --format "table {{.Names}}" | grep -q "$container"; then
            echo -e "${RED}❌ $container: Stopped${NC}"
        else
            echo -e "${YELLOW}⚪ $container: Not created${NC}"
        fi
    done
    
    echo ""
    echo -e "${BLUE}🌐 Endpoints:${NC}"
    echo "  Router:    http://localhost:8000"
    echo "  Phi-3:     http://localhost:8001"  
    echo "  TinyLlama: http://localhost:8002"
    echo "  Qwen:      http://localhost:8003"
    
    # Test connectivity
    echo ""
    echo -e "${BLUE}🔗 Connectivity Test:${NC}"
    
    endpoints=("8000" "8001" "8002" "8003")
    for port in "${endpoints[@]}"; do
        if curl -s "http://localhost:$port/health" &> /dev/null; then
            echo -e "${GREEN}✅ Port $port: Accessible${NC}"
        else
            echo -e "${RED}❌ Port $port: Not accessible${NC}"
        fi
    done
}

show_logs() {
    local service="$1"
    
    if [ -z "$service" ]; then
        echo -e "${BLUE}📋 Showing logs for all services:${NC}"
        if [ -f "docker-compose.generated.yml" ]; then
            docker-compose -f docker-compose.generated.yml logs --tail=50 -f
        fi
    else
        echo -e "${BLUE}📋 Showing logs for $service:${NC}"
        docker logs --tail=50 -f "$service" 2>/dev/null || \
        docker-compose -f docker-compose.generated.yml logs --tail=50 -f "$service"
    fi
}

build_images() {
    echo -e "${BLUE}🔨 Building Docker images...${NC}"
    
    if [ -f "docker-compose.generated.yml" ]; then
        docker-compose -f docker-compose.generated.yml build --parallel --no-cache
    else
        # Build with default compose file
        docker-compose build --parallel --no-cache
    fi
    
    echo -e "${GREEN}✅ Images built successfully${NC}"
}

pull_models() {
    echo -e "${BLUE}📥 Pre-downloading model files...${NC}"
    
    # Create a temporary container to download models
    docker run --rm -v "$(pwd)/model_cache:/models" \
        python:3.11-slim bash -c "
        pip install transformers torch huggingface_hub
        python -c '
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

models = [
    \"microsoft/Phi-3.5-mini-instruct\",
    \"TinyLlama/TinyLlama-1.1B-Chat-v1.0\", 
    \"Qwen/Qwen2.5-0.5B-Instruct\"
]

for model_name in models:
    print(f\"Downloading {model_name}...\")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=\"/models\", trust_remote_code=True)
        print(f\"✅ {model_name} downloaded\")
    except Exception as e:
        print(f\"❌ Error downloading {model_name}: {e}\")
'"
    
    echo -e "${GREEN}✅ Model download completed${NC}"
}

test_servers() {
    echo -e "${BLUE}🧪 Testing servers...${NC}"
    
    # Test router endpoint
    if curl -s http://localhost:8000/health &> /dev/null; then
        echo -e "${GREEN}✅ Router health check passed${NC}"
        
        # Test a simple chat completion
        response=$(curl -s -X POST http://localhost:8000/v1/chat/completions \
            -H "Content-Type: application/json" \
            -d '{
                "messages": [{"role": "user", "content": "Hello! Say hello back in exactly 3 words."}],
                "max_tokens": 50
            }' | jq -r '.choices[0].message.content' 2>/dev/null)
        
        if [ -n "$response" ] && [ "$response" != "null" ]; then
            echo -e "${GREEN}✅ Chat completion test passed${NC}"
            echo -e "${BLUE}Response: $response${NC}"
        else
            echo -e "${RED}❌ Chat completion test failed${NC}"
        fi
    else
        echo -e "${RED}❌ Router health check failed${NC}"
    fi
    
    # Test individual endpoints
    for port in 8001 8002 8003; do
        if curl -s "http://localhost:$port/health" &> /dev/null; then
            echo -e "${GREEN}✅ Port $port health check passed${NC}"
        else
            echo -e "${YELLOW}⚠️  Port $port not accessible (may not be running)${NC}"
        fi
    done
}

clean_up() {
    echo -e "${BLUE}🧹 Cleaning up...${NC}"
    
    stop_servers
    
    # Remove generated compose file
    rm -f docker-compose.generated.yml
    
    # Clean up Docker
    docker system prune -f
    
    echo -e "${GREEN}✅ Cleanup completed${NC}"
}

# Main command handling
case "${1:-}" in
    start)
        start_servers "$2"
        ;;
    stop)
        stop_servers
        ;;
    restart)
        stop_servers
        start_servers "$2"
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs "$2"
        ;;
    build)
        build_images
        ;;
    pull-models)
        pull_models
        ;;
    test)
        test_servers
        ;;
    clean)
        clean_up
        ;;
    *)
        usage
        exit 1
        ;;
esac