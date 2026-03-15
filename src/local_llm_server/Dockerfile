# Use vLLM's official Docker image as base
FROM vllm/vllm-openai:latest

# Set working directory
WORKDIR /workspace

# Create model cache directory
RUN mkdir -p /workspace/model_cache
ENV HF_HOME=/workspace/model_cache

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# The vLLM image uses its own entrypoint, we just need to pass the model name
# Command will be overridden by docker-compose with proper vllm serve arguments