"""
Configuration and model specifications for local LLM servers
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import os


@dataclass
class ModelConfig:
    """Configuration for a specific model"""
    name: str
    alias: str
    max_model_len: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    description: str
    priority: int  # Lower number = higher priority
    port: int
    estimated_memory_gb: float


# Small model configurations optimized for AI agent development
SMALL_MODELS = {
    "phi3-mini": ModelConfig(
        name="microsoft/Phi-3.5-mini-instruct",
        alias="phi3-mini",
        max_model_len=4096,
        gpu_memory_utilization=0.3,
        tensor_parallel_size=1,
        description="Microsoft Phi-3.5 Mini (3.8B) - Best balance of speed and quality",
        priority=1,
        port=8001,
        estimated_memory_gb=8.0
    ),
    
    "tinyllama": ModelConfig(
        name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
        alias="tinyllama",
        max_model_len=2048,
        gpu_memory_utilization=0.2,
        tensor_parallel_size=1,
        description="TinyLlama (1.1B) - Fastest responses, good for simple tasks",
        priority=3,
        port=8002,
        estimated_memory_gb=3.0
    ),
    
    "qwen-0.5b": ModelConfig(
        name="Qwen/Qwen2.5-0.5B-Instruct",
        alias="qwen-0.5b", 
        max_model_len=2048,
        gpu_memory_utilization=0.2,
        tensor_parallel_size=1,
        description="Qwen2.5 (0.5B) - Ultra lightweight, very fast",
        priority=2,
        port=8003,
        estimated_memory_gb=2.0
    ),
    
    # Additional models that can be enabled
    "stable-code": ModelConfig(
        name="stabilityai/stable-code-instruct-3b",
        alias="stable-code",
        max_model_len=4096,
        gpu_memory_utilization=0.3,
        tensor_parallel_size=1,
        description="StableCode (3B) - Specialized for code generation",
        priority=4,
        port=8004,
        estimated_memory_gb=6.0
    ),
    
    "phi2": ModelConfig(
        name="microsoft/phi-2", 
        alias="phi2",
        max_model_len=2048,
        gpu_memory_utilization=0.25,
        tensor_parallel_size=1,
        description="Microsoft Phi-2 (2.7B) - Good for reasoning tasks",
        priority=5,
        port=8005,
        estimated_memory_gb=5.0
    )
}


# Model capabilities matrix
MODEL_CAPABILITIES = {
    "phi3-mini": {
        "chat": True,
        "reasoning": True,
        "code": True,
        "math": True,
        "creative": True,
        "speed": "medium",
        "quality": "high"
    },
    "tinyllama": {
        "chat": True,
        "reasoning": False,
        "code": False, 
        "math": False,
        "creative": True,
        "speed": "very_fast",
        "quality": "medium"
    },
    "qwen-0.5b": {
        "chat": True,
        "reasoning": True,
        "code": True,
        "math": False,
        "creative": False,
        "speed": "very_fast", 
        "quality": "medium"
    },
    "stable-code": {
        "chat": False,
        "reasoning": False,
        "code": True,
        "math": False,
        "creative": False,
        "speed": "medium",
        "quality": "high"
    },
    "phi2": {
        "chat": True,
        "reasoning": True,
        "code": True,
        "math": True,
        "creative": False,
        "speed": "fast",
        "quality": "medium"
    }
}


def get_model_config(model_alias: str) -> Optional[ModelConfig]:
    """Get configuration for a specific model"""
    return SMALL_MODELS.get(model_alias)


def get_all_model_configs() -> Dict[str, ModelConfig]:
    """Get all model configurations"""
    return SMALL_MODELS.copy()


def get_models_by_capability(capability: str) -> List[str]:
    """Get models that support a specific capability"""
    models = []
    for model_alias, caps in MODEL_CAPABILITIES.items():
        if caps.get(capability, False):
            models.append(model_alias)
    return models


def estimate_total_memory_usage(models: List[str]) -> float:
    """Estimate total GPU memory usage for a list of models"""
    total = 0.0
    for model_alias in models:
        if model_alias in SMALL_MODELS:
            total += SMALL_MODELS[model_alias].estimated_memory_gb
    return total


def recommend_models_for_gpu(gpu_memory_gb: float) -> List[str]:
    """Recommend which models can run on a given GPU memory"""
    recommended = []
    
    # Sort models by priority and memory usage
    sorted_models = sorted(
        SMALL_MODELS.items(),
        key=lambda x: (x[1].priority, x[1].estimated_memory_gb)
    )
    
    used_memory = 0.0
    for model_alias, config in sorted_models:
        if used_memory + config.estimated_memory_gb <= gpu_memory_gb * 0.8:  # Leave 20% buffer
            recommended.append(model_alias)
            used_memory += config.estimated_memory_gb
    
    return recommended


# Environment variable helpers
def get_model_env_vars(model_alias: str) -> Dict[str, str]:
    """Get environment variables for a specific model"""
    config = get_model_config(model_alias)
    if not config:
        return {}
    
    return {
        "MODEL_NAME": config.name,
        "MODEL_ALIAS": config.alias,
        "MAX_MODEL_LEN": str(config.max_model_len),
        "GPU_MEMORY_UTILIZATION": str(config.gpu_memory_utilization),
        "TENSOR_PARALLEL_SIZE": str(config.tensor_parallel_size)
    }


# Docker compose generation helpers
def generate_docker_service(model_alias: str) -> Dict:
    """Generate docker-compose service configuration for a model"""
    config = get_model_config(model_alias)
    if not config:
        return {}
    
    env_vars = get_model_env_vars(model_alias)
    
    return {
        "build": {
            "context": ".",
            "dockerfile": "Dockerfile"
        },
        "container_name": f"ai-agent-{model_alias}",
        "ports": [f"{config.port}:8000"],
        "environment": env_vars,
        "volumes": ["./model_cache:/app/model_cache"],
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "count": 1,
                            "capabilities": ["gpu"]
                        }
                    ]
                }
            }
        },
        "restart": "unless-stopped"
    }