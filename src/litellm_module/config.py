"""
Configuration for LiteLLM Module
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class LLMConfig:
    """Configuration class for LLM settings"""
    
    # Default model settings
    default_model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    
    # API settings
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    
    # Timeout settings
    request_timeout: int = 60
    retry_attempts: int = 3
    
    # Logging settings
    log_level: str = "INFO"
    log_requests: bool = False
    
    def __post_init__(self):
        """Post-initialization to set up environment variables"""
        if not self.api_key:
            # Try to get API key from environment based on model
            if self.default_model.startswith('gpt'):
                self.api_key = os.getenv('OPENAI_API_KEY')
            elif self.default_model.startswith('claude'):
                self.api_key = os.getenv('ANTHROPIC_API_KEY')
            elif self.default_model.startswith('gemini'):
                self.api_key = os.getenv('GOOGLE_API_KEY')


# Predefined model configurations
MODEL_CONFIGS: Dict[str, Dict] = {
    "openai": {
        "models": ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"],
        "api_key_env": "OPENAI_API_KEY",
        "supports_streaming": True,
        "supports_functions": True
    },
    "anthropic": {
        "models": ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"],
        "api_key_env": "ANTHROPIC_API_KEY", 
        "supports_streaming": True,
        "supports_functions": False
    },
    "google": {
        "models": ["gemini-pro", "gemini-pro-vision"],
        "api_key_env": "GOOGLE_API_KEY",
        "supports_streaming": True,
        "supports_functions": True
    },
    "azure": {
        "models": ["azure/gpt-4", "azure/gpt-35-turbo"],
        "api_key_env": "AZURE_API_KEY",
        "supports_streaming": True,
        "supports_functions": True
    }
}


def get_default_config() -> LLMConfig:
    """Get default configuration"""
    return LLMConfig()


def get_config_for_model(model_name: str) -> LLMConfig:
    """
    Get configuration optimized for a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        LLMConfig optimized for the model
    """
    config = LLMConfig(default_model=model_name)
    
    # Set model-specific optimizations
    if "gpt-4" in model_name:
        config.temperature = 0.7
        config.max_tokens = 4096
    elif "gpt-3.5" in model_name:
        config.temperature = 0.7
        config.max_tokens = 2048
    elif "claude" in model_name:
        config.temperature = 0.7
        config.max_tokens = 4096
    elif "gemini" in model_name:
        config.temperature = 0.9
        config.max_tokens = 2048
        
    return config