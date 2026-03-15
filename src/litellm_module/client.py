"""
LiteLLM Client Module

This module provides a wrapper around LiteLLM for easy integration with various LLM providers.
"""

import os
from typing import Dict, List, Optional, Any, Generator
import logging

try:
    import litellm
    from litellm import completion, acompletion
except ImportError:
    raise ImportError(
        "LiteLLM is not installed. Please install it with: pip install litellm"
    )

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LiteLLMClient:
    """
    A wrapper class for LiteLLM that provides unified access to multiple LLM providers.
    
    Supports providers like OpenAI, Anthropic, Google, Azure, AWS Bedrock, and many more.
    """
    
    def __init__(self, default_model: str = "gpt-3.5-turbo", **kwargs):
        """
        Initialize the LiteLLM client.
        
        Args:
            default_model: The default model to use for completions
            **kwargs: Additional configuration parameters
        """
        self.default_model = default_model
        self.config = kwargs
        
        # Set up LiteLLM configuration
        if 'api_base' in kwargs:
            litellm.api_base = kwargs['api_base']
        if 'api_key' in kwargs:
            litellm.api_key = kwargs['api_key']
            
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a chat completion using the specified model.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model to use (defaults to default_model)
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters for the completion
            
        Returns:
            Dictionary containing the completion response
        """
        try:
            model_to_use = model or self.default_model
            
            response = completion(
                model=model_to_use,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            return response.model_dump() if hasattr(response, 'model_dump') else dict(response)
            
        except Exception as e:
            logger.error(f"Error in chat completion: {str(e)}")
            raise
    
    async def async_chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate an async chat completion using the specified model.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model to use (defaults to default_model)
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters for the completion
            
        Returns:
            Dictionary containing the completion response
        """
        try:
            model_to_use = model or self.default_model
            
            response = await acompletion(
                model=model_to_use,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            return response.model_dump() if hasattr(response, 'model_dump') else dict(response)
            
        except Exception as e:
            logger.error(f"Error in async chat completion: {str(e)}")
            raise
    
    def stream_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Generate a streaming chat completion.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model to use (defaults to default_model)
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters for the completion
            
        Yields:
            Dictionary chunks of the streaming response
        """
        try:
            model_to_use = model or self.default_model
            
            response = completion(
                model=model_to_use,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs
            )
            
            for chunk in response:
                yield chunk.model_dump() if hasattr(chunk, 'model_dump') else dict(chunk)
                
        except Exception as e:
            logger.error(f"Error in streaming completion: {str(e)}")
            raise
    
    def get_model_info(self, model: str) -> Dict[str, Any]:
        """
        Get information about a specific model.
        
        Args:
            model: Model name to get info for
            
        Returns:
            Dictionary containing model information
        """
        try:
            # This would need to be implemented based on LiteLLM's model info capabilities
            return {
                "model": model,
                "provider": self._get_provider_from_model(model),
                "supports_streaming": True,  # Most modern models support streaming
                "supports_function_calling": "gpt" in model.lower() or "claude" in model.lower()
            }
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            return {}
    
    def _get_provider_from_model(self, model: str) -> str:
        """
        Determine the provider from the model name.
        
        Args:
            model: Model name
            
        Returns:
            Provider name
        """
        if model.startswith("gpt"):
            return "openai"
        elif model.startswith("claude"):
            return "anthropic"
        elif model.startswith("gemini"):
            return "google"
        elif "azure" in model.lower():
            return "azure"
        elif "bedrock" in model.lower():
            return "bedrock"
        else:
            return "unknown"
    
    def list_supported_models(self) -> List[str]:
        """
        Get a list of commonly supported models.
        
        Returns:
            List of model names
        """
        return [
            # OpenAI models
            "gpt-4",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            
            # Anthropic models
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
            
            # Google models
            "gemini-pro",
            "gemini-pro-vision",
            
            # Other popular models
            "llama2-70b-chat",
            "mistral-medium",
            "cohere-command"
        ]


def create_client(
    model: str = "gpt-3.5-turbo",
    api_key: Optional[str] = None,
    **kwargs
) -> LiteLLMClient:
    """
    Factory function to create a LiteLLM client.
    
    Args:
        model: Default model to use
        api_key: API key for the provider
        **kwargs: Additional configuration
        
    Returns:
        Configured LiteLLMClient instance
    """
    config = kwargs.copy()
    
    if api_key:
        config['api_key'] = api_key
    
    # Try to get API key from environment if not provided
    if 'api_key' not in config:
        if model.startswith('gpt'):
            config['api_key'] = os.getenv('OPENAI_API_KEY')
        elif model.startswith('claude'):
            config['api_key'] = os.getenv('ANTHROPIC_API_KEY')
        elif model.startswith('gemini'):
            config['api_key'] = os.getenv('GOOGLE_API_KEY')
    
    return LiteLLMClient(default_model=model, **config)