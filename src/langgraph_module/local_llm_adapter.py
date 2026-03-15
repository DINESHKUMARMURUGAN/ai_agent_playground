"""
Adapter to connect local vLLM server with LangChain/LangGraph
"""

import os
from typing import List, Optional, Any, Dict
from langchain_core.language_models.llms import LLM
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.outputs import Generation, LLMResult
import litellm


class LocalLLMAdapter(LLM):
    """
    LangChain LLM adapter for local vLLM server using LiteLLM.
    
    This allows LangGraph agents to use the local LLM server running in Docker.
    """
    
    model: str = "openai/Qwen/Qwen2.5-0.5B-Instruct"
    api_base: str = "http://localhost:8000/v1"
    temperature: float = 0.7
    max_tokens: int = 512
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set dummy API key for local server
        os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY', 'dummy-key')
        os.environ['LITELLM_LOG'] = 'ERROR'
    
    @property
    def _llm_type(self) -> str:
        """Return type of LLM."""
        return "local_vllm"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Call the local LLM with the given prompt.
        
        Args:
            prompt: The prompt to send to the LLM
            stop: Optional list of stop sequences
            run_manager: Callback manager
            **kwargs: Additional arguments
            
        Returns:
            The generated text response
        """
        try:
            response = litellm.completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                api_base=self.api_base,
                temperature=kwargs.get('temperature', self.temperature),
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
                stop=stop,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            raise RuntimeError(f"Error calling local LLM: {str(e)}")
    
    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """
        Generate responses for multiple prompts.
        
        Args:
            prompts: List of prompts
            stop: Optional stop sequences
            run_manager: Callback manager
            **kwargs: Additional arguments
            
        Returns:
            LLMResult with generations
        """
        generations = []
        for prompt in prompts:
            text = self._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
            generations.append([Generation(text=text)])
        
        return LLMResult(generations=generations)
    
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        """Return identifying parameters."""
        return {
            "model": self.model,
            "api_base": self.api_base,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def create_local_llm(
    model: str = "openai/Qwen/Qwen2.5-0.5B-Instruct",
    api_base: str = "http://localhost:8000/v1",
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> LocalLLMAdapter:
    """
    Create a LocalLLMAdapter instance.
    
    Args:
        model: Model name in LiteLLM format
        api_base: Base URL for the API
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        
    Returns:
        Configured LocalLLMAdapter instance
    """
    return LocalLLMAdapter(
        model=model,
        api_base=api_base,
        temperature=temperature,
        max_tokens=max_tokens,
    )
