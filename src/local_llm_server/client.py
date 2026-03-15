"""
Client library for interacting with the local LLM servers
"""

import asyncio
import json
import logging
from typing import Dict, List, Optional, AsyncGenerator, Union
import aiohttp

logger = logging.getLogger(__name__)


class LocalLLMClient:
    """Client for interacting with local LLM servers through the router"""
    
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 120):
        """
        Initialize the local LLM client.
        
        Args:
            base_url: Base URL of the router service
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        
    async def get_health(self) -> Dict:
        """Get health status of all servers"""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.get(f"{self.base_url}/health") as response:
                return await response.json()
    
    async def list_models(self) -> List[Dict]:
        """List available models"""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.get(f"{self.base_url}/v1/models") as response:
                result = await response.json()
                return result.get("data", [])
    
    async def get_status(self) -> Dict:
        """Get detailed status of all servers"""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.get(f"{self.base_url}/status") as response:
                return await response.json()
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stream: bool = False,
        **kwargs
    ) -> Union[Dict, AsyncGenerator[Dict, None]]:
        """
        Generate chat completion.
        
        Args:
            messages: List of message dictionaries
            model: Specific model to use (optional, router will choose best)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            **kwargs: Additional parameters
            
        Returns:
            Response dictionary or async generator for streaming
        """
        
        request_data = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **kwargs
        }
        
        if model:
            request_data["model"] = model
        
        if stream:
            return self._stream_chat_completion(request_data)
        else:
            return await self._chat_completion(request_data)
    
    async def _chat_completion(self, request_data: Dict) -> Dict:
        """Handle non-streaming chat completion"""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(
                f"{self.base_url}/v1/chat/completions",
                json=request_data,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Request failed with status {response.status}: {error_text}")
                
                return await response.json()
    
    async def _stream_chat_completion(self, request_data: Dict) -> AsyncGenerator[Dict, None]:
        """Handle streaming chat completion"""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(
                f"{self.base_url}/v1/chat/completions",
                json=request_data,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Request failed with status {response.status}: {error_text}")
                
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        data = line[6:]  # Remove 'data: ' prefix
                        if data == '[DONE]':
                            break
                        try:
                            chunk = json.loads(data)
                            yield chunk
                        except json.JSONDecodeError:
                            continue

    async def simple_chat(self, prompt: str, model: Optional[str] = None) -> str:
        """
        Simple chat interface for quick testing.
        
        Args:
            prompt: User prompt
            model: Specific model to use
            
        Returns:
            Assistant response text
        """
        messages = [{"role": "user", "content": prompt}]
        response = await self.chat_completion(messages, model=model)
        
        if "choices" in response and len(response["choices"]) > 0:
            return response["choices"][0]["message"]["content"]
        else:
            raise Exception("Invalid response format")

    async def multi_model_comparison(self, prompt: str, models: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Compare responses from multiple models.
        
        Args:
            prompt: User prompt
            models: List of models to compare (defaults to all available)
            
        Returns:
            Dictionary mapping model names to responses
        """
        if models is None:
            available_models = await self.list_models()
            models = [m["id"] for m in available_models if m.get("healthy", True)]
        
        messages = [{"role": "user", "content": prompt}]
        results = {}
        
        # Run requests concurrently
        tasks = []
        for model in models:
            task = self.chat_completion(messages, model=model)
            tasks.append((model, task))
        
        # Collect results
        for model, task in tasks:
            try:
                response = await task
                if "choices" in response and len(response["choices"]) > 0:
                    results[model] = response["choices"][0]["message"]["content"]
                else:
                    results[model] = "Error: Invalid response format"
            except Exception as e:
                results[model] = f"Error: {str(e)}"
        
        return results


def create_local_client(base_url: str = "http://localhost:8000") -> LocalLLMClient:
    """
    Factory function to create a local LLM client.
    
    Args:
        base_url: Base URL of the router service
        
    Returns:
        LocalLLMClient instance
    """
    return LocalLLMClient(base_url=base_url)