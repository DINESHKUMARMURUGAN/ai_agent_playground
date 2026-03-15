"""
vLLM Server with FastAPI for local model serving
"""

import os
import asyncio
import logging
from typing import Dict, List, Optional, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
from vllm.utils import random_uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global engine instance
engine = None

class ChatCompletionRequest(BaseModel):
    messages: List[Dict[str, str]]
    model: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=512, gt=0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    stream: bool = False


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict]
    usage: Dict[str, int]


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[Dict]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup the vLLM engine"""
    global engine
    
    # Get model configuration from environment
    model_name = os.getenv("MODEL_NAME", "microsoft/Phi-3.5-mini-instruct")
    model_alias = os.getenv("MODEL_ALIAS", "phi3-mini")
    max_model_len = int(os.getenv("MAX_MODEL_LEN", "4096"))
    gpu_memory_utilization = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.9"))
    tensor_parallel_size = int(os.getenv("TENSOR_PARALLEL_SIZE", "1"))
    
    logger.info(f"Initializing vLLM engine with model: {model_name}")
    
    # Configure engine arguments
    engine_args = AsyncEngineArgs(
        model=model_name,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        enforce_eager=True,  # Better for small models
    )
    
    try:
        # Initialize the engine
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("vLLM engine initialized successfully")
        
        # Store model info in app state
        app.state.model_name = model_name
        app.state.model_alias = model_alias
        
    except Exception as e:
        logger.error(f"Failed to initialize vLLM engine: {e}")
        raise
    
    yield
    
    # Cleanup
    if engine:
        # vLLM doesn't have explicit cleanup, but we can log
        logger.info("Shutting down vLLM engine")


app = FastAPI(
    title="Local LLM Server",
    description="vLLM-powered local model server for AI agent development",
    version="1.0.0",
    lifespan=lifespan
)


def format_messages_for_model(messages: List[Dict[str, str]], model_name: str) -> str:
    """Format messages according to the model's chat template"""
    
    if "phi" in model_name.lower():
        # Phi-3 format
        formatted = "<|system|>\nYou are a helpful AI assistant.<|end|>\n"
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                formatted += f"<|user|>\n{content}<|end|>\n"
            elif role == "assistant":
                formatted += f"<|assistant|>\n{content}<|end|>\n"
            elif role == "system":
                formatted = f"<|system|>\n{content}<|end|>\n" + formatted[formatted.find("<|user|>"):]
        formatted += "<|assistant|>\n"
        return formatted
    
    elif "tinyllama" in model_name.lower():
        # TinyLlama format
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                formatted += f"<|system|>\n{content}</s>\n"
            elif role == "user":
                formatted += f"<|user|>\n{content}</s>\n"
            elif role == "assistant":
                formatted += f"<|assistant|>\n{content}</s>\n"
        formatted += "<|assistant|>\n"
        return formatted
    
    elif "qwen" in model_name.lower():
        # Qwen format
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        formatted += "<|im_start|>assistant\n"
        return formatted
    
    else:
        # Generic format - just concatenate
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            formatted += f"{role.title()}: {content}\n"
        formatted += "Assistant: "
        return formatted


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model": getattr(app.state, 'model_alias', 'unknown')}


@app.get("/v1/models")
async def list_models():
    """List available models"""
    model_alias = getattr(app.state, 'model_alias', 'unknown')
    return {
        "object": "list",
        "data": [
            {
                "id": model_alias,
                "object": "model",
                "created": 1640000000,
                "owned_by": "local"
            }
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """Handle chat completion requests"""
    if not engine:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Format messages for the model
        prompt = format_messages_for_model(request.messages, app.state.model_name)
        
        # Configure sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
        )
        
        # Generate request ID
        request_id = random_uuid()
        
        if request.stream:
            # Streaming response
            return StreamingResponse(
                stream_chat_completion(request_id, prompt, sampling_params),
                media_type="text/plain"
            )
        else:
            # Non-streaming response
            results = []
            async for result in engine.generate(prompt, sampling_params, request_id):
                results.append(result)
            
            final_output = results[-1].outputs[0]
            
            response = ChatCompletionResponse(
                id=request_id,
                created=1640000000,  # Timestamp
                model=app.state.model_alias,
                choices=[
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": final_output.text
                        },
                        "finish_reason": "stop" if final_output.finish_reason else "length"
                    }
                ],
                usage={
                    "prompt_tokens": len(results[0].prompt_token_ids),
                    "completion_tokens": len(final_output.token_ids),
                    "total_tokens": len(results[0].prompt_token_ids) + len(final_output.token_ids)
                }
            )
            
            return response
            
    except Exception as e:
        logger.error(f"Error in chat completion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def stream_chat_completion(request_id: str, prompt: str, sampling_params: SamplingParams):
    """Stream chat completion response"""
    try:
        async for result in engine.generate(prompt, sampling_params, request_id):
            if result.outputs:
                output = result.outputs[0]
                chunk = ChatCompletionChunk(
                    id=request_id,
                    created=1640000000,
                    model=app.state.model_alias,
                    choices=[
                        {
                            "index": 0,
                            "delta": {
                                "content": output.text
                            },
                            "finish_reason": output.finish_reason
                        }
                    ]
                )
                yield f"data: {chunk.json()}\n\n"
        
        # Send final chunk
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"Error in streaming: {e}")
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "internal_error"
            }
        }
        yield f"data: {error_chunk}\n\n"


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )