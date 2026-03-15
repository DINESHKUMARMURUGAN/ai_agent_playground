"""
Simple test server using transformers directly (CPU-friendly)
"""

import os
import logging
from typing import Dict, List
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Simple LLM Test Server")

# Global variables for model
model = None
tokenizer = None

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    max_tokens: int = 100
    temperature: float = 0.7

@app.on_event("startup")
async def load_model():
    """Load the model on startup"""
    global model, tokenizer
    
    model_name = os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    logger.info(f"Loading model: {model_name}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir="/app/model_cache",
            trust_remote_code=True
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir="/app/model_cache",
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        
        # Ensure we have a pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        logger.info("Model loaded successfully!")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy" if model is not None else "loading",
        "model": os.getenv("MODEL_ALIAS", "unknown")
    }

@app.get("/v1/models")
async def list_models():
    """List available models"""
    return {
        "object": "list",
        "data": [
            {
                "id": os.getenv("MODEL_ALIAS", "tinyllama"),
                "object": "model",
                "created": 1640000000,
                "owned_by": "local"
            }
        ]
    }

@app.post("/v1/chat/completions")
async def chat_completion(request: ChatRequest):
    """Handle chat completion requests"""
    if model is None or tokenizer is None:
        return {"error": "Model not loaded yet"}
    
    try:
        # Format the prompt from messages
        prompt = ""
        for msg in request.messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<|system|>\n{content}</s>\n"
            elif role == "user":
                prompt += f"<|user|>\n{content}</s>\n"
            elif role == "assistant":
                prompt += f"<|assistant|>\n{content}</s>\n"
        prompt += "<|assistant|>\n"
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        
        # Generate
        logger.info(f"Generating response with max_tokens={request.max_tokens}")
        with model.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        response_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        return {
            "id": "test-1",
            "object": "chat.completion",
            "created": 1640000000,
            "model": os.getenv("MODEL_ALIAS", "tinyllama"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text.strip()
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": inputs['input_ids'].shape[1],
                "completion_tokens": len(outputs[0]) - inputs['input_ids'].shape[1],
                "total_tokens": len(outputs[0])
            }
        }
        
    except Exception as e:
        logger.error(f"Error in chat completion: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)