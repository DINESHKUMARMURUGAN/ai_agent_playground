"""
Router service for load balancing between multiple local LLM servers
"""

import os
import asyncio
import random
from typing import Dict, List, Optional
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import httpx

app = FastAPI(
    title="Local LLM Router",
    description="Load balancer and router for multiple local LLM servers",
    version="1.0.0"
)

# Model server configurations
SERVERS = {
    "phi3-mini": {
        "url": os.getenv("PHI3_URL", "http://localhost:8001"),
        "priority": 1,
        "max_tokens": 4096,
        "description": "Microsoft Phi-3.5 Mini (3.8B) - Best balance of speed and quality"
    },
    "tinyllama": {
        "url": os.getenv("TINYLLAMA_URL", "http://localhost:8002"), 
        "priority": 3,
        "max_tokens": 2048,
        "description": "TinyLlama (1.1B) - Fastest responses, good for simple tasks"
    },
    "qwen-0.5b": {
        "url": os.getenv("QWEN_URL", "http://localhost:8003"),
        "priority": 2,  
        "max_tokens": 2048,
        "description": "Qwen2.5 (0.5B) - Ultra lightweight, very fast"
    }
}

# Health tracking
server_health = {model: True for model in SERVERS.keys()}

async def check_server_health():
    """Periodically check server health"""
    while True:
        for model, config in SERVERS.items():
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    response = await client.get(f"{config['url']}/health")
                    server_health[model] = response.status_code == 200
            except:
                server_health[model] = False
        
        await asyncio.sleep(30)  # Check every 30 seconds

@app.on_event("startup")
async def startup_event():
    """Start health checking task"""
    asyncio.create_task(check_server_health())

def select_best_server(request_data: dict) -> Optional[str]:
    """Select the best available server based on request and health"""
    
    # If model is specified, try to use it
    if "model" in request_data and request_data["model"] in SERVERS:
        model = request_data["model"]
        if server_health.get(model, False):
            return model
    
    # Otherwise, select best healthy server by priority
    healthy_servers = [
        (model, config) for model, config in SERVERS.items() 
        if server_health.get(model, False)
    ]
    
    if not healthy_servers:
        return None
    
    # Sort by priority (lower number = higher priority)
    healthy_servers.sort(key=lambda x: x[1]["priority"])
    return healthy_servers[0][0]

@app.get("/health")
async def health_check():
    """Overall health check"""
    healthy_count = sum(server_health.values())
    total_count = len(SERVERS)
    
    return {
        "status": "healthy" if healthy_count > 0 else "unhealthy",
        "servers": {
            model: "healthy" if healthy else "unhealthy" 
            for model, healthy in server_health.items()
        },
        "healthy_servers": healthy_count,
        "total_servers": total_count
    }

@app.get("/v1/models")
async def list_models():
    """List all available models"""
    models = []
    for model_id, config in SERVERS.items():
        models.append({
            "id": model_id,
            "object": "model", 
            "created": 1640000000,
            "owned_by": "local",
            "description": config["description"],
            "healthy": server_health.get(model_id, False)
        })
    
    return {"object": "list", "data": models}

@app.get("/status")
async def detailed_status():
    """Detailed status of all servers"""
    status = {}
    
    for model, config in SERVERS.items():
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{config['url']}/health")
                if response.status_code == 200:
                    server_status = await response.json()
                    status[model] = {
                        "healthy": True,
                        "url": config["url"],
                        "priority": config["priority"],
                        "max_tokens": config["max_tokens"],
                        "description": config["description"],
                        "server_info": server_status
                    }
                else:
                    status[model] = {
                        "healthy": False,
                        "url": config["url"],
                        "error": f"HTTP {response.status_code}"
                    }
        except Exception as e:
            status[model] = {
                "healthy": False,
                "url": config["url"], 
                "error": str(e)
            }
    
    return status

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """Route chat completion requests"""
    try:
        request_data = await request.json()
        
        # Select best server
        selected_model = select_best_server(request_data)
        if not selected_model:
            raise HTTPException(status_code=503, detail="No healthy servers available")
        
        server_url = SERVERS[selected_model]["url"]
        
        # Forward request to selected server
        async with httpx.AsyncClient(timeout=120.0) as client:
            
            # Check if streaming
            is_streaming = request_data.get("stream", False)
            
            if is_streaming:
                # Handle streaming response
                async with client.stream(
                    "POST",
                    f"{server_url}/v1/chat/completions",
                    json=request_data,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status_code != 200:
                        raise HTTPException(
                            status_code=response.status_code,
                            detail=f"Upstream server error: {response.text}"
                        )
                    
                    async def stream_generator():
                        async for chunk in response.aiter_text():
                            yield chunk
                    
                    return StreamingResponse(
                        stream_generator(),
                        media_type="text/plain"
                    )
            else:
                # Handle regular response
                response = await client.post(
                    f"{server_url}/v1/chat/completions",
                    json=request_data,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code != 200:
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"Upstream server error: {response.text}"
                    )
                
                result = response.json()
                
                # Add router metadata
                if "choices" in result and len(result["choices"]) > 0:
                    result["router_info"] = {
                        "selected_model": selected_model,
                        "server_url": server_url,
                        "description": SERVERS[selected_model]["description"]
                    }
                
                return result
                
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Router error: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with basic info"""
    return {
        "service": "Local LLM Router",
        "version": "1.0.0",
        "available_models": list(SERVERS.keys()),
        "healthy_servers": sum(server_health.values()),
        "endpoints": {
            "health": "/health",
            "models": "/v1/models", 
            "status": "/status",
            "chat": "/v1/chat/completions"
        }
    }