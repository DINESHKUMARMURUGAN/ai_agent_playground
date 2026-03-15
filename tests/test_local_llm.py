#!/usr/bin/env python3
"""
Quick test script for local vLLM server using LiteLLM
Usage: python test_local_llm.py
"""

import os
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

import sys
sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.litellm_module.client import LiteLLMClient

def test_local_server():
    """Quick test of local vLLM server"""
    print("Testing local vLLM server on http://localhost:8000...")
    print("-" * 60)
    
    # Create client for local server
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    # Test 1: Simple question
    print("\n✨ Test 1: Simple Question")
    messages = [{"role": "user", "content": "What is 2+2?"}]
    response = client.chat_completion(messages=messages, max_tokens=50)
    print(f"Q: What is 2+2?")
    print(f"A: {response['choices'][0]['message']['content']}")
    
    # Test 2: Code generation
    print("\n✨ Test 2: Code Generation")
    messages = [{"role": "user", "content": "Write a Python function to add two numbers"}]
    response = client.chat_completion(messages=messages, max_tokens=150)
    print(f"Q: Write a Python function to add two numbers")
    print(f"A: {response['choices'][0]['message']['content']}")
    
    # Test 3: Streaming
    print("\n✨ Test 3: Streaming Response")
    messages = [{"role": "user", "content": "List 3 benefits of using Docker"}]
    print(f"Q: List 3 benefits of using Docker")
    print(f"A: ", end="", flush=True)
    for chunk in client.stream_completion(messages=messages, max_tokens=100):
        if 'choices' in chunk and len(chunk['choices']) > 0:
            delta = chunk['choices'][0].get('delta', {})
            if 'content' in delta:
                print(delta['content'], end='', flush=True)
    print("\n")
    
    print("-" * 60)
    print("✅ All tests completed successfully!")
    print("\nYour local LLM server is working with LiteLLM! 🎉")

if __name__ == "__main__":
    try:
        test_local_server()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure your local server is running:")
        print("  cd src/local_llm_server")
        print("  docker-compose -f docker-compose-single.yml up -d")
        sys.exit(1)
