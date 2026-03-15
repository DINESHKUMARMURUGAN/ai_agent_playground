"""
Example of using LiteLLM to connect to local vLLM server

This demonstrates how to use the LiteLLM package to interact with
the local LLM server running on localhost:8000
"""

import asyncio
import os
from src.litellm_module.client import LiteLLMClient

# Set a dummy API key for local server (required by LiteLLM)
os.environ['OPENAI_API_KEY'] = 'dummy-key-for-local-server'

# Suppress LiteLLM verbose logging
os.environ['LITELLM_LOG'] = 'ERROR'
import litellm
litellm.suppress_debug_info = True
litellm.set_verbose = False


def basic_local_chat():
    """Basic chat with local vLLM server"""
    print("=== Basic Local LLM Chat ===")
    
    # Create client configured for local vLLM server
    # Use "openai/" prefix to tell LiteLLM to use OpenAI-compatible endpoint
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    messages = [
        {"role": "user", "content": "Write a Python function to calculate factorial"}
    ]
    
    try:
        response = client.chat_completion(
            messages=messages,
            max_tokens=200,
            temperature=0.7
        )
        print(f"Response:\n{response['choices'][0]['message']['content']}\n")
    except Exception as e:
        print(f"Error: {e}")


def streaming_local_chat():
    """Streaming chat with local vLLM server"""
    print("=== Streaming Local LLM Chat ===")
    
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    messages = [
        {"role": "user", "content": "Explain what Docker is in simple terms"}
    ]
    
    try:
        print("Response (streaming): ", end="", flush=True)
        for chunk in client.stream_completion(
            messages=messages,
            max_tokens=150
        ):
            if 'choices' in chunk and len(chunk['choices']) > 0:
                delta = chunk['choices'][0].get('delta', {})
                if 'content' in delta:
                    print(delta['content'], end='', flush=True)
        print("\n")
    except Exception as e:
        print(f"Error: {e}")


async def async_local_chat():
    """Async chat with local vLLM server"""
    print("=== Async Local LLM Chat ===")
    
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    messages = [
        {"role": "user", "content": "Write a haiku about programming"}
    ]
    
    try:
        response = await client.async_chat_completion(
            messages=messages,
            max_tokens=100,
            temperature=0.9
        )
        print(f"Response:\n{response['choices'][0]['message']['content']}\n")
    except Exception as e:
        print(f"Error: {e}")


def conversation_example():
    """Multi-turn conversation with local vLLM"""
    print("=== Multi-turn Conversation ===")
    
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    # Simulate a conversation
    conversation = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "What is a list in Python?"}
    ]
    
    try:
        # First turn
        response = client.chat_completion(messages=conversation, max_tokens=150)
        assistant_msg = response['choices'][0]['message']['content']
        print(f"User: {conversation[-1]['content']}")
        print(f"Assistant: {assistant_msg}\n")
        
        # Add assistant response to conversation
        conversation.append({"role": "assistant", "content": assistant_msg})
        
        # Second turn
        conversation.append({"role": "user", "content": "Can you show me an example?"})
        response = client.chat_completion(messages=conversation, max_tokens=200)
        assistant_msg = response['choices'][0]['message']['content']
        print(f"User: {conversation[-1]['content']}")
        print(f"Assistant: {assistant_msg}\n")
        
    except Exception as e:
        print(f"Error: {e}")


def compare_temperatures():
    """Compare responses with different temperature settings"""
    print("=== Temperature Comparison ===")
    
    client = LiteLLMClient(
        default_model="openai/Qwen/Qwen2.5-0.5B-Instruct",
        api_base="http://localhost:8000/v1",
        api_key="dummy-key"
    )
    
    prompt = "Complete this sentence: The future of AI is"
    
    for temp in [0.1, 0.5, 0.9]:
        print(f"\n--- Temperature: {temp} ---")
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = client.chat_completion(
                messages=messages,
                temperature=temp,
                max_tokens=50
            )
            print(f"{response['choices'][0]['message']['content']}")
        except Exception as e:
            print(f"Error: {e}")


async def main():
    """Run all examples"""
    print("=" * 60)
    print("LiteLLM + Local vLLM Server Examples")
    print("=" * 60)
    print("\nMake sure your local vLLM server is running on http://localhost:8000")
    print("Start it with: docker-compose -f docker-compose-single.yml up -d\n")
    
    # Run synchronous examples
    basic_local_chat()
    streaming_local_chat()
    conversation_example()
    compare_temperatures()
    
    # Run async example
    await async_local_chat()
    
    print("\n" + "=" * 60)
    print("All examples completed!")


if __name__ == "__main__":
    asyncio.run(main())
