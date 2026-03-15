"""
Example usage of the LiteLLM module
"""

import asyncio
import os
from src.litellm_module.client import create_client, LiteLLMClient
from src.litellm_module.config import get_default_config, get_config_for_model


def basic_chat_example():
    """Basic synchronous chat completion example"""
    print("=== Basic Chat Example ===")
    
    # Create client with default settings
    client = create_client(model="gpt-3.5-turbo")
    
    # Example conversation
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ]
    
    try:
        response = client.chat_completion(messages=messages)
        print(f"Response: {response['choices'][0]['message']['content']}")
    except Exception as e:
        print(f"Error: {e}")


async def async_chat_example():
    """Asynchronous chat completion example"""
    print("\n=== Async Chat Example ===")
    
    client = create_client(model="gpt-3.5-turbo")
    
    messages = [
        {"role": "system", "content": "You are a creative writing assistant."},
        {"role": "user", "content": "Write a short poem about artificial intelligence."}
    ]
    
    try:
        response = await client.async_chat_completion(messages=messages)
        print(f"Poem: {response['choices'][0]['message']['content']}")
    except Exception as e:
        print(f"Error: {e}")


def streaming_example():
    """Streaming chat completion example"""
    print("\n=== Streaming Example ===")
    
    client = create_client(model="gpt-3.5-turbo")
    
    messages = [
        {"role": "system", "content": "You are a storyteller."},
        {"role": "user", "content": "Tell me a short story about a robot learning to paint."}
    ]
    
    try:
        print("Story (streaming):")
        for chunk in client.stream_completion(messages=messages):
            if 'choices' in chunk and len(chunk['choices']) > 0:
                delta = chunk['choices'][0].get('delta', {})
                if 'content' in delta:
                    print(delta['content'], end='', flush=True)
        print("\n")
    except Exception as e:
        print(f"Error: {e}")


def multi_model_example():
    """Example using different models"""
    print("\n=== Multi-Model Example ===")
    
    models = ["gpt-3.5-turbo", "claude-3-haiku-20240307", "gemini-pro"]
    
    for model in models:
        print(f"\n--- Using {model} ---")
        try:
            client = create_client(model=model)
            
            messages = [
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ]
            
            response = client.chat_completion(messages=messages)
            print(f"Response: {response['choices'][0]['message']['content']}")
            
            # Show model info
            info = client.get_model_info(model)
            print(f"Provider: {info['provider']}")
            
        except Exception as e:
            print(f"Error with {model}: {e}")


def configuration_example():
    """Example using different configurations"""
    print("\n=== Configuration Example ===")
    
    # Using default config
    default_config = get_default_config()
    print(f"Default model: {default_config.default_model}")
    print(f"Default temperature: {default_config.temperature}")
    
    # Using model-specific config
    gpt4_config = get_config_for_model("gpt-4")
    print(f"GPT-4 config - Max tokens: {gpt4_config.max_tokens}")
    
    # Create client with custom configuration
    client = create_client(
        model="gpt-3.5-turbo",
        temperature=0.9,
        max_tokens=1000
    )
    
    messages = [{"role": "user", "content": "Generate 3 creative business ideas."}]
    
    try:
        response = client.chat_completion(
            messages=messages,
            temperature=0.9  # Override default
        )
        print(f"Creative response: {response['choices'][0]['message']['content']}")
    except Exception as e:
        print(f"Error: {e}")


def list_models_example():
    """Example showing supported models"""
    print("\n=== Supported Models ===")
    
    client = create_client()
    models = client.list_supported_models()
    
    print("Supported models:")
    for model in models:
        print(f"  - {model}")


async def main():
    """Main function to run all examples"""
    print("LiteLLM Module Examples")
    print("=" * 50)
    
    # Check for API keys
    if not os.getenv('OPENAI_API_KEY'):
        print("Note: Set OPENAI_API_KEY environment variable to run OpenAI examples")
    
    # Run examples
    basic_chat_example()
    await async_chat_example()
    streaming_example()
    multi_model_example()
    configuration_example()
    list_models_example()
    
    print("\n" + "=" * 50)
    print("Examples completed!")


if __name__ == "__main__":
    # Set up example API key (in real usage, set this as environment variable)
    if not os.getenv('OPENAI_API_KEY'):
        print("Please set your API keys as environment variables:")
        print("export OPENAI_API_KEY='your-key-here'")
        print("export ANTHROPIC_API_KEY='your-key-here'")
        print("export GOOGLE_API_KEY='your-key-here'")
    else:
        asyncio.run(main())