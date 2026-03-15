"""
Example usage of the Local LLM Server system
"""

import asyncio
import time
from src.local_llm_server.client import create_local_client


async def basic_examples():
    """Basic usage examples"""
    print("🚀 Local LLM Client Examples")
    print("=" * 50)
    
    # Create client
    client = create_local_client("http://localhost:8000")
    
    try:
        # 1. Check health
        print("\n📊 Health Status:")
        health = await client.get_health()
        print(f"  Overall status: {health.get('status', 'unknown')}")
        print(f"  Healthy servers: {health.get('healthy_servers', 0)}/{health.get('total_servers', 0)}")
        
        # 2. List available models
        print("\n📝 Available Models:")
        models = await client.list_models()
        for model in models:
            status = "✅" if model.get("healthy", False) else "❌"
            print(f"  {status} {model['id']}: {model.get('description', 'No description')}")
        
        # 3. Simple chat
        print("\n💬 Simple Chat Example:")
        if any(m.get("healthy", False) for m in models):
            response = await client.simple_chat("Hello! Please respond with exactly 'Hello there!'")
            print(f"  Response: {response}")
        else:
            print("  ❌ No healthy models available")
        
        # 4. Specific model chat
        print("\n🎯 Specific Model Example:")
        healthy_models = [m["id"] for m in models if m.get("healthy", False)]
        if healthy_models:
            model = healthy_models[0]
            response = await client.simple_chat(
                f"What's 2+2? Answer in exactly one word.",
                model=model
            )
            print(f"  Using {model}: {response}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure the local LLM servers are running:")
        print("  cd src/local_llm_server && ./manage.sh start")


async def advanced_examples():
    """Advanced usage examples"""
    print("\n" + "=" * 50)
    print("🔬 Advanced Examples")
    print("=" * 50)
    
    client = create_local_client("http://localhost:8000")
    
    try:
        # 1. Multi-model comparison
        print("\n🆚 Multi-Model Comparison:")
        prompt = "What is AI? Answer in exactly one sentence."
        
        results = await client.multi_model_comparison(prompt)
        for model, response in results.items():
            print(f"  {model}: {response[:100]}...")
        
        # 2. Streaming example
        print("\n🌊 Streaming Example:")
        messages = [{"role": "user", "content": "Count from 1 to 5, each number on a new line."}]
        
        print("  Streaming response:")
        async for chunk in await client.chat_completion(messages, stream=True):
            if "choices" in chunk and chunk["choices"]:
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta:
                    print(delta["content"], end="", flush=True)
        print()
        
        # 3. Full chat completion with metadata
        print("\n📊 Full Response Example:")
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the speed of light?"}
        ]
        
        response = await client.chat_completion(messages, max_tokens=100)
        if "choices" in response:
            print(f"  Content: {response['choices'][0]['message']['content']}")
            if "router_info" in response:
                router_info = response["router_info"]
                print(f"  Model used: {router_info.get('selected_model', 'unknown')}")
                print(f"  Description: {router_info.get('description', 'N/A')}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


async def performance_test():
    """Performance testing"""
    print("\n" + "=" * 50)
    print("⚡ Performance Test")
    print("=" * 50)
    
    client = create_local_client("http://localhost:8000")
    
    try:
        models = await client.list_models()
        healthy_models = [m["id"] for m in models if m.get("healthy", False)]
        
        if not healthy_models:
            print("❌ No healthy models for performance testing")
            return
        
        test_prompt = "What is machine learning? Answer briefly."
        
        print(f"\n🏃 Testing with prompt: '{test_prompt}'")
        print(f"📊 Testing {len(healthy_models)} model(s)")
        
        for model in healthy_models:
            print(f"\n  Testing {model}:")
            
            # Time the request
            start_time = time.time()
            try:
                response = await client.simple_chat(test_prompt, model=model)
                end_time = time.time()
                
                duration = end_time - start_time
                response_length = len(response)
                tokens_per_second = response_length / max(duration, 0.001)  # Rough estimate
                
                print(f"    ✅ Duration: {duration:.2f}s")
                print(f"    📏 Response length: {response_length} chars")
                print(f"    🚀 Speed: ~{tokens_per_second:.1f} chars/sec")
                print(f"    💬 Response: {response[:100]}{'...' if len(response) > 100 else ''}")
                
            except Exception as e:
                print(f"    ❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Performance test error: {e}")


async def main():
    """Run all examples"""
    await basic_examples()
    await advanced_examples() 
    await performance_test()
    
    print("\n" + "=" * 50)
    print("🎉 Examples completed!")
    print("\n💡 Tips:")
    print("  - Start servers with: cd src/local_llm_server && ./manage.sh start")
    print("  - Check status with: ./manage.sh status")
    print("  - View logs with: ./manage.sh logs")
    print("  - Stop servers with: ./manage.sh stop")


if __name__ == "__main__":
    print("Local LLM Server Examples")
    print("Make sure the servers are running first!")
    print("Run: cd src/local_llm_server && ./manage.sh start\n")
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Examples interrupted by user")