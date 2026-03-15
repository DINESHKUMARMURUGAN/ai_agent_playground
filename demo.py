"""
Unified demo script for both remote and local LLM modules
"""

import sys
import os
import asyncio

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import both modules
try:
    from litellm_module.client import create_client
    from litellm_module.config import get_default_config, get_config_for_model
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False
    print("⚠️  LiteLLM module not available (missing dependencies)")

try:
    from local_llm_server.client import create_local_client
    LOCAL_LLM_AVAILABLE = True
except ImportError:
    LOCAL_LLM_AVAILABLE = False
    print("⚠️  Local LLM client not available (missing dependencies)")


def demo_remote_llm():
    """Demonstrate remote LLM features (doesn't require API keys)"""
    if not LITELLM_AVAILABLE:
        return
        
    print("🌐 Remote LLM Module Demo (LiteLLM)")
    print("=" * 50)
    
    # Configuration demo
    print("\n📋 Configuration Management:")
    config = get_default_config()
    print(f"  Default model: {config.default_model}")
    print(f"  Default temperature: {config.temperature}")
    
    gpt4_config = get_config_for_model("gpt-4")
    print(f"  GPT-4 optimized max tokens: {gpt4_config.max_tokens}")
    
    # Client creation demo
    print("\n🔧 Client Creation:")
    client = create_client(model="gpt-3.5-turbo")
    print(f"  Client created with model: {client.default_model}")
    
    # Model information demo
    print("\n📊 Model Information:")
    models_to_check = ["gpt-4", "claude-3-opus-20240229", "gemini-pro"]
    for model in models_to_check:
        info = client.get_model_info(model)
        print(f"  {model}: Provider={info['provider']}, Streaming={info['supports_streaming']}")
    
    # List supported models
    print("\n📝 Supported Models:")
    models = client.list_supported_models()
    print(f"  Total supported models: {len(models)}")
    print("  Sample models:")
    for model in models[:5]:
        print(f"    - {model}")
    print("    ... and more")


async def demo_local_llm():
    """Demonstrate local LLM features"""
    if not LOCAL_LLM_AVAILABLE:
        return
        
    print("\n🏠 Local LLM Server Demo")
    print("=" * 50)
    
    client = create_local_client("http://localhost:8000")
    
    try:
        # Check if servers are running
        print("\n📊 Health Status:")
        health = await client.get_health()
        print(f"  Overall status: {health.get('status', 'unknown')}")
        print(f"  Healthy servers: {health.get('healthy_servers', 0)}/{health.get('total_servers', 0)}")
        
        if health.get('healthy_servers', 0) == 0:
            print("\n⚠️  No local servers running!")
            print("  Start with: cd src/local_llm_server && ./manage.sh start")
            return
        
        # List available models
        print("\n📝 Available Local Models:")
        models = await client.list_models()
        for model in models:
            status = "✅" if model.get("healthy", False) else "❌"
            print(f"  {status} {model['id']}: {model.get('description', 'No description')}")
        
        # Test if we have any healthy models
        healthy_models = [m["id"] for m in models if m.get("healthy", False)]
        if healthy_models:
            print(f"\n💬 Testing with model: {healthy_models[0]}")
            response = await client.simple_chat(
                "Say 'Hello from local LLM!' and nothing else.",
                model=healthy_models[0]
            )
            print(f"  Response: {response}")
        
    except Exception as e:
        print(f"❌ Error connecting to local servers: {e}")
        print("  Make sure local servers are running:")
        print("  cd src/local_llm_server && ./manage.sh start")


def demo_mock_responses():
    """Show what actual responses would look like"""
    print("\n🎭 Mock Response Examples")
    print("=" * 50)
    
    # Remote API mock response
    print("\n🌐 Remote API Response Structure:")
    remote_mock = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "I'm a cloud-based AI assistant. I can access the latest models like GPT-4, Claude, and Gemini through their respective APIs."
                }
            }
        ],
        "model": "gpt-4",
        "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50}
    }
    print(f"  Model: {remote_mock['model']}")
    print(f"  Response: {remote_mock['choices'][0]['message']['content']}")
    print(f"  Token usage: {remote_mock['usage']}")
    
    # Local API mock response
    print("\n🏠 Local API Response Structure:")
    local_mock = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "I'm a locally-hosted AI model running on your hardware. I provide fast responses without requiring API keys or internet connectivity."
                }
            }
        ],
        "model": "phi3-mini",
        "router_info": {
            "selected_model": "phi3-mini", 
            "description": "Microsoft Phi-3.5 Mini (3.8B) - Best balance of speed and quality"
        }
    }
    print(f"  Model: {local_mock['model']}")
    print(f"  Response: {local_mock['choices'][0]['message']['content']}")
    print(f"  Router info: {local_mock['router_info']['description']}")


async def demo_comparison():
    """Compare remote vs local approaches"""
    print("\n⚖️  Remote vs Local Comparison")
    print("=" * 50)
    
    comparison = {
        "Remote LLMs (Cloud APIs)": {
            "✅ Pros": [
                "Latest, most powerful models (GPT-4, Claude-3, etc.)",
                "No local hardware requirements", 
                "Professionally maintained and updated",
                "Excellent performance on complex tasks"
            ],
            "❌ Cons": [
                "Requires API keys and internet",
                "Pay-per-use pricing",
                "Data sent to third parties",
                "Rate limits and quotas"
            ]
        },
        "Local LLMs (Self-hosted)": {
            "✅ Pros": [
                "Complete privacy - data stays local",
                "No ongoing costs after setup",
                "No rate limits",
                "Works offline",
                "Full control over models"
            ],
            "❌ Cons": [
                "Requires powerful hardware (GPU recommended)",
                "Smaller models, lower quality than cloud",
                "Initial setup complexity",
                "You manage updates and maintenance"
            ]
        }
    }
    
    for approach, details in comparison.items():
        print(f"\n{approach}:")
        for category, items in details.items():
            print(f"  {category}:")
            for item in items:
                print(f"    • {item}")


def show_next_steps():
    """Show what users can do next"""
    print("\n🚀 Next Steps")
    print("=" * 50)
    
    print("\n📚 For Remote LLMs:")
    print("  1. Set up API keys in .env file")
    print("  2. Run: python src/litellm_module/examples.py")
    print("  3. Explore different providers and models")
    
    print("\n🏠 For Local LLMs:")
    print("  1. Install Docker and NVIDIA Docker runtime")
    print("  2. Run: cd src/local_llm_server && ./manage.sh start")
    print("  3. Run: python src/local_llm_server/examples.py")
    print("  4. Experiment with different models")
    
    print("\n🤖 For AI Agents:")
    print("  1. Choose your LLM backend (remote, local, or hybrid)")
    print("  2. Build agents using the unified client interfaces")
    print("  3. Combine multiple models for different tasks")
    print("  4. Create specialized agents for specific domains")


async def main():
    """Run the complete demo"""
    print("🎯 AI Agent Playground - Unified Demo")
    print("=" * 60)
    print("This demo showcases both remote and local LLM capabilities")
    
    # Demo remote features (no API keys needed for basic demo)
    demo_remote_llm()
    
    # Demo local features (requires servers to be running)
    await demo_local_llm()
    
    # Show mock responses
    demo_mock_responses()
    
    # Show comparison
    await demo_comparison()
    
    # Show next steps
    show_next_steps()
    
    print("\n" + "=" * 60)
    print("🎉 Demo completed!")
    print("📖 Check the README files in each module for detailed documentation")


if __name__ == "__main__":
    print("AI Agent Playground - Unified Demo")
    print("This demonstrates both remote (cloud) and local LLM capabilities\n")
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user")