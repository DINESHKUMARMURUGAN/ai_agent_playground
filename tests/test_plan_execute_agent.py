#!/usr/bin/env python3
"""
Quick test of the Plan-Execute Agent with local LLM
"""

import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module import create_plan_execute_agent


def test_plan_execute_agent():
    """Test the plan-execute agent with a simple task"""
    print("🤖 Testing Plan-Execute Agent with Local LLM")
    print("=" * 70)
    
    try:
        # Create agent
        print("\n1️⃣ Creating agent...")
        agent = create_plan_execute_agent(max_steps=3, temperature=0.7)
        print("   ✅ Agent created successfully")
        
        # Run a simple task
        print("\n2️⃣ Running task...")
        task = "Explain the three main benefits of using Docker containers"
        print(f"   Task: {task}")
        
        result = agent.run(task)
        
        # Display results
        print("\n3️⃣ Results:")
        print("\n   📝 Plan Generated:")
        for i, step in enumerate(result['plan'], 1):
            print(f"      {i}. {step}")
        
        print("\n   🔄 Steps Executed:")
        for step in result['steps']:
            print(f"      • {step[:100]}...")  # Truncate for readability
        
        print("\n   ✅ Final Answer:")
        print(f"      {result['final_answer']}")
        
        print("\n" + "=" * 70)
        print("✅ Test completed successfully!")
        print("\nThe plan-execute agent is working with your local LLM! 🎉")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("1. Local LLM server is running: docker ps | grep qwen")
        print("2. Server is accessible: curl http://localhost:8000/v1/models")
        sys.exit(1)


if __name__ == "__main__":
    print("\nℹ️  Make sure your local LLM server is running!")
    print("   If not, start it with:")
    print("   cd src/local_llm_server && docker-compose -f docker-compose-single.yml up -d\n")
    
    test_plan_execute_agent()
