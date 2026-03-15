#!/usr/bin/env python3
"""
Quick test of the Plan-Execute Agent with Tools
"""

import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module import create_plan_execute_agent, get_basic_tools


def test_agent_with_calculator():
    """Test agent using calculator tool"""
    print("\n🤖 Testing Plan-Execute Agent with Calculator Tool")
    print("=" * 70)
    
    print("\n1️⃣ Creating agent with tools...")
    agent = create_plan_execute_agent(
        max_steps=3,
        tools=get_basic_tools(),
        temperature=0.7
    )
    print("   ✅ Agent created successfully")
    print(f"   ✅ Agent has {len(agent.tools)} tools available")
    
    print("\n2️⃣ Running task...")
    task = "Calculate the sum of 42 and 58, then multiply the result by 3"
    print(f"   Task: {task}")
    
    result = agent.run(task)
    
    print("\n3️⃣ Results:\n")
    
    print("   📝 Plan Generated:")
    for i, step in enumerate(result['plan'], 1):
        print(f"      {i}. {step}")
    
    print("\n   🔄 Steps Executed:")
    for step in result['steps']:
        # Truncate long outputs
        if len(step) > 150:
            print(f"      • {step[:150]}...")
        else:
            print(f"      • {step}")
    
    print("\n   ✅ Final Answer:")
    answer = result['final_answer']
    if len(answer) > 300:
        print(f"      {answer[:300]}...")
    else:
        print(f"      {answer}")
    
    print("\n" + "=" * 70)
    print("✅ Test completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    print("\nℹ️  Make sure your local LLM server is running!")
    print("   If not, start it with:")
    print("   cd src/local_llm_server && docker-compose -f docker-compose-single.yml up -d\n")
    
    try:
        test_agent_with_calculator()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("1. Local LLM server is running: docker ps | grep qwen")
        print("2. Server is accessible: curl http://localhost:8000/v1/models")
