#!/usr/bin/env python3
"""
Quick test to verify agent creation works
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.langgraph_module import create_plan_execute_agent

try:
    print("Creating agent...")
    agent = create_plan_execute_agent(
        api_base="http://localhost:8000/v1",
        temperature=0.7,
        max_tokens=512,
        use_react=True
    )
    print("✅ Agent created successfully!")
    
    print("\nTesting simple calculation: 1 + 1")
    response = agent.run("What is 1 + 1?")
    print(f"\nResponse: {response}")
    
except Exception as e:
    print(f"❌ Error: {str(e)}")
    import traceback
    traceback.print_exc()
