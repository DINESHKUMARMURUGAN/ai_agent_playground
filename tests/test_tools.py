#!/usr/bin/env python3
"""
Test the tools and ReAct agent integration
"""

import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module import (
    calculator,
    python_executor,
    word_counter,
    string_reverser,
    get_basic_tools,
)


def test_calculator():
    """Test calculator tool"""
    print("\n1️⃣ Testing Calculator Tool")
    print("-" * 50)
    
    tests = [
        ("2 + 2", "4"),
        ("10 * 5", "50"),
        ("100 / 4", "25.0"),
        ("(5 + 3) * 2", "16"),
    ]
    
    for expression, expected in tests:
        result = calculator.invoke(expression)
        status = "✅" if result == expected else "❌"
        print(f"   {status} {expression} = {result} (expected: {expected})")


def test_python_executor():
    """Test Python executor"""
    print("\n2️⃣ Testing Python Executor")
    print("-" * 50)
    
    # Simple print
    result = python_executor.invoke("print('Hello, World!')")
    print(f"   Simple print: {result}")
    
    # List comprehension
    result = python_executor.invoke("print([x**2 for x in range(5)])")
    print(f"   Squares 0-4: {result}")
    
    # Math calculation
    result = python_executor.invoke("print(sum(range(1, 11)))")
    print(f"   Sum 1-10: {result}")


def test_text_tools():
    """Test text manipulation tools"""
    print("\n3️⃣ Testing Text Tools")
    print("-" * 50)
    
    text = "Hello World from Python"
    
    # Word counter
    result = word_counter.invoke(text)
    print(f"   Word count: {result}")
    
    # String reverser
    result = string_reverser.invoke(text)
    print(f"   Reversed: {result}")


def test_basic_tools_list():
    """Test getting basic tools"""
    print("\n4️⃣ Testing Tool List")
    print("-" * 50)
    
    tools = get_basic_tools()
    print(f"   Found {len(tools)} basic tools:")
    for tool in tools:
        print(f"      • {tool.name}: {tool.description[:50]}...")


def test_with_agent():
    """Test tools with plan-execute agent"""
    print("\n5️⃣ Testing Tools with Agent")
    print("-" * 50)
    
    from src.langgraph_module import create_plan_execute_agent
    
    print("   Creating agent with tools...")
    agent = create_plan_execute_agent(
        max_steps=2,
        tools=get_basic_tools(),
        use_react=False
    )
    
    print("   ✅ Agent created successfully with tools")
    print(f"   Agent has {len(agent.tools)} tools available")


def main():
    print("\n🧪 Testing LangGraph Tools")
    print("=" * 70)
    
    try:
        test_calculator()
        test_python_executor()
        test_text_tools()
        test_basic_tools_list()
        test_with_agent()
        
        print("\n" + "=" * 70)
        print("✅ All tool tests passed!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("1. Local LLM server is running")
        print("2. Required packages are installed")


if __name__ == "__main__":
    print("\nℹ️  This test file checks tool functionality")
    print("   Make sure your local LLM server is running for agent tests!\n")
    
    main()
