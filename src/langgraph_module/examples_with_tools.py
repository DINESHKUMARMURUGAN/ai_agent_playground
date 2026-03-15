"""
Examples of using the Plan-Execute Agent with Tools
"""

import asyncio
import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module import (
    create_plan_execute_agent,
    get_basic_tools,
    calculator,
    python_executor,
    word_counter,
)


def example_calculator_tool():
    """Example: Using calculator tool"""
    print("=" * 70)
    print("Example 1: Calculator Tool")
    print("=" * 70)
    
    # Create agent with basic tools
    agent = create_plan_execute_agent(
        max_steps=3,
        tools=get_basic_tools(),
        use_react=False
    )
    
    task = "Calculate the result of (25 + 17) * 3 and then add 100"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step[:200]}...\n" if len(step) > 200 else f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def example_python_execution():
    """Example: Using Python executor"""
    print("=" * 70)
    print("Example 2: Python Code Execution")
    print("=" * 70)
    
    agent = create_plan_execute_agent(
        max_steps=3,
        tools=get_basic_tools(),
        use_react=False
    )
    
    task = "Generate first 5 Fibonacci numbers using Python"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step[:200]}...\n" if len(step) > 200 else f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def example_direct_tool_usage():
    """Example: Using tools directly"""
    print("=" * 70)
    print("Example 3: Direct Tool Usage")
    print("=" * 70)
    
    print("\n🔧 Testing individual tools:\n")
    
    # Calculator
    result = calculator.invoke("10 + 5 * 2")
    print(f"calculator('10 + 5 * 2') = {result}")
    
    # Python executor
    code = "print(' '.join(str(i**2) for i in range(1, 6)))"
    result = python_executor.invoke(code)
    print(f"python_executor(squares 1-5) = {result}")
    
    # Word counter
    text = "the quick brown fox jumps over the lazy dog"
    result = word_counter.invoke(text)
    print(f"word_counter(pangram) = {result}")
    
    print()


def example_with_react_agent():
    """Example: Using ReAct agent tool for complex reasoning"""
    print("=" * 70)
    print("Example 4: ReAct Agent Tool (Complex Reasoning)")
    print("=" * 70)
    
    # Create agent with ReAct tool
    agent = create_plan_execute_agent(
        max_steps=3,
        use_react=True,  # This adds ReAct agent as a tool
        temperature=0.5
    )
    
    task = "Calculate the sum of squares of numbers from 1 to 5, then multiply by 2"
    
    print(f"\n📋 Task: {task}\n")
    print("ℹ️  This example includes a ReAct agent that can reason and use tools\n")
    
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        # Truncate long outputs
        if len(step) > 300:
            print(f"   {step[:300]}...\n")
        else:
            print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def example_text_analysis():
    """Example: Text analysis with tools"""
    print("=" * 70)
    print("Example 5: Text Analysis")
    print("=" * 70)
    
    agent = create_plan_execute_agent(
        max_steps=3,
        tools=get_basic_tools(),
        use_react=False
    )
    
    task = "Analyze this text: 'Hello world from Python programming'. Count words and reverse it"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step[:200]}...\n" if len(step) > 200 else f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def example_tool_info():
    """Show available tools information"""
    print("=" * 70)
    print("Available Tools")
    print("=" * 70)
    
    tools = get_basic_tools()
    
    print("\n📦 Basic Tools:\n")
    for tool in tools:
        print(f"   • {tool.name}")
        print(f"     {tool.description}\n")
    
    print("📦 ReAct Agent Tool:")
    print("   • react_reasoner")
    print("     Use for complex multi-step reasoning tasks.")
    print("     This agent can break down problems, use tools, and reason through solutions.\n")


def main():
    """Run all examples"""
    print("\n" + "🛠️ " * 35)
    print("LangGraph Plan-Execute Agent with Tools")
    print("Using Local vLLM Server + Tool Integration")
    print("🛠️ " * 35 + "\n")
    
    print("⚠️  Make sure your local LLM server is running:")
    print("   cd src/local_llm_server")
    print("   docker-compose -f docker-compose-single.yml up -d\n")
    
    try:
        # Show available tools
        example_tool_info()
        input("\nPress Enter to continue to calculator example...")
        
        # Run examples
        example_direct_tool_usage()
        input("\nPress Enter to continue to next example...")
        
        example_calculator_tool()
        input("\nPress Enter to continue to next example...")
        
        example_python_execution()
        input("\nPress Enter to continue to next example...")
        
        example_text_analysis()
        input("\nPress Enter to continue to ReAct example...")
        
        # This one might take longer and use more tokens
        print("\n⚠️  Note: The ReAct example may take longer and use more tokens\n")
        example_with_react_agent()
        
        print("\n" + "=" * 70)
        print("✅ All tool examples completed successfully!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("1. Local LLM server is running on http://localhost:8000")
        print("2. Required packages are installed: pip install langgraph langchain litellm requests")


if __name__ == "__main__":
    main()
