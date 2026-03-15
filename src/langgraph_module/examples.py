"""
Examples of using the Plan-Execute Agent with local LLM
"""

import asyncio
import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module.plan_execute_agent import create_plan_execute_agent


def basic_task_example():
    """Example: Simple task breakdown and execution"""
    print("=" * 70)
    print("Example 1: Basic Task - Recipe Creation")
    print("=" * 70)
    
    agent = create_plan_execute_agent(max_steps=4)
    
    task = "Create a simple recipe for chocolate chip cookies"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def research_task_example():
    """Example: Research and analysis task"""
    print("=" * 70)
    print("Example 2: Research Task - Docker Containers")
    print("=" * 70)
    
    agent = create_plan_execute_agent(max_steps=3)
    
    task = "Explain the benefits of using Docker containers for development"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def coding_task_example():
    """Example: Code generation task"""
    print("=" * 70)
    print("Example 3: Coding Task - Python Script")
    print("=" * 70)
    
    agent = create_plan_execute_agent(max_steps=4, temperature=0.5)
    
    task = "Create a Python script that reads a CSV file and calculates the average of a numeric column"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def problem_solving_example():
    """Example: Multi-step problem solving"""
    print("=" * 70)
    print("Example 4: Problem Solving - Travel Planning")
    print("=" * 70)
    
    agent = create_plan_execute_agent(max_steps=5, temperature=0.8)
    
    task = "Plan a weekend trip to San Francisco including activities, accommodation, and budget"
    
    print(f"\n📋 Task: {task}\n")
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


async def async_example():
    """Example: Async execution"""
    print("=" * 70)
    print("Example 5: Async Execution")
    print("=" * 70)
    
    agent = create_plan_execute_agent(max_steps=3)
    
    task = "Explain how to set up a Python virtual environment"
    
    print(f"\n📋 Task: {task}\n")
    result = await agent.arun(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        print(f"   {step}\n")
    
    print("✅ Final Answer:")
    print(f"   {result['final_answer']}\n")


def main():
    """Run all examples"""
    print("\n" + "🤖" * 35)
    print("LangGraph Plan-Execute Agent Examples")
    print("Using Local vLLM Server")
    print("🤖" * 35 + "\n")
    
    print("⚠️  Make sure your local LLM server is running:")
    print("   cd src/local_llm_server")
    print("   docker-compose -f docker-compose-single.yml up -d\n")
    
    try:
        # Run synchronous examples
        basic_task_example()
        input("\nPress Enter to continue to next example...")
        
        research_task_example()
        input("\nPress Enter to continue to next example...")
        
        coding_task_example()
        input("\nPress Enter to continue to next example...")
        
        problem_solving_example()
        input("\nPress Enter to continue to async example...")
        
        # Run async example
        asyncio.run(async_example())
        
        print("\n" + "=" * 70)
        print("✅ All examples completed successfully!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("1. Local LLM server is running on http://localhost:8000")
        print("2. Required packages are installed: pip install langgraph langchain litellm")


if __name__ == "__main__":
    main()
