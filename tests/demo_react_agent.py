#!/usr/bin/env python3
"""
Demonstration of ReAct Agent Tool

This shows how the built-in LangGraph ReAct agent can be used as a tool
within the plan-execute agent.
"""

import os
import sys

# Suppress verbose logging
os.environ['OPENAI_API_KEY'] = 'dummy-key'
os.environ['LITELLM_LOG'] = 'ERROR'

sys.path.insert(0, '/home/foo/Documents/projects/ai_agent_playground')

from src.langgraph_module import (
    ReActAgentTool,
    get_basic_tools,
    calculator,
    python_executor
)


def demo_react_agent_direct():
    """Demonstrate ReAct agent usage directly"""
    print("\n" + "=" * 70)
    print("Demo 1: ReAct Agent Direct Usage")
    print("=" * 70)
    
    print("\n📦 Creating ReAct agent with basic tools...")
    
    # Create ReAct agent with calculator and python tools
    react_agent = ReActAgentTool(
        api_base="http://localhost:8000/v1",
        temperature=0.7,
        max_tokens=512,
        tools=[calculator, python_executor],
        name="react_reasoner",
        description="Complex reasoning and tool usage"
    )
    
    print("   ✅ ReAct agent created")
    
    # Test with a reasoning task
    print("\n📋 Task: Calculate sum of squares from 1 to 5")
    print("\n🤔 ReAct agent thinking...\n")
    
    result = react_agent("Calculate the sum of 1^2 + 2^2 + 3^2 + 4^2 + 5^2")
    
    print("💡 Result:")
    print(f"   {result[:500]}..." if len(result) > 500 else f"   {result}")


def demo_react_as_tool():
    """Demonstrate ReAct agent as a tool in plan-execute"""
    print("\n" + "=" * 70)
    print("Demo 2: ReAct Agent as Tool in Plan-Execute")
    print("=" * 70)
    
    from src.langgraph_module import create_plan_execute_agent
    
    print("\n📦 Creating plan-execute agent with ReAct tool...")
    
    agent = create_plan_execute_agent(
        use_react=True,  # This adds ReAct agent as a tool
        max_steps=3,
        temperature=0.7
    )
    
    print("   ✅ Agent created with ReAct tool")
    print(f"   ✅ Agent has {len(agent.tools)} tools available")
    
    print("\n📋 Task: Solve a multi-step math problem")
    task = "First calculate 15 + 25, then multiply the result by 4, finally subtract 20"
    
    print(f"   {task}\n")
    
    result = agent.run(task)
    
    print("📝 Plan:")
    for i, step in enumerate(result['plan'], 1):
        print(f"   {i}. {step}")
    
    print("\n🔄 Execution:")
    for step in result['steps']:
        if len(step) > 200:
            print(f"   {step[:200]}...")
        else:
            print(f"   {step}")
    
    print("\n✅ Final Answer:")
    answer = result['final_answer']
    if len(answer) > 300:
        print(f"   {answer[:300]}...")
    else:
        print(f"   {answer}")


def demo_react_comparison():
    """Compare basic tools vs ReAct agent"""
    print("\n" + "=" * 70)
    print("Demo 3: Comparison - Basic Tools vs ReAct")
    print("=" * 70)
    
    from src.langgraph_module import create_plan_execute_agent
    
    task = "Calculate the average of numbers 10, 20, 30, 40, 50"
    
    # Test 1: Basic tools only
    print("\n🔹 Test 1: Using basic tools only")
    agent_basic = create_plan_execute_agent(
        tools=get_basic_tools(),
        use_react=False,
        max_steps=2,
        temperature=0.7
    )
    
    result_basic = agent_basic.run(task)
    print(f"   Result: {result_basic['final_answer'][:150]}...")
    
    # Test 2: With ReAct agent
    print("\n🔹 Test 2: Using ReAct agent")
    agent_react = create_plan_execute_agent(
        use_react=True,
        max_steps=2,
        temperature=0.7
    )
    
    result_react = agent_react.run(task)
    print(f"   Result: {result_react['final_answer'][:150]}...")
    
    print("\n💡 Key Differences:")
    print("   • Basic tools: Direct execution, faster")
    print("   • ReAct: Multi-step reasoning, more adaptive")


def show_react_info():
    """Show information about ReAct pattern"""
    print("\n" + "=" * 70)
    print("About ReAct (Reasoning + Acting)")
    print("=" * 70)
    
    print("""
📚 ReAct Pattern:

The ReAct pattern combines reasoning and acting in an interleaved manner:

1. **Thought**: Agent reasons about what to do next
2. **Action**: Agent decides on an action (use tool or answer)
3. **Observation**: Agent observes the result
4. **Repeat**: Continue until task is solved

Example Flow:
--------------
User: "Calculate sum of squares from 1 to 3"

Thought: I need to calculate 1² + 2² + 3²
Action: Use calculator for 1^2
Observation: 1

Thought: Now add 2² which is 4
Action: Use calculator for 1 + 4
Observation: 5

Thought: Finally add 3² which is 9
Action: Use calculator for 5 + 9
Observation: 14

Answer: The sum is 14

🎯 Benefits:
• Multi-step reasoning
• Tool chaining
• Adaptive problem solving
• Explainable decisions

⚠️  Considerations:
• Higher token usage
• Requires larger models for best results
• Slower than direct tool calls
• Better for complex tasks

📖 Reference:
Paper: "ReAct: Synergizing Reasoning and Acting in Language Models"
Link: https://arxiv.org/abs/2210.03629
""")


def main():
    print("\n" + "🧠 " * 30)
    print("ReAct Agent Demonstration")
    print("Using LangGraph's Built-in create_react_agent")
    print("🧠 " * 30)
    
    print("\n⚠️  Make sure your local LLM server is running:")
    print("   cd src/local_llm_server")
    print("   docker-compose -f docker-compose-single.yml up -d\n")
    
    input("Press Enter to start demonstrations...")
    
    try:
        # Show ReAct information
        show_react_info()
        input("\nPress Enter to continue to Demo 1...")
        
        # Demo 1: Direct ReAct usage
        demo_react_agent_direct()
        input("\nPress Enter to continue to Demo 2...")
        
        # Demo 2: ReAct as tool
        demo_react_as_tool()
        input("\nPress Enter to continue to Demo 3...")
        
        # Demo 3: Comparison
        demo_react_comparison()
        
        print("\n" + "=" * 70)
        print("✅ All ReAct demonstrations completed!")
        print("=" * 70)
        print("\n💡 Tips:")
        print("   • Use ReAct for complex multi-step problems")
        print("   • Use basic tools for simple, direct tasks")
        print("   • ReAct requires more tokens and better models")
        print("   • Consider task complexity when choosing approach")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("1. Local LLM server is running")
        print("2. langgraph and langchain packages installed")
        print("3. Sufficient context window (recommend 2048+ tokens)")


if __name__ == "__main__":
    main()
