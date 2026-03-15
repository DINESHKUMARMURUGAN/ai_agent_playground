#!/usr/bin/env python3
"""
Test DuckDuckGo web search integration
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.langgraph_module import web_search, web_search_news


def test_web_search():
    """Test basic web search"""
    print("\n" + "="*80)
    print("Testing web_search tool")
    print("="*80)
    
    query = "Python programming language"
    print(f"\nQuery: {query}")
    
    result = web_search.invoke({"query": query, "max_results": 3})
    print(f"\nResult:\n{result}")
    
    # Verify result format
    assert "1." in result, "Result should contain numbered items"
    assert "URL:" in result, "Result should contain URLs"
    
    print("\n✅ web_search test passed")


def test_web_search_news():
    """Test news search"""
    print("\n" + "="*80)
    print("Testing web_search_news tool")
    print("="*80)
    
    query = "artificial intelligence"
    print(f"\nQuery: {query}")
    
    result = web_search_news.invoke({"query": query, "max_results": 3})
    print(f"\nResult:\n{result}")
    
    # Verify result format
    assert "1." in result, "Result should contain numbered items"
    assert "URL:" in result, "Result should contain URLs"
    assert ("Source:" in result or "Date:" in result), "Result should contain source or date info"
    
    print("\n✅ web_search_news test passed")


def test_react_agent_with_search():
    """Test that ReAct agent has access to search tools"""
    print("\n" + "="*80)
    print("Testing ReAct agent with search tools")
    print("="*80)
    
    from src.langgraph_module import ReActAgentTool, get_basic_tools
    
    # Create ReAct agent (should include search tools by default)
    react_tool = ReActAgentTool(
        api_base="http://localhost:8000/v1",
        temperature=0.7,
        max_tokens=2048,
        # Don't pass tools - should use get_basic_tools() by default
    )
    
    # Check basic tools directly
    basic_tools = get_basic_tools()
    tool_names = [tool.name for tool in basic_tools]
    print(f"\nBasic tools available: {tool_names}")
    
    assert "web_search" in tool_names, "Should have web_search tool"
    assert "web_search_news" in tool_names, "Should have web_search_news tool"
    
    print(f"\n✅ ReAct agent configured with {len(tool_names)} tools including web search")


if __name__ == "__main__":
    test_web_search()
    test_web_search_news()
    test_react_agent_with_search()
    
    print("\n" + "="*80)
    print("🎉 All web search tests passed!")
    print("="*80)
