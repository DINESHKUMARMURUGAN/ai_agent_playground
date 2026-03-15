"""
Tools for the Plan-Execute Agent

This module provides various tools that the agent can use during execution,
including a ReAct agent for complex reasoning tasks.
"""

from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from .local_llm_adapter import LocalLLMAdapter, create_local_llm
import subprocess
import json
from ddgs import DDGS


# ============================================================================
# Basic Utility Tools
# ============================================================================

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    
    Args:
        expression: A mathematical expression to evaluate (e.g., "2 + 2 * 3")
        
    Returns:
        The result of the calculation as a string
        
    Example:
        calculator("10 + 5 * 2") -> "20"
    """
    try:
        # Use eval safely for mathematical expressions only
        # Remove any non-mathematical characters
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return f"Error: Invalid characters in expression. Use only: {allowed_chars}"
        
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def python_executor(code: str) -> str:
    """
    Execute Python code and return the output.
    
    Args:
        code: Python code to execute
        
    Returns:
        The stdout output from executing the code
        
    Example:
        python_executor("print('Hello, World!')") -> "Hello, World!"
    """
    try:
        result = subprocess.run(
            ["python", "-c", code],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            return result.stdout.strip() or "Code executed successfully (no output)"
        else:
            return f"Error: {result.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (>5 seconds)"
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo and return results.
    
    Args:
        query: The search query
        max_results: Maximum number of results to return (default: 5)
        
    Returns:
        Search results with titles, snippets, and URLs
        
    Example:
        web_search("Python programming") -> "1. Title: ..., URL: ..., Snippet: ..."
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            
            if not results:
                return f"No results found for query: {query}"
            
            formatted_results = []
            for i, result in enumerate(results, 1):
                title = result.get('title', 'No title')
                url = result.get('href', 'No URL')
                snippet = result.get('body', 'No description')
                formatted_results.append(
                    f"{i}. {title}\n   URL: {url}\n   {snippet[:200]}..."
                )
            
            return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error searching web: {str(e)}"


@tool
def web_search_news(query: str, max_results: int = 5) -> str:
    """
    Search for news articles using DuckDuckGo.
    
    Args:
        query: The search query
        max_results: Maximum number of results to return (default: 5)
        
    Returns:
        News results with titles, sources, and URLs
        
    Example:
        web_search_news("AI developments 2026") -> "1. Title: ..., Source: ..., URL: ..."
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.news(query, max_results=max_results))
            
            if not results:
                return f"No news results found for query: {query}"
            
            formatted_results = []
            for i, result in enumerate(results, 1):
                title = result.get('title', 'No title')
                url = result.get('url', 'No URL')
                source = result.get('source', 'Unknown source')
                date = result.get('date', 'No date')
                snippet = result.get('body', 'No description')
                formatted_results.append(
                    f"{i}. {title}\n   Source: {source} | Date: {date}\n   URL: {url}\n   {snippet[:150]}..."
                )
            
            return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error searching news: {str(e)}"


@tool
def web_search_deep(query: str, max_results: int = 2) -> str:
    """
    Enhanced web search that scrapes actual webpage content and extracts relevant information.
    Use this for in-depth research when you need detailed information beyond snippets.
    
    Args:
        query: The search query
        max_results: Number of pages to scrape (default: 2, max: 3 to avoid timeouts)
        
    Returns:
        Search results with scraped and extracted content
        
    Example:
        web_search_deep("what is happening in Iran") -> Detailed information from actual webpages
    """
    try:
        from .web_scraper import search_and_scrape
        
        # Don't use LLM for map-reduce within tools to avoid circular dependency
        # Just scrape and return content
        result = search_and_scrape(
            query=query,
            num_results=min(max_results, 3),  # Limit to 3 to avoid timeouts
            llm_call_func=None,
            scrape_content=True,
            use_map_reduce=False
        )
        
        return result
        
    except Exception as e:
        return f"Error in deep search: {str(e)}"


@tool
def file_reader(filepath: str) -> str:
    """
    Read contents from a file.
    
    Args:
        filepath: Path to the file to read
        
    Returns:
        The file contents (limited to first 1000 characters)
        
    Example:
        file_reader("/tmp/test.txt") -> "file contents..."
    """
    try:
        with open(filepath, 'r') as f:
            content = f.read(1000)  # Limit to 1000 chars
        return content
    except FileNotFoundError:
        return f"Error: File '{filepath}' not found"
    except PermissionError:
        return f"Error: Permission denied to read '{filepath}'"
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def string_reverser(text: str) -> str:
    """
    Reverse a string.
    
    Args:
        text: The text to reverse
        
    Returns:
        The reversed text
        
    Example:
        string_reverser("hello") -> "olleh"
    """
    return text[::-1]


@tool
def word_counter(text: str) -> str:
    """
    Count words in a text.
    
    Args:
        text: The text to analyze
        
    Returns:
        Word count statistics
        
    Example:
        word_counter("hello world hello") -> "Total words: 3, Unique words: 2"
    """
    words = text.split()
    unique_words = set(words)
    return f"Total words: {len(words)}, Unique words: {len(unique_words)}"


# ============================================================================
# ReAct Agent Tool (Tool that uses another agent)
# ============================================================================

class ReActAgentTool:
    """
    A tool that wraps a ReAct agent for complex reasoning tasks.
    
    This uses LangGraph's prebuilt create_react_agent to create an agent
    that can reason through problems and use tools.
    
    Note: This requires a ChatModel compatible LLM (not LocalLLMAdapter).
    Use with langchain_openai.ChatOpenAI or similar.
    """
    
    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        temperature: float = 0.7,
        max_tokens: int = 512,
        tools: Optional[List] = None,
        name: str = "react_reasoner",
        description: str = "Use this for complex reasoning tasks that require multiple steps of thought"
    ):
        """
        Initialize the ReAct agent tool.
        
        Args:
            api_base: Base URL for local LLM server
            temperature: Sampling temperature
            max_tokens: Maximum tokens per generation
            tools: List of tools the ReAct agent can use
            name: Name of the tool
            description: Description of when to use this tool
        """
        # Import here to avoid circular dependency
        from langchain_openai import ChatOpenAI
        import os
        
        # Ensure API key is set (dummy for local)
        if 'OPENAI_API_KEY' not in os.environ:
            os.environ['OPENAI_API_KEY'] = 'dummy-key'
        
        self.name = name
        self.description = description
        
        # Create ChatOpenAI instance pointing to local server
        # This is compatible with create_react_agent
        self.llm = ChatOpenAI(
            base_url=api_base,
            model="local-model",  # This can be any string for local server
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        # Default tools for the ReAct agent - use all basic tools
        if tools is None:
            tools = get_basic_tools()
        
        # Create the ReAct agent with all tools
        self.agent = create_react_agent(self.llm, tools)
    
    def __call__(self, query: str) -> str:
        """
        Execute the ReAct agent on a query.
        
        Args:
            query: The question or task for the agent
            
        Returns:
            The agent's response
        """
        try:
            result = self.agent.invoke({"messages": [("user", query)]})
            
            # Extract the final message
            if result and "messages" in result:
                final_message = result["messages"][-1]
                if hasattr(final_message, "content"):
                    return final_message.content
                return str(final_message)
            
            return str(result)
        except Exception as e:
            return f"ReAct agent error: {str(e)}"
    
    def as_tool(self):
        """
        Convert this to a LangChain tool.
        
        Returns:
            A LangChain tool wrapper
        """
        @tool
        def react_agent_tool(query: str) -> str:
            """Use this for complex multi-step reasoning tasks. This agent can break down problems, use tools, and reason through solutions."""
            return self(query)
        
        return react_agent_tool


# ============================================================================
# Tool Collections
# ============================================================================

def get_basic_tools() -> List:
    """
    Get the basic set of tools.
    
    Returns:
        List of basic tools (calculator, python_executor, web_search, etc.)
    """
    return [
        calculator,
        python_executor,
        web_search,
        web_search_news,
        web_search_deep,  # Enhanced search with scraping
        file_reader,
        string_reverser,
        word_counter,
    ]


def get_tools_with_react(
    api_base: str = "http://localhost:8000/v1",
    temperature: float = 0.7,
    max_tokens: int = 512
) -> List:
    """
    Get tools including a ReAct agent.
    
    Args:
        api_base: Base URL for local LLM
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        
    Returns:
        List of tools including ReAct agent
    """
    # Create ReAct agent tool
    react_tool = ReActAgentTool(
        api_base=api_base,
        temperature=temperature,
        max_tokens=max_tokens,
        name="react_reasoner",
        description="Use this for complex multi-step reasoning tasks. "
                   "This agent can break down problems, use tools, and reason through solutions."
    )
    
    # Return all tools
    return get_basic_tools() + [react_tool.as_tool()]


def get_all_tools(
    api_base: str = "http://localhost:8000/v1",
    temperature: float = 0.7,
    max_tokens: int = 512
) -> List:
    """
    Get all available tools.
    
    Args:
        api_base: Base URL for local LLM
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        
    Returns:
        List of all available tools
    """
    return get_tools_with_react(api_base, temperature, max_tokens)


# ============================================================================
# Tool Execution Helper
# ============================================================================

def execute_tool_by_name(tool_name: str, tool_input: str, tools: List) -> str:
    """
    Execute a tool by name.
    
    Args:
        tool_name: Name of the tool to execute
        tool_input: Input for the tool
        tools: List of available tools
        
    Returns:
        Result from tool execution
    """
    for tool in tools:
        if tool.name == tool_name:
            try:
                return tool.invoke(tool_input)
            except Exception as e:
                return f"Error executing {tool_name}: {str(e)}"
    
    return f"Tool '{tool_name}' not found. Available tools: {[t.name for t in tools]}"


def get_tool_descriptions(tools: List) -> str:
    """
    Get formatted descriptions of all tools with usage examples.
    
    Args:
        tools: List of tools
        
    Returns:
        Formatted string with tool descriptions and examples
    """
    descriptions = []
    
    # Add usage examples for common tools
    examples = {
        "calculator": "USE_TOOL[calculator](2+2*3)",
        "python_executor": "USE_TOOL[python_executor](print(sum([1,2,3,4,5])))",
        "web_search": "USE_TOOL[web_search](latest AI news)",
        "web_search_news": "USE_TOOL[web_search_news](artificial intelligence)",
        "file_reader": "USE_TOOL[file_reader](README.md)",
        "string_reverser": "USE_TOOL[string_reverser](hello world)",
        "word_counter": "USE_TOOL[word_counter](count these words)",
    }
    
    for tool in tools:
        desc = f"- {tool.name}: {tool.description}"
        if tool.name in examples:
            desc += f"\n  Example: {examples[tool.name]}"
        descriptions.append(desc)
    
    return "\n".join(descriptions)
