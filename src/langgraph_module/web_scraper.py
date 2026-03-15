"""
Web Scraper Tool with Content Extraction and Map-Reduce

This module provides web scraping capabilities with:
- Content extraction from URLs
- Text chunking for large content
- Map-reduce pattern for content summarization/refinement
"""

from typing import List, Dict, Any, Optional
import re
from ddgs import DDGS


def scrape_url(url: str, max_chars: int = 10000) -> str:
    """
    Scrape content from a URL and extract clean text.
    
    Args:
        url: URL to scrape
        max_chars: Maximum characters to extract
        
    Returns:
        Extracted text content
    """
    try:
        import requests
        from bs4 import BeautifulSoup
        
        # Set headers to mimic a browser
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Get text
        text = soup.get_text()
        
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        # Limit size
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        
        return text
        
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: Text to chunk
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end within last 100 chars
            last_period = text.rfind('.', end - 100, end)
            last_newline = text.rfind('\n', end - 100, end)
            break_point = max(last_period, last_newline)
            
            if break_point > start:
                end = break_point + 1
        
        chunks.append(text[start:end].strip())
        start = end - overlap
    
    return chunks


def map_reduce_content(
    chunks: List[str],
    query: str,
    llm_call_func,
    max_tokens: int = 400
) -> str:
    """
    Apply map-reduce pattern to extract relevant information from chunks.
    
    Args:
        chunks: List of text chunks
        query: User's search query
        llm_call_func: Function to call LLM (takes prompt string, returns response)
        max_tokens: Max tokens for LLM response
        
    Returns:
        Refined summary of relevant content
    """
    if not chunks:
        return "No content to process"
    
    # Map phase: Extract relevant info from each chunk
    mapped_results = []
    
    for i, chunk in enumerate(chunks[:5]):  # Limit to first 5 chunks to save tokens
        map_prompt = f"""Extract key information relevant to this query: "{query}"

Content:
{chunk[:800]}

Extract ONLY the most relevant facts, dates, names, or details. Be concise (2-3 sentences max).

Relevant information:"""
        
        try:
            result = llm_call_func(map_prompt)
            if result and len(result.strip()) > 10:
                mapped_results.append(result.strip())
        except Exception as e:
            continue
    
    if not mapped_results:
        # Fallback: return first chunk if map phase fails
        return chunks[0][:500] + "..."
    
    # Reduce phase: Combine and refine mapped results
    combined = "\n\n".join(mapped_results)
    
    reduce_prompt = f"""Synthesize this information to answer: "{query}"

Information gathered:
{combined[:1500]}

Provide a clear, concise answer (3-5 sentences):"""
    
    try:
        final_answer = llm_call_func(reduce_prompt)
        return final_answer.strip()
    except Exception as e:
        # Fallback: return combined mapped results
        return combined[:800] + "..."


def search_and_scrape(
    query: str,
    num_results: int = 3,
    llm_call_func = None,
    scrape_content: bool = True,
    use_map_reduce: bool = False
) -> str:
    """
    Search the web, optionally scrape results, and refine content.
    
    Args:
        query: Search query
        num_results: Number of search results to process
        llm_call_func: Optional LLM function for map-reduce (function that takes prompt and returns response)
        scrape_content: Whether to scrape actual content from URLs
        use_map_reduce: Whether to use map-reduce to refine content
        
    Returns:
        Formatted search results with optional scraped/refined content
    """
    try:
        # Get search results
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))
        
        if not results:
            return f"No results found for: {query}"
        
        output_parts = []
        
        for i, result in enumerate(results, 1):
            title = result.get('title', 'No title')
            url = result.get('href', '')
            snippet = result.get('body', '')
            
            output_parts.append(f"\n{'='*80}")
            output_parts.append(f"Result {i}: {title}")
            output_parts.append(f"URL: {url}")
            output_parts.append(f"Snippet: {snippet}")
            
            # Scrape actual content if requested
            if scrape_content and url:
                content = scrape_url(url, max_chars=5000)
                
                if not content.startswith("Error"):
                    # Apply map-reduce if LLM function provided
                    if use_map_reduce and llm_call_func:
                        chunks = chunk_text(content, chunk_size=1000, overlap=100)
                        refined = map_reduce_content(chunks, query, llm_call_func, max_tokens=400)
                        output_parts.append(f"\n📄 Refined Content:\n{refined}")
                    else:
                        # Just show first part of scraped content
                        preview = content[:500] + "..." if len(content) > 500 else content
                        output_parts.append(f"\n📄 Content Preview:\n{preview}")
                else:
                    output_parts.append(f"\n⚠️ {content}")
        
        return "\n".join(output_parts)
        
    except Exception as e:
        return f"Error in search_and_scrape: {str(e)}"


# Install required packages check
def check_dependencies():
    """Check if required packages are installed"""
    try:
        import requests
        import bs4
        return True
    except ImportError as e:
        return False
