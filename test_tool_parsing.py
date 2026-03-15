"""
Test script for tool parsing in plan-execute agent
"""
import re

def parse_tool_call(llm_response: str) -> tuple:
    """
    Parse the LLM response and extract tool name and input.
    
    Returns:
        (tool_name, tool_input, success, error_msg)
    """
    # Clean the response - take only first line if multiple lines
    first_line = llm_response.split('\n')[0].strip()
    
    # Define valid tools
    valid_tools = ['web_search', 'web_search_news', 'web_search_deep', 
                  'calculator', 'python_executor', 'react_agent',
                  'file_reader', 'string_reverser', 'word_counter']
    
    # Try multiple patterns to catch different formats
    patterns = [
        (r'TOOL:\s*(\w+)\s*\|\s*INPUT:\s*(.+?)$', 'TOOL: name | INPUT: input'),
        (r'(\w+)\s*\|\s*INPUT:\s*(.+?)$', 'name | INPUT: input'),
        (r'TOOL:\s*(\w+)\s*\(([^)]*)\)', 'TOOL: name(input)'),
        (r'USE_TOOL\[(\w+)\]\(([^)]*)\)', 'USE_TOOL[name](input)'),
        (r'^(\w+)\("([^"]*)"\)$', 'tool_name("input")'),
        (r'^(\w+)\(([^)]+)\)$', 'tool_name(input)'),
    ]
    
    for pattern, description in patterns:
        match = re.search(pattern, first_line, re.IGNORECASE)
        if match:
            tool_name = match.group(1).strip()
            tool_input = match.group(2).strip() if len(match.groups()) > 1 else ""
            
            # Remove surrounding quotes from input if present
            tool_input = tool_input.strip('"').strip("'").strip()
            
            if tool_name in valid_tools:
                return (tool_name, tool_input, True, f"Matched pattern: {description}")
    
    # Fallback: try to extract tool name and input more aggressively
    fallback_match = re.search(r'(\w+)\s*\|\s*(?:INPUT:\s*)?(.+?)$', first_line, re.IGNORECASE)
    if fallback_match:
        tool_name = fallback_match.group(1).strip()
        tool_input = fallback_match.group(2).strip().strip('"').strip("'").strip()
        
        if tool_name in valid_tools:
            return (tool_name, tool_input, True, "Matched fallback pattern")
    
    return (None, None, False, f"Could not parse: '{first_line}'")


# Test cases
test_cases = [
    ('web_search | INPUT: "today\'s news"', True, 'web_search', 'today\'s news'),
    ('web_search | INPUT: today\'s news', True, 'web_search', 'today\'s news'),
    ('TOOL: web_search | INPUT: today\'s news', True, 'web_search', 'today\'s news'),
    ('web_search_news | INPUT: India news', True, 'web_search_news', 'India news'),
    ('calculator | INPUT: 5+3', True, 'calculator', '5+3'),
    ('USE_TOOL[web_search](vitamin D)', True, 'web_search', 'vitamin D'),
    ('TOOL: calculator(10*5)', True, 'calculator', '10*5'),
    ('web_search("test query")', True, 'web_search', 'test query'),
    ('invalid_tool | INPUT: test', False, None, None),
    ('web_search', False, None, None),
]

print("="*80)
print("TOOL PARSING TEST SUITE")
print("="*80)

passed = 0
failed = 0

for i, (test, should_pass, expected_tool, expected_input) in enumerate(test_cases, 1):
    print(f"\n[Test {i}] Input: {test}")
    tool_name, tool_input, success, msg = parse_tool_call(test)
    
    if should_pass:
        if success and tool_name == expected_tool and tool_input == expected_input:
            print(f"  ✓ SUCCESS")
            print(f"  Tool: {tool_name}")
            print(f"  Input: {tool_input}")
            print(f"  Info: {msg}")
            passed += 1
        else:
            print(f"  ✗ FAILED")
            print(f"  Expected tool: {expected_tool}, got: {tool_name}")
            print(f"  Expected input: {expected_input}, got: {tool_input}")
            print(f"  Error: {msg}")
            failed += 1
    else:
        if not success:
            print(f"  ✓ CORRECTLY FAILED")
            print(f"  Info: {msg}")
            passed += 1
        else:
            print(f"  ✗ UNEXPECTEDLY PASSED")
            print(f"  Tool: {tool_name}, Input: {tool_input}")
            failed += 1

print("\n" + "="*80)
print(f"Results: {passed} passed, {failed} failed out of {len(test_cases)} tests")
print("="*80)
