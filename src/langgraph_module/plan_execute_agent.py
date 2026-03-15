"""
Plan-and-Execute Agent using LangGraph and local LLM

This implements a plan-and-execute pattern following the official LangGraph tutorial:
https://www.baihezi.com/mirrors/langgraph/tutorials/plan-and-execute/plan-and-execute/

The agent follows this workflow:
1. Planner: Creates an initial plan
2. Agent (Executor): Executes the first step in the plan
3. Replanner: Either finishes with a response OR updates the plan
4. Loop back to Agent if more steps remain
"""

from typing import List, Dict, Any, TypedDict, Annotated, Tuple, Optional
import operator
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from .local_llm_adapter import LocalLLMAdapter, create_local_llm
from .tools import get_tool_descriptions, execute_tool_by_name


class Plan(BaseModel):
    """Plan to follow in future"""
    steps: List[str] = Field(
        description="different steps to follow, should be in sorted order"
    )


class Response(BaseModel):
    """Response to user."""
    response: str


class PlanExecuteState(TypedDict):
    """State for the plan-execute agent."""
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple], operator.add]
    response: str


class PlanExecuteAgent:
    """
    A plan-and-execute agent that uses a local LLM.
    
    The agent follows this workflow:
    1. Create a plan with multiple steps
    2. Execute the first step
    3. Replan based on results (either finish or continue)
    4. Repeat steps 2-3 until done
    """
    
    def __init__(
        self,
        llm: LocalLLMAdapter,
        max_steps: int = 5,
        tools: Optional[List] = None,
        callback_handler=None,
    ):
        """
        Initialize the plan-execute agent.
        
        Args:
            llm: Local LLM adapter instance
            max_steps: Maximum number of plan steps
            tools: Optional list of tools the agent can use
            callback_handler: Optional callback for streaming updates
        """
        self.llm = llm
        self.max_steps = max_steps
        self.tools = tools or []
        self.callback_handler = callback_handler
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        
        # Define the graph
        workflow = StateGraph(PlanExecuteState)
        
        # Add nodes
        workflow.add_node("planner", self._plan)
        workflow.add_node("agent", self._execute_step)
        workflow.add_node("replan", self._replan)
        
        # Add edges
        workflow.set_entry_point("planner")
        
        # From plan we go to agent
        workflow.add_edge("planner", "agent")
        
        # From agent, we replan
        workflow.add_edge("agent", "replan")
        
        # Conditional edge from replan
        workflow.add_conditional_edges(
            "replan",
            self._should_end,
            {
                "True": END,
                "False": "agent",
            }
        )
        
        return workflow.compile()
    
    def _plan(self, state: PlanExecuteState) -> Dict[str, Any]:
        """
        Create a plan to solve the task.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with plan
        """
        # Get tools information for planning
        tools_text = ""
        if self.tools:
            tools_text = f"\nAvailable tools: {', '.join([t.name for t in self.tools])}\n"
        
        planning_prompt = f"""Create a simple plan to solve this objective using the available tools.{tools_text}

Objective: {state['input']}

CRITICAL: Keep it EXTREMELY simple - usually just 1 step!

Guidelines:
- For pure math (5+3, 10*2): 1. Calculate [expression]
- For news queries: 1. Search for [topic] news
- For information/recommendations/questions: 1. Search for [query]
- For "what is" questions: 1. Search for [topic]

BAD examples (DON'T do this):
- "Calculate the recommended dosage..." (when user asks about supplements)
- Multiple analysis/calculation steps for non-math queries
- Reversing strings or counting words unnecessarily

GOOD examples:
- "5+3" → 1. Calculate 5+3
- "India news" → 1. Search for India news
- "best vitamin D supplement" → 1. Search for best vitamin D supplement for infants
- "what is Python" → 1. Search for Python programming language

List (max {self.max_steps} steps):"""
        
        response = self.llm._call(planning_prompt)
        
        # Parse the plan into steps
        steps = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                # Remove numbering and bullets
                step = line.lstrip('0123456789.-•) ').strip()
                if step:
                    steps.append(step)
        
        # Limit to max_steps
        steps = steps[:self.max_steps]
        
        # Notify callback about the plan
        if self.callback_handler and hasattr(self.callback_handler, 'on_plan_created'):
            self.callback_handler.on_plan_created(steps)
        
        return {"plan": steps}
    
    def _execute_step(self, state: PlanExecuteState) -> Dict[str, Any]:
        """
        Execute the first step in the current plan using the agent executor.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with step result added to past_steps
        """
        # Check if there are steps to execute
        if not state.get("plan") or len(state["plan"]) == 0:
            return {"past_steps": []}
        
        task = state["plan"][0]
        
        # Use the agent executor to handle the task
        result = self._agent_executor(task, state)
        
        return {
            "past_steps": [(task, result)]
        }
    
    def _agent_executor(self, task: str, state: PlanExecuteState) -> str:
        """
        Execute a task using LLM with tool calling capability.
        Similar to ReAct agent but simplified for plan-execute pattern.
        
        Args:
            task: The task to execute
            state: Current agent state for context
            
        Returns:
            Result of executing the task
        """
        # Build context from past steps
        context = ""
        if state.get("past_steps"):
            past_steps_list = []
            for step_task, step_result in state["past_steps"]:
                # Truncate long results to avoid context overflow
                truncated_result = str(step_result)[:200] + "..." if len(str(step_result)) > 200 else str(step_result)
                past_steps_list.append(f"Task: {step_task}\nResult: {truncated_result}")
            context = "\n\n".join(past_steps_list)
        
        # Get tool descriptions
        tools_desc = get_tool_descriptions(self.tools) if self.tools else "No tools available"
        
        # Create agent prompt - inspired by the reference implementation
        agent_prompt = f"""You are an AI agent executor. Execute the given task using available tools.

Task to execute: {task}

Original objective: {state['input']}

Available tools:
{tools_desc}

Previous steps completed:
{context if context else "None"}

INSTRUCTIONS:
1. Analyze the task carefully
2. Choose the most appropriate tool
3. Respond in EXACTLY this format: TOOL: tool_name | INPUT: tool_input

Examples:
- TOOL: web_search | INPUT: best vitamin D supplements for 9 week old
- TOOL: calculator | INPUT: 5+3
- TOOL: web_search_news | INPUT: today's news

Your response:"""
        
        # Notify callback about thinking
        if self.callback_handler:
            self.callback_handler.on_agent_thinking(task)
        
        # Get LLM response
        llm_response = self.llm._call(agent_prompt).strip()
        
        # Notify callback about LLM decision
        if self.callback_handler:
            self.callback_handler.on_llm_decision(llm_response)
        
        # Parse and execute tool call
        result = self._parse_and_execute_tool(llm_response, task, state)
        
        # Notify callback about tool execution
        if self.callback_handler and result:
            self.callback_handler.on_tool_result(result)
        
        return result
    
    def _parse_and_execute_tool(self, llm_response: str, task: str, state: PlanExecuteState) -> str:
        """
        Parse the LLM response and execute the specified tool.
        
        Args:
            llm_response: Response from LLM
            task: Original task
            state: Current state
            
        Returns:
            Tool execution result
        """
        import re
        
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
                    # Execute the tool
                    result = execute_tool_by_name(tool_name, tool_input, self.tools)
                    return result
        
        # Fallback: try to extract tool name and input more aggressively
        # Look for pattern: tool_name followed by | INPUT: or just any text after |
        fallback_match = re.search(r'(\w+)\s*\|\s*(?:INPUT:\s*)?(.+?)$', first_line, re.IGNORECASE)
        if fallback_match:
            tool_name = fallback_match.group(1).strip()
            tool_input = fallback_match.group(2).strip().strip('"').strip("'").strip()
            
            if tool_name in valid_tools:
                result = execute_tool_by_name(tool_name, tool_input, self.tools)
                return result
        
        # If no valid tool found, return error message with what we tried to parse
        return f"Error: Could not parse tool call from: '{first_line}'. Expected format like 'web_search | INPUT: query'"
    
    def _process_tool_calls(self, text: str) -> str:
        """
        Process tool calls in the text and execute them.
        
        Args:
            text: Text that may contain tool calls
            
        Returns:
            Text with tool calls replaced by their results
        """
        import re
        
        # Try multiple patterns to catch different formats
        patterns = [
            r'USE_TOOL\[(\w+)\]\(([^)]*)\)',  # USE_TOOL[name](input)
            r'USE_TOOL\[(\w+)\]',              # USE_TOOL[name] (no parens)
            r'USE_(\w+)\(([^)]*)\)',           # USE_name(input)
            r'(\w+)\("([^"]*)"\)',             # tool_name("input") - with quotes
            r'(\w+)\(([^)]+)\)',               # tool_name(input) - without quotes
        ]
        
        matches = []
        for pattern in patterns:
            found = re.findall(pattern, text)
            if found:
                # Normalize matches to (tool_name, tool_input) format
                for match in found:
                    if isinstance(match, tuple):
                        if len(match) == 2:
                            tool_name, tool_input = match
                            # Only accept valid tool names
                            if tool_name in ['web_search', 'web_search_news', 'web_search_deep', 
                                           'calculator', 'python_executor', 'react_agent']:
                                matches.append((tool_name, tool_input))
                        elif len(match) == 1:
                            matches.append((match[0], ""))
                    else:
                        matches.append((match, ""))
                if matches:  # Only break if we found valid tool matches
                    break
        
        if not matches:
            # If no pattern matched, return original text
            return text
        
        # Execute each tool call
        result_parts = []
        for tool_name, tool_input in matches:
            tool_input = tool_input.strip().strip('"').strip("'")  # Remove quotes if present
            tool_result = execute_tool_by_name(tool_name, tool_input, self.tools)
            result_parts.append(f"{tool_name}: {tool_result}")
        
        return "; ".join(result_parts)
    
    def _replan(self, state: PlanExecuteState) -> Dict[str, Any]:
        """
        Replan based on executed steps or finish if done.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with either new plan or final response
        """
        # Build past steps summary
        past_steps_text = ""
        if state.get("past_steps"):
            past_steps_text = "\n".join(
                [f"- {task}\n  Result: {result}" for task, result in state["past_steps"]]
            )
        
        # Check if we have actual results - if so, we can likely finish
        has_results = any(
            not str(result).startswith("Error") and 
            len(str(result).strip()) > 0 and
            str(result).strip() not in ["", "None", "[]", "{}", "none", "null"]
            for _, result in state.get("past_steps", [])
        )
        
        # For simple queries (like math), finish after first successful execution
        original_input = state.get("input", "").lower()
        is_simple_query = any(op in original_input for op in ["+", "-", "*", "/", "×", "÷"])
        is_search_query = any(word in original_input for word in ["news", "search", "find", "what is", "who is", "when", "where"])
        
        # If it's a simple math query and we have a result, finish immediately
        if is_simple_query and len(state.get("past_steps", [])) >= 1:
            last_result = state["past_steps"][-1][1]
            # Check if result looks like a number or valid answer
            if last_result and not str(last_result).startswith("Error"):
                return {"response": str(last_result)}
        
        # If it's a search query and we have results, finish immediately
        if is_search_query and len(state.get("past_steps", [])) >= 1:
            last_result = state["past_steps"][-1][1]
            # More lenient check - if we have any non-error result, use it
            if last_result and not str(last_result).startswith("Error"):
                # Even if result seems short, it might be valid
                if len(str(last_result)) > 10 or has_results:
                    return {"response": str(last_result)}
        
        # Build original plan text
        original_plan = "\n".join([f"{i+1}. {step}" for i, step in enumerate(state["plan"])])
        
        replan_prompt = f"""Check if the objective is complete.

Objective: {state['input']}
Plan: {original_plan}
Executed: {past_steps_text}

If you have a REAL RESULT (number, data, news, information, etc.), respond: FINAL: [the result]
Otherwise, list remaining steps.

Response:"""
        
        output = self.llm._call(replan_prompt).strip()
        
        # Check if this is a final response
        if output.startswith("FINAL:") or (has_results and len(state.get("past_steps", [])) >= len(state.get("plan", []))):
            # Extract final answer
            if output.startswith("FINAL:"):
                final_text = output.replace("FINAL:", "").strip()
            else:
                # Use the last result directly
                final_text = state["past_steps"][-1][1] if state.get("past_steps") else output
            
            # Ensure we have a response
            if not final_text or final_text.strip() in ["", "None", "none"]:
                final_text = state["past_steps"][-1][1] if state.get("past_steps") else "Task completed"
            
            return {"response": final_text}
        else:
            # Parse remaining steps
            remaining_steps = []
            for line in output.split('\n'):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                    # Remove numbering and bullets
                    step = line.lstrip('0123456789.-•) ').strip()
                    if step:
                        remaining_steps.append(step)
            
            # If no remaining steps parsed but we have results, finish
            if not remaining_steps and has_results:
                final_text = state["past_steps"][-1][1] if state.get("past_steps") else "Task completed"
                return {"response": final_text}
            
            # Limit to max_steps
            remaining_steps = remaining_steps[:self.max_steps]
            
            return {"plan": remaining_steps}
    
    def _should_end(self, state: PlanExecuteState) -> str:
        """
        Decide whether to end or continue executing steps.
        
        Args:
            state: Current agent state
            
        Returns:
            "True" if done, "False" if continue
        """
        if "response" in state and state["response"]:
            return "True"
        else:
            return "False"
    
    def run(self, task: str) -> Dict[str, Any]:
        """
        Run the agent on a task.
        
        Args:
            task: The task to solve
            
        Returns:
            Dictionary with plan, steps, and final response
        """
        initial_state = {
            "input": task,
            "plan": [],
            "past_steps": [],
            "response": "",
        }
        
        config = {"recursion_limit": 50}
        result = self.graph.invoke(initial_state, config)
        
        return {
            "task": task,
            "plan": result["plan"],
            "steps": [f"Step: {task}\nResult: {res}" 
                     for task, res in result.get("past_steps", [])],
            "final_answer": result.get("response", ""),
        }
    
    async def arun(self, task: str) -> Dict[str, Any]:
        """
        Run the agent asynchronously.
        
        Args:
            task: The task to solve
            
        Returns:
            Dictionary with plan, steps, and final response
        """
        initial_state = {
            "input": task,
            "plan": [],
            "past_steps": [],
            "response": "",
        }
        
        config = {"recursion_limit": 50}
        result = await self.graph.ainvoke(initial_state, config)
        
        return {
            "task": task,
            "plan": result["plan"],
            "steps": [f"Step: {task}\nResult: {res}" 
                     for task, res in result.get("past_steps", [])],
            "final_answer": result.get("response", ""),
        }


def create_plan_execute_agent(
    api_base: str = "http://localhost:8000/v1",
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_steps: int = 5,
    tools: Optional[List] = None,
    use_react: bool = False,
) -> PlanExecuteAgent:
    """
    Create a plan-execute agent with local LLM.
    
    Args:
        api_base: Base URL for the local LLM API
        temperature: Sampling temperature
        max_tokens: Maximum tokens per generation
        max_steps: Maximum number of plan steps
        tools: Optional list of tools for the agent to use
        use_react: If True, include ReAct agent as a tool
        
    Returns:
        Configured PlanExecuteAgent instance
    """
    llm = create_local_llm(
        api_base=api_base,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    # Set up tools if requested
    if use_react and tools is None:
        from .tools import get_tools_with_react
        tools = get_tools_with_react(api_base, temperature, max_tokens)
    elif tools is None:
        from .tools import get_basic_tools
        tools = get_basic_tools()
    
    return PlanExecuteAgent(llm=llm, max_steps=max_steps, tools=tools)
