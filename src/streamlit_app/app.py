"""
Streamlit Web Interface for LangGraph Plan-Execute Agent

This app provides a simple chat interface where users can interact with the agent.
The agent will create plans, execute them using available tools, and provide responses.
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.langgraph_module import create_plan_execute_agent


# ============================================================================
# Configuration
# ============================================================================

# Default configuration
DEFAULT_CONFIG = {
    "api_base": "http://localhost:8000/v1",
    "temperature": 0.7,
    "max_tokens": 512,  # Keep low to leave room for input within 2048 context
    "use_react": True,  # Include ReAct agent as a tool
}


# ============================================================================
# Session State Management
# ============================================================================

def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "agent" not in st.session_state:
        st.session_state.agent = None
    
    if "config" not in st.session_state:
        st.session_state.config = DEFAULT_CONFIG.copy()


# ============================================================================
# Agent Creation
# ============================================================================

def create_agent():
    """Create or recreate the agent with current configuration"""
    config = st.session_state.config
    
    try:
        st.session_state.agent = create_plan_execute_agent(
            api_base=config["api_base"],
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            use_react=config["use_react"]
        )
        return True
    except Exception as e:
        st.error(f"Failed to create agent: {str(e)}")
        return False


# ============================================================================
# UI Components
# ============================================================================

def render_sidebar():
    """Render the sidebar with configuration options"""
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Base URL
        api_base = st.text_input(
            "API Base URL",
            value=st.session_state.config["api_base"],
            help="Base URL for the local LLM server"
        )
        
        # Temperature
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=st.session_state.config["temperature"],
            step=0.1,
            help="Controls randomness in responses (0=deterministic, 2=very random)"
        )
        
        # Max Tokens
        max_tokens = st.number_input(
            "Max Tokens",
            min_value=128,
            max_value=1024,
            value=st.session_state.config["max_tokens"],
            step=128,
            help="Maximum tokens per response (model has 2048 total context)"
        )
        
        # Use ReAct Agent
        use_react = st.checkbox(
            "Include ReAct Agent Tool",
            value=st.session_state.config["use_react"],
            help="Include ReAct agent for complex reasoning tasks"
        )
        
        # Update button
        if st.button("Apply Configuration", type="primary"):
            st.session_state.config = {
                "api_base": api_base,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "use_react": use_react
            }
            if create_agent():
                st.success("✅ Configuration applied!")
                st.rerun()
        
        st.divider()
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation"):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        
        # Agent info
        st.header("🤖 Agent Info")
        st.write(f"**Status:** {'🟢 Ready' if st.session_state.agent else '🔴 Not initialized'}")
        st.write(f"**Model:** Local LLM")
        st.write(f"**Tools:** {'With ReAct' if use_react else 'Basic tools'}")
        
        st.divider()
        
        # About
        st.header("ℹ️ About")
        st.markdown("""
        This is a plan-execute agent that:
        1. **Plans** - Creates a step-by-step plan
        2. **Executes** - Runs each step using tools
        3. **Replans** - Adjusts plan based on results
        
        **Available Tools:**
        - Calculator
        - Python Executor
        - Web Search (DuckDuckGo)
        - Web Search News
        - File Reader
        - String Reverser
        - Word Counter
        - ReAct Agent (optional)
        """)


def render_chat():
    """Render the chat interface"""
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            # If it's an assistant message with full result, show structured view
            if message["role"] == "assistant" and "full_result" in message and message["full_result"]:
                result = message["full_result"]
                
                # Show execution details in collapsible section
                with st.expander("🔍 View Execution Details", expanded=False):
                    # Show plan if available
                    if 'plan' in result and result['plan']:
                        st.markdown("**📋 Plan:**")
                        for i, step in enumerate(result['plan'], 1):
                            st.markdown(f"**{i}.** {step}")
                        st.divider()
                    
                    # Show execution steps if available
                    if 'steps' in result and result['steps']:
                        st.markdown("**⚙️ Execution Steps:**")
                        for step in result['steps']:
                            if "USE_TOOL" in step or "USE_" in step:
                                st.markdown(f"🔧 {step}")
                            elif "Result:" in step:
                                st.markdown(f"✓ {step}")
                            else:
                                st.markdown(f"• {step}")
            
            # Show final answer
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            try:
                # Ensure agent is created
                if st.session_state.agent is None:
                    create_agent()
                
                # Create placeholders for real-time updates
                status_placeholder = st.empty()
                plan_placeholder = st.empty()
                execution_placeholder = st.empty()
                
                # Create callback handler for streaming
                class StreamlitCallback:
                    def __init__(self):
                        self.execution_steps = []
                    
                    def on_plan_created(self, plan):
                        plan_content = "### 📋 Plan\n\n" + "\n".join([f"**{i}.** {step}" for i, step in enumerate(plan, 1)])
                        plan_placeholder.markdown(plan_content)
                    
                    def on_agent_thinking(self, task):
                        status_placeholder.info(f"🤔 Analyzing task: {task}")
                    
                    def on_llm_decision(self, decision):
                        status_placeholder.success(f"🧠 LLM Decision: {decision}")
                        self.execution_steps.append(f"**Decision:** {decision}")
                        execution_placeholder.markdown("\n\n".join(self.execution_steps))
                    
                    def on_tool_result(self, result):
                        # Truncate long results for display
                        display_result = str(result)[:300] + "..." if len(str(result)) > 300 else str(result)
                        self.execution_steps.append(f"**Result:** {display_result}")
                        execution_placeholder.markdown("\n\n".join(self.execution_steps))
                
                callback = StreamlitCallback()
                st.session_state.agent.callback_handler = callback
                
                # Create expandable section for execution details
                with st.status("🤖 Agent Working...", expanded=True) as status:
                    st.write("Planning and executing your request...")
                    
                    # Get response from agent
                    result = st.session_state.agent.run(prompt)
                    
                    # Display the plan
                    if isinstance(result, dict):
                        if 'plan' in result and result['plan']:
                            plan_placeholder.markdown("### 📋 Plan")
                            plan_content = "\n".join([f"**{i}.** {step}" for i, step in enumerate(result['plan'], 1)])
                            plan_placeholder.markdown(plan_content)
                            st.divider()
                        
                        # Extract final answer
                        if 'final_answer' in result:
                            response = result['final_answer']
                        else:
                            response = str(result)
                    elif isinstance(result, str):
                        response = result
                    else:
                        response = str(result)
                    
                    status.update(label="✅ Complete!", state="complete", expanded=False)
                
                # Display final answer in a clean box
                st.markdown("### 💬 Answer")
                st.markdown(response)
                
                # Add to message history (store full result for context)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "full_result": result if isinstance(result, dict) else None
                })
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })


# ============================================================================
# Main App
# ============================================================================

def main():
    """Main Streamlit app"""
    # Page config
    st.set_page_config(
        page_title="LangGraph Agent Chat",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Create agent if not exists
    if st.session_state.agent is None:
        create_agent()
    
    # Render UI
    render_sidebar()
    
    # Main content
    st.title("🤖 LangGraph Plan-Execute Agent")
    st.markdown("Ask me anything! I'll create a plan and execute it step by step.")
    
    # Render chat
    render_chat()


if __name__ == "__main__":
    main()
