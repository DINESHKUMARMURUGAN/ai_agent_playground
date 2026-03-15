#!/bin/bash
# Activation script for the AI Agent Playground virtual environment

# Check if we're already in the correct directory
if [[ ! -f "src/litellm_module/__init__.py" ]]; then
    echo "Error: Please run this script from the ai_agent_playground root directory"
    exit 1
fi

# Activate the virtual environment
echo "🚀 Activating AI Agent Playground virtual environment..."
source venv/bin/activate

# Set the Python path to include src
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"

echo "✅ Virtual environment activated!"
echo "📁 Project root: ${PWD}"
echo "🐍 Python version: $(python --version)"
echo "📦 LiteLLM version: $(python -c 'import litellm; print(litellm.__version__)')"

echo ""
echo "🔧 Available commands:"
echo "  python src/litellm_module/test_module.py    - Run module tests"
echo "  python src/litellm_module/examples.py       - Run usage examples (needs API keys)"
echo "  python -m src.litellm_module.examples       - Alternative way to run examples"
echo ""
echo "📋 Remember to set your API keys:"
echo "  export OPENAI_API_KEY='your-openai-key'"
echo "  export ANTHROPIC_API_KEY='your-anthropic-key'"
echo "  export GOOGLE_API_KEY='your-google-key'"
echo ""

# Start a new bash session with the environment activated
exec bash