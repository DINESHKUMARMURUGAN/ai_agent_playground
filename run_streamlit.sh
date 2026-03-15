#!/bin/bash
# Launch Streamlit App for LangGraph Agent

# Navigate to project root
cd "$(dirname "$0")"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run Streamlit
streamlit run src/streamlit_app/app.py
