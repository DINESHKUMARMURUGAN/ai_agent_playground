# AI Agent Playground

A modular Python project for experimenting with AI agents and language models.

## Structure

```
ai_agent_playground/
├── README.md
├── requirements.txt
├── activate.sh
├── demo.py
├── .env.template
├── src/
│   ├── __init__.py
│   ├── litellm_module/           # Remote LLM APIs (OpenAI, Anthropic, etc.)
│   │   ├── __init__.py
│   │   ├── client.py
│   │   ├── config.py
│   │   ├── examples.py
│   │   ├── requirements.txt
│   │   ├── test_module.py
│   │   └── README.md
│   └── local_llm_server/         # Local LLM serving with Docker
│       ├── __init__.py
│       ├── server.py
│       ├── client.py
│       ├── router.py
│       ├── models_config.py
│       ├── examples.py
│       ├── manage.sh
│       ├── Dockerfile
│       ├── Dockerfile.router
│       ├── docker-compose.yml
│       ├── start_server.sh
│       ├── requirements.txt
│       └── README.md
└── .git/
```

## Modules

### LiteLLM Module (Remote APIs)

A comprehensive wrapper around LiteLLM that provides unified access to 100+ language models from various cloud providers including OpenAI, Anthropic, Google, Azure, and more.

**Features:**
- Unified API for multiple LLM providers
- Synchronous and asynchronous operations
- Streaming responses
- Configuration management
- Comprehensive error handling

See [src/litellm_module/README.md](src/litellm_module/README.md) for detailed documentation.

### Local LLM Server (On-Premise)

A Docker-based local LLM serving system using vLLM with small, efficient models optimized for AI agent development.

**Features:**
- Multiple small models (Phi-3.5 Mini, TinyLlama, Qwen2.5)
- Docker deployment with GPU acceleration
- Load balancing and intelligent routing
- OpenAI-compatible API
- Resource-efficient for development

See [src/local_llm_server/README.md](src/local_llm_server/README.md) for detailed documentation.

## Getting Started

### Option 1: Remote LLMs (Cloud APIs)

1. **Clone and setup:**
   ```bash
   git clone <repository-url>
   cd ai_agent_playground
   ./activate.sh  # Creates venv and installs dependencies
   ```

2. **Set up API keys:**
   ```bash
   cp .env.template .env
   # Edit .env with your API keys
   export OPENAI_API_KEY="your-openai-key"
   export ANTHROPIC_API_KEY="your-anthropic-key"
   ```

3. **Test remote LLMs:**
   ```bash
   python demo.py
   python src/litellm_module/examples.py
   ```

### Option 2: Local LLMs (Self-hosted)

1. **Prerequisites:**
   - Docker and Docker Compose
   - NVIDIA Docker runtime (for GPU)
   - 8GB+ GPU memory recommended

2. **Start local servers:**
   ```bash
   cd src/local_llm_server
   ./manage.sh start
   ```

3. **Test local LLMs:**
   ```bash
   ./manage.sh test
   python examples.py
   ```

### Option 3: Hybrid Setup (Both)

Use both remote and local LLMs for maximum flexibility:

```python
# Remote LLMs for production
from src.litellm_module.client import create_client
remote_client = create_client(model="gpt-4")

# Local LLMs for development/testing  
from src.local_llm_server.client import create_local_client
local_client = create_local_client()

# Use based on needs
production_response = await remote_client.chat_completion(messages)
dev_response = await local_client.simple_chat("test prompt")
```

## Quick Example

```python
from src.litellm_module.client import create_client

# Create a client
client = create_client(model="gpt-3.5-turbo")

# Chat completion
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"}
]

response = client.chat_completion(messages=messages)
print(response['choices'][0]['message']['content'])
```

## Development

This project is structured to support multiple AI-related modules. Each module should:

1. Have its own directory under `src/`
2. Include comprehensive documentation
3. Provide usage examples
4. Handle errors gracefully
5. Follow Python best practices

## Contributing

Feel free to add new modules, improve existing ones, or fix bugs. Each module should be self-contained and well-documented.

## License

This project is open source. Please check individual module licenses for specific terms.
