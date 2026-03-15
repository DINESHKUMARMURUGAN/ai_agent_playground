"""
Simple tests for the LiteLLM module
"""

import sys
import os

# Add src to Python path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

def test_imports():
    """Test that all modules can be imported"""
    try:
        from src.litellm_module import client, config
        from src.litellm_module.client import create_client, LiteLLMClient
        from src.litellm_module.config import get_default_config, get_config_for_model
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config_creation():
    """Test configuration creation"""
    try:
        from src.litellm_module.config import get_default_config, get_config_for_model
        
        # Test default config
        default_config = get_default_config()
        assert default_config.default_model == "gpt-3.5-turbo"
        assert default_config.temperature == 0.7
        print("✓ Default configuration creation successful")
        
        # Test model-specific config
        gpt4_config = get_config_for_model("gpt-4")
        assert gpt4_config.default_model == "gpt-4"
        print("✓ Model-specific configuration creation successful")
        
        return True
    except Exception as e:
        print(f"✗ Configuration test error: {e}")
        return False

def test_client_creation():
    """Test client creation (without API calls)"""
    try:
        from src.litellm_module.client import create_client
        
        # Test basic client creation
        client = create_client(model="gpt-3.5-turbo")
        assert client.default_model == "gpt-3.5-turbo"
        print("✓ Client creation successful")
        
        # Test model info (doesn't require API key)
        info = client.get_model_info("gpt-4")
        assert "model" in info
        assert "provider" in info
        print("✓ Model info retrieval successful")
        
        # Test list models
        models = client.list_supported_models()
        assert len(models) > 0
        assert "gpt-3.5-turbo" in models
        print("✓ Model listing successful")
        
        return True
    except Exception as e:
        print(f"✗ Client creation test error: {e}")
        return False

def run_tests():
    """Run all tests"""
    print("Running LiteLLM Module Tests")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_config_creation,
        test_client_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 40)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)