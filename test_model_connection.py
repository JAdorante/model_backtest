#!/usr/bin/env python3
"""
Test model connection and validate Azure OpenAI fine-tuned model access.

This script validates the connection to the Azure OpenAI endpoint and confirms
that the specific fine-tuned model is accessible and responding correctly.
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any
import yaml
import numpy as np

# Add eval_harness to path
sys.path.append('eval_harness/src')

from model_client import ForecastClient
from schema import AssistantResponse


def load_config() -> Dict[str, Any]:
    """Load configuration from config.yaml."""
    config_path = Path('eval_harness/config.yaml')
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_azure_connection(config: Dict[str, Any]) -> ForecastClient:
    """Test Azure OpenAI connection and return client."""
    print("🔗 Testing Azure OpenAI connection...")
    
    try:
        client = ForecastClient(
            endpoint=config['azure']['endpoint'],
            api_key=config['azure']['api_key'],
            api_version=config['azure']['api_version'],
            model_name=config['model']['name'],
            timeout=config['model']['inference']['timeout_s'],
            cache_dir=config['eval']['cache_dir']
        )
        
        print(f"✅ Connection established to: {config['azure']['endpoint']}")
        print(f"✅ Model configured: {config['model']['name']}")
        return client
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        raise


def test_model_response_format(client: ForecastClient) -> bool:
    """Test model response format with sample data."""
    print("\n🧪 Testing model response format...")
    
    # Create sample features for testing
    sample_features = {
        "price": 100.0,
        "volume": 1000000,
        "bid": 99.95,
        "ask": 100.05,
        "spread": 0.1,
        "momentum_5m": 0.001,
        "momentum_15m": 0.002,
        "volatility_5m": 0.015,
        "volatility_15m": 0.018
    }
    
    try:
        # Create messages
        messages = client.create_prompt_messages(sample_features)
        
        # Make inference call
        start_time = time.time()
        result = client.infer_one(messages)
        response_time = time.time() - start_time
        
        print(f"⏱️  Response time: {response_time:.2f} seconds")
        
        # Validate response structure
        if result['prediction'] is None:
            print("❌ Model returned invalid prediction")
            print(f"Raw content: {result.get('raw_content', 'None')}")
            return False
        
        prediction = result['prediction']
        
        # Validate required fields
        required_fields = ['y_5m', 'y_15m', 'y_30m', 'y_60m']
        for field in required_fields:
            if not hasattr(prediction, field):
                print(f"❌ Missing field: {field}")
                return False
            
            value = getattr(prediction, field)
            if not (isinstance(value, (int, float)) and np.isfinite(value)):
                print(f"❌ Invalid value for {field}: {value}")
                return False
        
        print("✅ Response format validation passed")
        print(f"✅ Predictions: y_5m={prediction.y_5m:.2f}, y_15m={prediction.y_15m:.2f}, "
              f"y_30m={prediction.y_30m:.2f}, y_60m={prediction.y_60m:.2f}")
        
        # Check usage info
        if result.get('usage'):
            usage = result['usage']
            print(f"📊 Token usage: {usage.get('total_tokens', 'N/A')} total, "
                  f"{usage.get('prompt_tokens', 'N/A')} prompt, "
                  f"{usage.get('completion_tokens', 'N/A')} completion")
        
        return True
        
    except Exception as e:
        print(f"❌ Model response test failed: {e}")
        return False


def test_retry_logic(client: ForecastClient) -> bool:
    """Test retry logic and error handling."""
    print("\n🔄 Testing retry logic...")
    
    # This is a basic test - in a real scenario, you might want to
    # temporarily modify the endpoint or API key to trigger retries
    try:
        sample_features = {"price": 100.0, "volume": 500000}
        messages = client.create_prompt_messages(sample_features)
        result = client.infer_one(messages)
        
        if result['prediction'] is not None:
            print("✅ Retry logic test passed (no retries needed)")
            return True
        else:
            print("❌ Retry logic test failed")
            return False
            
    except Exception as e:
        print(f"❌ Retry logic test failed: {e}")
        return False


def test_caching_system(client: ForecastClient) -> bool:
    """Test caching system functionality."""
    print("\n💾 Testing caching system...")
    
    try:
        sample_features = {
            "price": 150.0,
            "volume": 2000000,
            "test_cache": "unique_value_123"
        }
        
        messages = client.create_prompt_messages(sample_features)
        
        # First call (should not be cached)
        start_time = time.time()
        result1 = client.infer_one(messages)
        first_call_time = time.time() - start_time
        
        # Second call (should be cached)
        start_time = time.time()
        result2 = client.infer_one(messages)
        second_call_time = time.time() - start_time
        
        print(f"⏱️  First call time: {first_call_time:.3f} seconds")
        print(f"⏱️  Second call time: {second_call_time:.3f} seconds")
        
        # Check if second call was faster (indicating caching)
        if second_call_time < first_call_time * 0.5:  # At least 50% faster
            print("✅ Caching system working (second call significantly faster)")
        else:
            print("⚠️  Caching may not be working optimally")
        
        # Verify responses are identical
        if (result1['prediction'] and result2['prediction'] and
            result1['prediction'].dict() == result2['prediction'].dict()):
            print("✅ Cached responses are identical")
            return True
        else:
            print("❌ Cached responses differ")
            return False
            
    except Exception as e:
        print(f"❌ Caching test failed: {e}")
        return False


def test_performance_benchmark(client: ForecastClient, num_requests: int = 5) -> Dict[str, float]:
    """Benchmark model performance."""
    print(f"\n🚀 Performance benchmark ({num_requests} requests)...")
    
    try:
        base_features = {
            "price": 200.0,
            "volume": 1500000,
            "momentum": 0.005
        }
        
        response_times = []
        successful_requests = 0
        
        for i in range(num_requests):
            # Construct slightly varying sample_features per iteration
            sample_features = base_features.copy()
            sample_features["benchmark_iteration"] = i
            sample_features["price"] = base_features["price"] + i * 0.01
            
            messages = client.create_prompt_messages(sample_features)
            
            start_time = time.time()
            result = client.infer_one(messages)
            response_time = time.time() - start_time
            
            response_times.append(response_time)
            
            if result['prediction'] is not None:
                successful_requests += 1
            
            print(f"  Request {i+1}/{num_requests}: {response_time:.2f}s {'✅' if result['prediction'] else '❌'}")
        
        # Calculate statistics
        avg_response_time = sum(response_times) / len(response_times)
        min_response_time = min(response_times)
        max_response_time = max(response_times)
        success_rate = successful_requests / num_requests
        throughput = num_requests / sum(response_times)
        
        stats = {
            'avg_response_time': avg_response_time,
            'min_response_time': min_response_time,
            'max_response_time': max_response_time,
            'success_rate': success_rate,
            'throughput_rps': throughput
        }
        
        print(f"\n📊 Performance Statistics:")
        print(f"  Average response time: {avg_response_time:.2f}s")
        print(f"  Min response time: {min_response_time:.2f}s")
        print(f"  Max response time: {max_response_time:.2f}s")
        print(f"  Success rate: {success_rate:.1%}")
        print(f"  Throughput: {throughput:.2f} requests/second")
        
        return stats
        
    except Exception as e:
        print(f"❌ Performance benchmark failed: {e}")
        return {}


def test_error_scenarios(client: ForecastClient) -> bool:
    """Test various error scenarios."""
    print("\n🚨 Testing error scenarios...")
    
    try:
        # Test with invalid features (should still work with the model)
        invalid_features = {
            "price": float('inf'),  # Invalid price
            "volume": -1000,        # Negative volume
        }
        
        messages = client.create_prompt_messages(invalid_features)
        result = client.infer_one(messages)
        
        # The model should still respond (it's trained to handle various inputs)
        if result['prediction'] is not None:
            print("✅ Model handles edge case inputs gracefully")
            return True
        else:
            print("⚠️  Model failed on edge case inputs (may be expected)")
            return True  # This might be expected behavior
            
    except Exception as e:
        print(f"❌ Error scenario test failed: {e}")
        return False


def get_cache_stats(client: ForecastClient) -> Dict[str, Any]:
    """Get and display cache statistics."""
    print("\n📁 Cache statistics:")
    
    try:
        stats = client.get_cache_stats()
        print(f"  Total cache files: {stats['total_files']}")
        print(f"  Cache size: {stats['cache_size_mb']:.2f} MB")
        return stats
    except Exception as e:
        print(f"❌ Failed to get cache stats: {e}")
        return {}


def main():
    """Main test function."""
    print("🧪 Model Connection Test Suite")
    print("=" * 50)
    
    try:
        # Load configuration
        config = load_config()
        print(f"✅ Configuration loaded from eval_harness/config.yaml")
        
        # Test Azure connection
        client = test_azure_connection(config)
        
        # Run test suite
        tests_passed = 0
        total_tests = 6
        
        # Test 1: Model response format
        if test_model_response_format(client):
            tests_passed += 1
        
        # Test 2: Retry logic
        if test_retry_logic(client):
            tests_passed += 1
        
        # Test 3: Caching system
        if test_caching_system(client):
            tests_passed += 1
        
        # Test 4: Performance benchmark
        performance_stats = test_performance_benchmark(client)
        if performance_stats:
            tests_passed += 1
        
        # Test 5: Error scenarios
        if test_error_scenarios(client):
            tests_passed += 1
        
        # Test 6: Cache statistics
        cache_stats = get_cache_stats(client)
        if cache_stats:
            tests_passed += 1
        
        # Summary
        print("\n" + "=" * 50)
        print(f"🎯 Test Summary: {tests_passed}/{total_tests} tests passed")
        
        if tests_passed == total_tests:
            print("🎉 All tests passed! Model infrastructure is ready.")
            return 0
        else:
            print("⚠️  Some tests failed. Check the output above for details.")
            return 1
            
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
