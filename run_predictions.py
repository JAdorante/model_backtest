#!/usr/bin/env python3
"""
Execute prediction pipeline using the evaluation harness CLI.

This script runs the fine-tuned GPT-4o-mini model on prepared test data using
the existing evaluation harness infrastructure with optimal batch processing
and comprehensive progress monitoring.
"""

import sys
import time
import subprocess
import json
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import pandas as pd

# Add eval_harness to path
sys.path.append('eval_harness/src')

from model_client import ForecastClient
from schema import PredictionRecord, AssistantResponse


def load_config() -> Dict[str, Any]:
    """Load configuration from config.yaml."""
    config_path = Path('eval_harness/config.yaml')
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def validate_prerequisites() -> bool:
    """Validate that prepared data exists."""
    print("🔍 Validating prerequisites...")
    
    prepared_data_path = Path('eval_harness/outputs/prepared_data.parquet')
    
    if not prepared_data_path.exists():
        print(f"❌ Prepared data not found at: {prepared_data_path}")
        print("   Please run the data preparation phase first.")
        return False
    
    # Check data size and basic info
    try:
        df = pd.read_parquet(prepared_data_path)
        print(f"✅ Prepared data found: {len(df)} records")
        print(f"✅ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"✅ Tickers: {sorted(df['ticker'].unique())}")
        print(f"✅ Features: {len([col for col in df.columns if col not in ['id', 'timestamp', 'ticker', 'price', 'realized_return_5m', 'realized_return_15m', 'realized_return_30m', 'realized_return_60m']])} feature columns")
        
        return True
        
    except Exception as e:
        print(f"❌ Error reading prepared data: {e}")
        return False


def execute_prediction_pipeline(config: Dict[str, Any]) -> bool:
    """Execute the prediction pipeline using CLI predict command."""
    print("\n🚀 Executing prediction pipeline...")
    
    try:
        # Change to eval_harness directory
        original_cwd = Path.cwd()
        eval_harness_dir = Path('eval_harness')
        
        if not eval_harness_dir.exists():
            print(f"❌ eval_harness directory not found")
            return False
        
        # Build CLI command
        cmd = [
            sys.executable, '-m', 'src.cli', 'predict',
            '--config', 'config.yaml',
            '--verbose'
        ]
        
        # Add optional parameters from config
        if config.get('eval', {}).get('batch_size'):
            cmd.extend(['--batch-size', str(config['eval']['batch_size'])])
        
        if config.get('eval', {}).get('parallel_requests'):
            cmd.extend(['--concurrency', str(config['eval']['parallel_requests'])])
        
        print(f"📋 Command: {' '.join(cmd)}")
        print(f"📁 Working directory: {eval_harness_dir.absolute()}")
        
        # Execute command
        start_time = time.time()
        
        result = subprocess.run(
            cmd,
            cwd=eval_harness_dir,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        execution_time = time.time() - start_time
        
        # Check result
        if result.returncode == 0:
            print(f"✅ Prediction pipeline completed successfully in {execution_time:.2f} seconds")
            
            # Print output
            if result.stdout:
                print("\n📊 Pipeline Output:")
                print(result.stdout)
            
            return True
        else:
            print(f"❌ Prediction pipeline failed (exit code: {result.returncode})")
            print(f"⏱️  Execution time: {execution_time:.2f} seconds")
            
            if result.stderr:
                print("\n❌ Error Output:")
                print(result.stderr)
            
            if result.stdout:
                print("\n📊 Standard Output:")
                print(result.stdout)
            
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Prediction pipeline timed out after 1 hour")
        return False
    except Exception as e:
        print(f"❌ Error executing prediction pipeline: {e}")
        return False


def validate_predictions_output() -> Dict[str, Any]:
    """Validate the generated predictions file."""
    print("\n🔍 Validating predictions output...")
    
    predictions_path = Path('eval_harness/outputs/predictions.parquet')
    
    if not predictions_path.exists():
        print(f"❌ Predictions file not found: {predictions_path}")
        return {}
    
    try:
        df = pd.read_parquet(predictions_path)
        
        stats = {
            'total_predictions': len(df),
            'valid_predictions': df['format_valid'].sum() if 'format_valid' in df.columns else 0,
            'success_rate': 0,
            'columns': list(df.columns),
            'tickers': df['ticker'].nunique() if 'ticker' in df.columns else 0,
            'date_range': None,
            'prediction_stats': {}
        }
        
        # Calculate success rate
        if stats['total_predictions'] > 0:
            stats['success_rate'] = stats['valid_predictions'] / stats['total_predictions']
        
        # Date range
        if 'timestamp' in df.columns:
            stats['date_range'] = {
                'start': df['timestamp'].min(),
                'end': df['timestamp'].max()
            }
        
        # Prediction value statistics
        prediction_columns = ['y_5m', 'y_15m', 'y_30m', 'y_60m']
        for col in prediction_columns:
            if col in df.columns:
                valid_data = df[df['format_valid'] == True][col].dropna()
                if len(valid_data) > 0:
                    stats['prediction_stats'][col] = {
                        'count': len(valid_data),
                        'mean': valid_data.mean(),
                        'std': valid_data.std(),
                        'min': valid_data.min(),
                        'max': valid_data.max(),
                        'median': valid_data.median()
                    }
        
        print(f"✅ Predictions file validated: {predictions_path}")
        print(f"📊 Total predictions: {stats['total_predictions']:,}")
        print(f"📊 Valid predictions: {stats['valid_predictions']:,}")
        print(f"📊 Success rate: {stats['success_rate']:.2%}")
        print(f"📊 Tickers covered: {stats['tickers']}")
        
        if stats['date_range']:
            print(f"📊 Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
        
        # Print prediction statistics
        if stats['prediction_stats']:
            print("\n📈 Prediction Statistics:")
            for horizon, stats_data in stats['prediction_stats'].items():
                print(f"  {horizon}: mean={stats_data['mean']:.2f}bps, "
                      f"std={stats_data['std']:.2f}bps, "
                      f"range=[{stats_data['min']:.2f}, {stats_data['max']:.2f}]bps")
        
        return stats
        
    except Exception as e:
        print(f"❌ Error validating predictions: {e}")
        return {}


def get_cache_statistics(config: Dict[str, Any]) -> Dict[str, Any]:
    """Get cache utilization statistics."""
    print("\n💾 Cache Statistics:")
    
    try:
        cache_dir = Path(config['eval']['cache_dir'])
        files = list(cache_dir.glob('*.json')) if cache_dir.exists() else []
        size_mb = sum(f.stat().st_size for f in files) / (1024*1024)
        
        cache_stats = {'total_files': len(files), 'cache_size_mb': size_mb}
        
        print(f"📁 Total cache files: {cache_stats['total_files']:,}")
        print(f"💽 Cache size: {cache_stats['cache_size_mb']:.2f} MB")
        
        return cache_stats
        
    except Exception as e:
        print(f"❌ Error getting cache stats: {e}")
        return {}


def analyze_errors(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze prediction errors and provide troubleshooting info."""
    print("\n🚨 Error Analysis:")
    
    error_stats = {
        'total_errors': 0,
        'error_types': {},
        'ticker_errors': {},
        'timestamp_errors': {}
    }
    
    if 'format_valid' not in df.columns:
        print("⚠️  No format_valid column found")
        return error_stats
    
    # Count errors
    error_mask = df['format_valid'] == False
    error_stats['total_errors'] = error_mask.sum()
    
    if error_stats['total_errors'] == 0:
        print("✅ No prediction errors found!")
        return error_stats
    
    print(f"❌ Total errors: {error_stats['total_errors']:,} ({error_stats['total_errors']/len(df):.2%})")
    
    # Analyze error messages
    if 'error_message' in df.columns:
        error_messages = df[error_mask]['error_message'].dropna()
        if len(error_messages) > 0:
            error_types = error_messages.value_counts().head(10)
            print("\n🔍 Top error types:")
            for error_type, count in error_types.items():
                print(f"  {count:,}: {error_type}")
            error_stats['error_types'] = error_types.to_dict()
    
    # Analyze errors by ticker
    if 'ticker' in df.columns:
        ticker_errors = df[error_mask]['ticker'].value_counts()
        if len(ticker_errors) > 0:
            print("\n📊 Errors by ticker:")
            for ticker, count in ticker_errors.head(5).items():
                total_ticker = (df['ticker'] == ticker).sum()
                error_rate = count / total_ticker
                print(f"  {ticker}: {count:,}/{total_ticker:,} ({error_rate:.2%})")
            error_stats['ticker_errors'] = ticker_errors.to_dict()
    
    return error_stats


def generate_processing_report(
    config: Dict[str, Any],
    execution_time: float,
    prediction_stats: Dict[str, Any],
    cache_stats: Dict[str, Any],
    error_stats: Dict[str, Any]
) -> None:
    """Generate comprehensive processing report."""
    print("\n" + "=" * 60)
    print("📋 PREDICTION PROCESSING REPORT")
    print("=" * 60)
    
    # Model Information
    print(f"\n🤖 Model: {config['model']['name']}")
    print(f"🔗 Endpoint: {config['azure']['endpoint']}")
    print(f"⚙️  Batch size: {config['eval']['batch_size']}")
    print(f"🔄 Concurrency: {config['eval']['parallel_requests']}")
    
    # Processing Statistics
    print(f"\n⏱️  Total execution time: {execution_time:.2f} seconds")
    if prediction_stats.get('total_predictions', 0) > 0:
        throughput = prediction_stats['total_predictions'] / execution_time
        print(f"🚀 Throughput: {throughput:.2f} predictions/second")
    
    # Prediction Results
    print(f"\n📊 Prediction Results:")
    print(f"  Total predictions: {prediction_stats.get('total_predictions', 0):,}")
    print(f"  Valid predictions: {prediction_stats.get('valid_predictions', 0):,}")
    print(f"  Success rate: {prediction_stats.get('success_rate', 0):.2%}")
    print(f"  Tickers processed: {prediction_stats.get('tickers', 0)}")
    
    # Cache Utilization
    print(f"\n💾 Cache Utilization:")
    print(f"  Cache files: {cache_stats.get('total_files', 0):,}")
    print(f"  Cache size: {cache_stats.get('cache_size_mb', 0):.2f} MB")
    
    # Error Analysis
    if error_stats.get('total_errors', 0) > 0:
        print(f"\n🚨 Error Analysis:")
        print(f"  Total errors: {error_stats['total_errors']:,}")
        
        if error_stats.get('error_types'):
            print(f"  Most common error: {list(error_stats['error_types'].keys())[0]}")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    success_rate = prediction_stats.get('success_rate', 0)
    
    if success_rate >= 0.95:
        print("  ✅ Excellent success rate! Model is performing well.")
    elif success_rate >= 0.90:
        print("  ✅ Good success rate. Minor improvements possible.")
    elif success_rate >= 0.80:
        print("  ⚠️  Moderate success rate. Consider investigating errors.")
    else:
        print("  ❌ Low success rate. Significant investigation needed.")
    
    if cache_stats.get('total_files', 0) > 0:
        print("  💾 Caching is working effectively.")
    else:
        print("  ⚠️  No cache files found. Caching may not be working.")
    
    print(f"\n📁 Output files:")
    print(f"  Predictions: eval_harness/outputs/predictions.parquet")
    print(f"  Cache: {config['eval']['cache_dir']}")
    
    print("\n" + "=" * 60)


def main():
    """Main prediction execution function."""
    print("🚀 Prediction Pipeline Execution")
    print("=" * 50)
    
    try:
        # Load configuration
        config = load_config()
        print(f"✅ Configuration loaded from eval_harness/config.yaml")
        
        # Validate prerequisites
        if not validate_prerequisites():
            return 1
        
        # Execute prediction pipeline
        start_time = time.time()
        success = execute_prediction_pipeline(config)
        execution_time = time.time() - start_time
        
        if not success:
            print("❌ Prediction pipeline failed")
            return 1
        
        # Validate results
        prediction_stats = validate_predictions_output()
        if not prediction_stats:
            print("❌ Failed to validate predictions")
            return 1
        
        # Get cache statistics
        cache_stats = get_cache_statistics(config)
        
        # Load predictions for error analysis
        predictions_path = Path('eval_harness/outputs/predictions.parquet')
        if predictions_path.exists():
            df = pd.read_parquet(predictions_path)
            error_stats = analyze_errors(df)
        else:
            error_stats = {}
        
        # Generate comprehensive report
        generate_processing_report(
            config=config,
            execution_time=execution_time,
            prediction_stats=prediction_stats,
            cache_stats=cache_stats,
            error_stats=error_stats
        )
        
        print("\n🎉 Prediction pipeline completed successfully!")
        print("📁 Results saved to eval_harness/outputs/predictions.parquet")
        
        return 0
        
    except Exception as e:
        print(f"❌ Prediction pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
