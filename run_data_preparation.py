#!/usr/bin/env python3
"""
Comprehensive data preparation script for the evaluation harness.

This script executes the complete data preparation pipeline:
1. Combines and converts test data files
2. Runs the evaluation harness prepare command
3. Validates the preparation process
"""

import os
import sys
import subprocess
import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd
from datetime import datetime


def run_command(command: str, cwd: str = None, capture_output: bool = True) -> Dict[str, Any]:
    """Run a command and return the result."""
    print(f"🔧 Running: {command}")
    if cwd:
        print(f"   Working directory: {cwd}")
    
    # Get configurable timeout from environment variable
    timeout_seconds = int(os.environ.get('PREPARE_TIMEOUT_S', '1800'))  # Default 30 minutes
    print(f"   Timeout: {timeout_seconds} seconds")
    
    try:
        if capture_output:
            result = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds
            )
            return {
                'success': result.returncode == 0,
                'returncode': result.returncode,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'command': command
            }
        else:
            result = subprocess.run(command, shell=True, cwd=cwd, timeout=timeout_seconds)
            return {
                'success': result.returncode == 0,
                'returncode': result.returncode,
                'command': command
            }
    except subprocess.TimeoutExpired:
        return {
            'success': False,
            'returncode': -1,
            'stdout': '',
            'stderr': f'Command timed out after {timeout_seconds} seconds',
            'command': command
        }
    except Exception as e:
        return {
            'success': False,
            'returncode': -1,
            'stdout': '',
            'stderr': str(e),
            'command': command
        }


def print_command_result(result: Dict[str, Any]) -> None:
    """Print formatted command result."""
    if result['success']:
        print(f"   ✅ Success (exit code: {result['returncode']})")
        if result['stdout']:
            print(f"   📤 Output:\n{result['stdout']}")
    else:
        print(f"   ❌ Failed (exit code: {result['returncode']})")
        if result['stderr']:
            print(f"   📤 Error:\n{result['stderr']}")
        if result['stdout']:
            print(f"   📤 Output:\n{result['stdout']}")


def check_file_exists(file_path: str) -> bool:
    """Check if a file exists and print status."""
    exists = os.path.exists(file_path)
    if exists:
        size = os.path.getsize(file_path)
        print(f"   ✅ Found: {file_path} ({size:,} bytes)")
    else:
        print(f"   ❌ Missing: {file_path}")
    return exists


def analyze_prepared_data(file_path: str) -> Dict[str, Any]:
    """Analyze the prepared data file."""
    analysis = {
        'file_path': file_path,
        'exists': False,
        'record_count': 0,
        'columns': [],
        'date_range': {'min': None, 'max': None},
        'tickers': set(),
        'horizons': set()
    }
    
    if not os.path.exists(file_path):
        return analysis
    
    analysis['exists'] = True
    
    try:
        # Read as parquet
        df = pd.read_parquet(file_path)
        analysis['record_count'] = len(df)
        analysis['columns'] = list(df.columns)
        
        # Analyze timestamp range
        if 'timestamp' in df.columns:
            timestamps = pd.to_datetime(df['timestamp'])
            analysis['date_range']['min'] = timestamps.min().isoformat()
            analysis['date_range']['max'] = timestamps.max().isoformat()
        
        # Analyze tickers
        if 'ticker' in df.columns:
            analysis['tickers'] = set(df['ticker'].unique())
        
        # Analyze horizons (look for return columns)
        return_cols = [col for col in df.columns if col.startswith('realized_return_')]
        analysis['horizons'] = set([col.replace('realized_return_', '').replace('m', '') for col in return_cols])
        
    except Exception as e:
        analysis['error'] = str(e)
    
    return analysis


def print_analysis(analysis: Dict[str, Any]) -> None:
    """Print formatted analysis results."""
    print(f"\n📊 Analysis of Prepared Data:")
    print(f"   File: {analysis['file_path']}")
    print(f"   Exists: {analysis['exists']}")
    
    if not analysis['exists']:
        print("   ❌ File not found!")
        return
    
    print(f"   Records: {analysis['record_count']:,}")
    print(f"   Columns: {len(analysis['columns'])}")
    print(f"   Column names: {', '.join(analysis['columns'][:10])}")
    if len(analysis['columns']) > 10:
        print(f"                ... and {len(analysis['columns']) - 10} more")
    
    if analysis['date_range']['min'] and analysis['date_range']['max']:
        print(f"   Date Range: {analysis['date_range']['min']} to {analysis['date_range']['max']}")
    
    if analysis['tickers']:
        ticker_list = sorted(list(analysis['tickers']))
        print(f"   Tickers: {', '.join(ticker_list[:10])}")
        if len(ticker_list) > 10:
            print(f"            ... and {len(ticker_list) - 10} more")
    
    if analysis['horizons']:
        horizon_list = sorted(list(analysis['horizons']))
        print(f"   Horizons: {', '.join(horizon_list)}")
    
    if 'error' in analysis:
        print(f"   ❌ Error: {analysis['error']}")


def main():
    """Main function to run the complete data preparation pipeline."""
    print("🚀 Starting Complete Data Preparation Pipeline")
    print("=" * 70)
    
    # Step 1: Run data combination script
    print("\n📋 Step 1: Combining Test Data Files")
    print("-" * 50)
    
    combine_result = run_command("python combine_test_data.py")
    print_command_result(combine_result)
    
    if not combine_result['success']:
        print("\n❌ Data combination failed! Cannot proceed.")
        return 1
    
    # Verify combined data file was created
    print(f"\n🔍 Verifying Combined Data File:")
    holdout_file = "data/holdout.jsonl"
    if not check_file_exists(holdout_file):
        print("\n❌ Combined data file not found! Cannot proceed.")
        return 1
    
    # Step 2: Run evaluation harness prepare command
    print(f"\n📋 Step 2: Running Evaluation Harness Prepare Command")
    print("-" * 60)
    
    # Change to eval_harness directory and run prepare command
    prepare_command = "python -m src.cli prepare"
    prepare_result = run_command(prepare_command, cwd="eval_harness")
    print_command_result(prepare_result)
    
    if not prepare_result['success']:
        print("\n❌ Evaluation harness prepare command failed!")
        print("   This could be due to:")
        print("   - Missing dependencies")
        print("   - Configuration issues")
        print("   - Data format problems")
        return 1
    
    # Step 3: Verify prepared data
    print(f"\n📋 Step 3: Verifying Prepared Data")
    print("-" * 40)
    
    prepared_file = "eval_harness/outputs/prepared_data.parquet"
    if not check_file_exists(prepared_file):
        print("\n❌ Prepared data file not found!")
        print("   Expected location: eval_harness/outputs/prepared_data.parquet")
        return 1
    
    # Analyze prepared data
    analysis = analyze_prepared_data(prepared_file)
    print_analysis(analysis)
    
    if 'error' in analysis:
        print("\n❌ Error analyzing prepared data!")
        return 1
    
    # Step 4: Final validation
    print(f"\n📋 Step 4: Final Validation")
    print("-" * 30)
    
    validation_passed = True
    
    # Check record count
    if analysis['record_count'] == 0:
        print("   ❌ No records in prepared data!")
        validation_passed = False
    else:
        print(f"   ✅ Record count: {analysis['record_count']:,}")
    
    # Check for required columns
    required_cols = ['id', 'timestamp', 'ticker', 'price']
    missing_cols = [col for col in required_cols if col not in analysis['columns']]
    if missing_cols:
        print(f"   ❌ Missing required columns: {missing_cols}")
        validation_passed = False
    else:
        print("   ✅ All required columns present")
    
    # Check for return columns
    return_cols = [col for col in analysis['columns'] if col.startswith('realized_return_')]
    if not return_cols:
        print("   ❌ No return columns found!")
        validation_passed = False
    else:
        print(f"   ✅ Return columns: {', '.join(return_cols)}")
    
    # Check ticker diversity
    if len(analysis['tickers']) < 2:
        print(f"   ⚠️  Only {len(analysis['tickers'])} ticker(s) found")
    else:
        print(f"   ✅ Ticker diversity: {len(analysis['tickers'])} tickers")
    
    if not validation_passed:
        print("\n❌ Validation failed!")
        return 1
    
    # Success summary
    print(f"\n🎉 Data Preparation Pipeline Complete!")
    print("=" * 70)
    print(f"📁 Combined data: {Path(holdout_file).absolute()}")
    print(f"📁 Prepared data: {Path(prepared_file).absolute()}")
    print(f"📊 Total records: {analysis['record_count']:,}")
    print(f"📈 Horizons: {', '.join(sorted(analysis['horizons']))}")
    print(f"🏷️  Tickers: {len(analysis['tickers'])}")
    print(f"📅 Date range: {analysis['date_range']['min']} to {analysis['date_range']['max']}")
    print(f"\n✅ Data is ready for prediction and evaluation phases!")
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
