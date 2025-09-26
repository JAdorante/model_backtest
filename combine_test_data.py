#!/usr/bin/env python3
"""
Data combination script for merging test datasets and converting to evaluation format.

This script combines the three test data files and converts them to the evaluation 
harness format using the existing data_converter module.
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from datetime import datetime

# Add eval_harness to path to import data_converter
sys.path.append('eval_harness/src')
from data_converter import convert_finetuning_to_eval_format, create_combined_dataset


def get_file_stats(file_path: str) -> Dict[str, Any]:
    """Get statistics about a JSONL file."""
    stats = {
        'file_path': file_path,
        'exists': os.path.exists(file_path),
        'record_count': 0,
        'date_range': {'min': None, 'max': None},
        'tickers': set(),
        'sample_record': None
    }
    
    if not stats['exists']:
        return stats
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i == 0:  # Get sample record
                    stats['sample_record'] = json.loads(line.strip())
                
                record = json.loads(line.strip())
                stats['record_count'] += 1
                
                # Parse fine-tuning messages structure to extract ticker and bar_end
                if 'messages' in record:
                    messages = record.get('messages', [])
                    for msg in messages:
                        if msg.get('role') == 'user':
                            try:
                                user_content = json.loads(msg.get('content', '{}'))
                                ticker = user_content.get('ticker', 'UNKNOWN')
                                bar_end = user_content.get('bar_end', '')
                                
                                if ticker and ticker != 'UNKNOWN':
                                    stats['tickers'].add(ticker)
                                
                                if bar_end:
                                    # Convert to datetime for comparison
                                    try:
                                        timestamp = pd.to_datetime(bar_end)
                                        timestamp_str = timestamp.isoformat()
                                        if stats['date_range']['min'] is None or timestamp_str < stats['date_range']['min']:
                                            stats['date_range']['min'] = timestamp_str
                                        if stats['date_range']['max'] is None or timestamp_str > stats['date_range']['max']:
                                            stats['date_range']['max'] = timestamp_str
                                    except:
                                        pass
                                break
                            except:
                                pass
                else:
                    # Fallback to direct field extraction for non-fine-tuning format
                    # Extract timestamp if available
                    if 'timestamp' in record:
                        timestamp = record['timestamp']
                        if stats['date_range']['min'] is None or timestamp < stats['date_range']['min']:
                            stats['date_range']['min'] = timestamp
                        if stats['date_range']['max'] is None or timestamp > stats['date_range']['max']:
                            stats['date_range']['max'] = timestamp
                    
                    # Extract ticker if available
                    if 'ticker' in record:
                        stats['tickers'].add(record['ticker'])
    
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        stats['error'] = str(e)
    
    return stats


def print_file_stats(stats: Dict[str, Any]) -> None:
    """Print formatted statistics for a file."""
    print(f"\n📁 File: {stats['file_path']}")
    print(f"   Exists: {stats['exists']}")
    
    if not stats['exists']:
        print("   ❌ File not found!")
        return
    
    print(f"   Records: {stats['record_count']:,}")
    
    if stats['date_range']['min'] and stats['date_range']['max']:
        print(f"   Date Range: {stats['date_range']['min']} to {stats['date_range']['max']}")
    
    if stats['tickers']:
        ticker_list = sorted(list(stats['tickers']))
        print(f"   Tickers: {', '.join(ticker_list[:10])}")
        if len(ticker_list) > 10:
            print(f"            ... and {len(ticker_list) - 10} more")
    
    if 'error' in stats:
        print(f"   ❌ Error: {stats['error']}")


def main():
    """Main function to combine test data files."""
    print("🚀 Starting Test Data Combination Process")
    print("=" * 60)
    
    # Define input files
    input_files = [
        "yearly_split_8_periods/Period_6_2024_test_part_1.jsonl",
        "yearly_split_8_periods/Period_6_2024_test_part_2.jsonl", 
        "yearly_split_8_periods/Period_7_2024_test.jsonl"
    ]
    
    # Check input files
    print("\n📊 Analyzing Input Files:")
    print("-" * 40)
    
    all_stats = []
    total_records = 0
    
    for file_path in input_files:
        stats = get_file_stats(file_path)
        all_stats.append(stats)
        print_file_stats(stats)
        
        if stats['exists']:
            total_records += stats['record_count']
    
    print(f"\n📈 Total Records Across All Files: {total_records:,}")
    
    # Check if all files exist
    missing_files = [stats for stats in all_stats if not stats['exists']]
    if missing_files:
        print("\n❌ Error: Some input files are missing!")
        for stats in missing_files:
            print(f"   Missing: {stats['file_path']}")
        return 1
    
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    print(f"\n📁 Created data directory: {data_dir.absolute()}")
    
    # Convert each file to evaluation format
    print("\n🔄 Converting Files to Evaluation Format:")
    print("-" * 50)
    
    converted_files = []
    
    for i, file_path in enumerate(input_files, 1):
        print(f"\n[{i}/{len(input_files)}] Converting: {file_path}")
        
        try:
            # Convert file to evaluation format with explicit output path
            stem = Path(file_path).stem
            output_file = f"data/tmp_eval_{stem}.jsonl"
            convert_finetuning_to_eval_format(file_path, output_file)
            converted_files.append(output_file)
            print(f"   ✅ Converted to: {output_file}")
            
            # Verify conversion
            if os.path.exists(output_file):
                with open(output_file, 'r') as f:
                    line_count = sum(1 for _ in f)
                print(f"   📊 Records in converted file: {line_count:,}")
            else:
                print(f"   ❌ Converted file not found: {output_file}")
                
        except Exception as e:
            print(f"   ❌ Error converting {file_path}: {e}")
            return 1
    
    # Create combined dataset
    print(f"\n🔗 Creating Combined Dataset:")
    print("-" * 40)
    
    try:
        output_file = "data/holdout.jsonl"
        create_combined_dataset(converted_files, output_file)
        combined_file = output_file
        print(f"✅ Combined dataset created: {combined_file}")
        
        # Verify combined file
        if os.path.exists(combined_file):
            with open(combined_file, 'r') as f:
                combined_count = sum(1 for _ in f)
            print(f"📊 Total records in combined file: {combined_count:,}")
            
            # Get sample record from combined file
            with open(combined_file, 'r') as f:
                sample_line = f.readline().strip()
                if sample_line:
                    sample_record = json.loads(sample_line)
                    print(f"📋 Sample record keys: {list(sample_record.keys())}")
                    
                    # Check for required fields
                    required_fields = ['id', 'timestamp', 'ticker', 'price']
                    missing_fields = [field for field in required_fields if field not in sample_record]
                    if missing_fields:
                        print(f"⚠️  Missing required fields: {missing_fields}")
                    else:
                        print("✅ All required fields present")
        else:
            print(f"❌ Combined file not found: {combined_file}")
            return 1
            
    except Exception as e:
        print(f"❌ Error creating combined dataset: {e}")
        return 1
    
    # Clean up temporary converted files
    print(f"\n🧹 Cleaning Up Temporary Files:")
    print("-" * 40)
    
    for converted_file in converted_files:
        try:
            if os.path.exists(converted_file):
                os.remove(converted_file)
                print(f"   🗑️  Removed: {converted_file}")
        except Exception as e:
            print(f"   ⚠️  Could not remove {converted_file}: {e}")
    
    print(f"\n🎉 Data Combination Complete!")
    print("=" * 60)
    print(f"📁 Output file: {Path(output_file).absolute()}")
    print(f"📊 Total records: {combined_count:,}")
    print(f"📅 Ready for evaluation harness preparation")
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
