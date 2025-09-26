#!/usr/bin/env python3
"""
Validate prediction results and format compliance.

This script loads the generated predictions from the prediction pipeline and
validates them against the expected schema, analyzes prediction quality,
and generates a comprehensive validation report.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from datetime import datetime

# Add eval_harness to path
sys.path.append('eval_harness/src')

from schema import PredictionRecord, AssistantResponse


def load_predictions() -> pd.DataFrame:
    """Load predictions from the output file."""
    predictions_path = Path('eval_harness/outputs/predictions.parquet')
    
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    
    print(f"📁 Loading predictions from: {predictions_path}")
    df = pd.read_parquet(predictions_path)
    print(f"✅ Loaded {len(df):,} prediction records")
    
    return df


def load_prepared_data() -> pd.DataFrame:
    """Load prepared data for cross-validation."""
    prepared_path = Path('eval_harness/outputs/prepared_data.parquet')
    
    if not prepared_path.exists():
        print(f"⚠️  Prepared data not found: {prepared_path}")
        return pd.DataFrame()
    
    df = pd.read_parquet(prepared_path)
    print(f"📁 Loaded {len(df):,} prepared data records")
    
    return df


def validate_data_format(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate that predictions follow the expected schema."""
    print("\n🔍 Validating data format...")
    
    validation_results = {
        'required_fields_present': True,
        'missing_fields': [],
        'data_types_valid': True,
        'prediction_values_valid': True,
        'format_valid_flags': True,
        'errors': []
    }
    
    # Check required fields
    required_fields = ['id', 'timestamp', 'ticker']
    prediction_fields = ['y_5m', 'y_15m', 'y_30m', 'y_60m']
    
    for field in required_fields:
        if field not in df.columns:
            validation_results['missing_fields'].append(field)
            validation_results['required_fields_present'] = False
    
    # Check prediction fields
    for field in prediction_fields:
        if field not in df.columns:
            validation_results['missing_fields'].append(field)
            validation_results['required_fields_present'] = False
    
    # Check format_valid field
    if 'format_valid' not in df.columns:
        validation_results['missing_fields'].append('format_valid')
        validation_results['required_fields_present'] = False
    
    if validation_results['missing_fields']:
        print(f"❌ Missing required fields: {validation_results['missing_fields']}")
    else:
        print("✅ All required fields present")
    
    # Validate data types
    if 'timestamp' in df.columns:
        try:
            pd.to_datetime(df['timestamp'])
            print("✅ Timestamp format valid")
        except Exception as e:
            validation_results['data_types_valid'] = False
            validation_results['errors'].append(f"Invalid timestamp format: {e}")
            print(f"❌ Timestamp format invalid: {e}")
    
    # Validate prediction values for valid records
    if 'format_valid' in df.columns:
        valid_mask = df['format_valid'] == True
        
        for field in prediction_fields:
            if field in df.columns:
                valid_data = df[valid_mask][field].dropna()
                
                # Check for finite values
                non_finite = ~np.isfinite(valid_data)
                if non_finite.any():
                    validation_results['prediction_values_valid'] = False
                    validation_results['errors'].append(f"Non-finite values in {field}: {non_finite.sum()}")
                    print(f"❌ Non-finite values in {field}: {non_finite.sum()}")
                
                # Check for reasonable ranges (predictions in basis points)
                extreme_values = (valid_data.abs() > 1000)  # > 10% moves
                if extreme_values.any():
                    validation_results['errors'].append(f"Extreme values in {field}: {extreme_values.sum()}")
                    print(f"⚠️  Extreme values in {field}: {extreme_values.sum()} (>{extreme_values.sum()} > 1000 bps)")
        
        if validation_results['prediction_values_valid']:
            print("✅ All prediction values are finite")
    
    # Validate format_valid flags
    if 'format_valid' in df.columns:
        valid_count = df['format_valid'].sum()
        total_count = len(df)
        success_rate = valid_count / total_count
        
        print(f"📊 Format validation: {valid_count:,}/{total_count:,} ({success_rate:.2%})")
        
        if success_rate < 0.8:
            validation_results['format_valid_flags'] = False
            validation_results['errors'].append(f"Low format success rate: {success_rate:.2%}")
    
    return validation_results


def analyze_prediction_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze prediction quality and statistics."""
    print("\n📈 Analyzing prediction quality...")
    
    quality_analysis = {
        'overall_stats': {},
        'by_horizon': {},
        'by_ticker': {},
        'distribution_analysis': {}
    }
    
    prediction_fields = ['y_5m', 'y_15m', 'y_30m', 'y_60m']
    valid_mask = df['format_valid'] == True
    
    # Overall statistics
    valid_predictions = df[valid_mask]
    quality_analysis['overall_stats'] = {
        'total_records': len(df),
        'valid_predictions': len(valid_predictions),
        'success_rate': len(valid_predictions) / len(df) if len(df) > 0 else 0
    }
    
    print(f"📊 Overall: {len(valid_predictions):,}/{len(df):,} valid ({quality_analysis['overall_stats']['success_rate']:.2%})")
    
    # Statistics by horizon
    for field in prediction_fields:
        if field in df.columns:
            valid_data = valid_predictions[field].dropna()
            
            if len(valid_data) > 0:
                horizon_stats = {
                    'count': len(valid_data),
                    'mean': valid_data.mean(),
                    'std': valid_data.std(),
                    'min': valid_data.min(),
                    'max': valid_data.max(),
                    'median': valid_data.median(),
                    'q25': valid_data.quantile(0.25),
                    'q75': valid_data.quantile(0.75),
                    'iqr': valid_data.quantile(0.75) - valid_data.quantile(0.25)
                }
                
                quality_analysis['by_horizon'][field] = horizon_stats
                
                print(f"📊 {field}: mean={horizon_stats['mean']:.2f}bps, "
                      f"std={horizon_stats['std']:.2f}bps, "
                      f"range=[{horizon_stats['min']:.2f}, {horizon_stats['max']:.2f}]bps")
    
    # Statistics by ticker
    if 'ticker' in df.columns:
        ticker_stats = {}
        for ticker in df['ticker'].unique():
            ticker_mask = (df['ticker'] == ticker) & valid_mask
            ticker_data = df[ticker_mask]
            
            if len(ticker_data) > 0:
                ticker_valid_count = ticker_data['format_valid'].sum()
                ticker_total_count = (df['ticker'] == ticker).sum()
                
                ticker_stats[ticker] = {
                    'total_records': ticker_total_count,
                    'valid_predictions': ticker_valid_count,
                    'success_rate': ticker_valid_count / ticker_total_count if ticker_total_count > 0 else 0
                }
        
        quality_analysis['by_ticker'] = ticker_stats
        
        # Show top 5 tickers by success rate
        sorted_tickers = sorted(ticker_stats.items(), key=lambda x: x[1]['success_rate'], reverse=True)
        print(f"\n📊 Top tickers by success rate:")
        for ticker, stats in sorted_tickers[:5]:
            print(f"  {ticker}: {stats['success_rate']:.2%} ({stats['valid_predictions']}/{stats['total_records']})")
    
    # Distribution analysis
    for field in prediction_fields:
        if field in df.columns:
            valid_data = valid_predictions[field].dropna()
            
            if len(valid_data) > 0:
                # Check distribution characteristics
                distribution_stats = {
                    'skewness': valid_data.skew(),
                    'kurtosis': valid_data.kurtosis(),
                    'normality_shapiro': None,  # Would need scipy.stats
                    'outliers_iqr': 0
                }
                
                # Count outliers using IQR method
                Q1 = valid_data.quantile(0.25)
                Q3 = valid_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = ((valid_data < lower_bound) | (valid_data > upper_bound)).sum()
                distribution_stats['outliers_iqr'] = outliers
                
                quality_analysis['distribution_analysis'][field] = distribution_stats
                
                print(f"📊 {field} distribution: skew={distribution_stats['skewness']:.2f}, "
                      f"kurtosis={distribution_stats['kurtosis']:.2f}, "
                      f"outliers={outliers} ({outliers/len(valid_data):.1%})")
    
    return quality_analysis


def cross_validate_with_prepared_data(predictions_df: pd.DataFrame, prepared_df: pd.DataFrame) -> Dict[str, Any]:
    """Cross-validate predictions with original prepared data."""
    print("\n🔗 Cross-validating with prepared data...")
    
    cross_validation = {
        'data_alignment': True,
        'missing_predictions': [],
        'extra_predictions': [],
        'timestamp_alignment': True,
        'ticker_alignment': True,
        'errors': []
    }
    
    if prepared_df.empty:
        print("⚠️  No prepared data available for cross-validation")
        return cross_validation
    
    # Check ID alignment
    pred_ids = set(predictions_df['id'].astype(str))
    prep_ids = set(prepared_df['id'].astype(str))
    
    missing_preds = prep_ids - pred_ids
    extra_preds = pred_ids - prep_ids
    
    if missing_preds:
        cross_validation['missing_predictions'] = list(missing_preds)[:10]  # Show first 10
        cross_validation['data_alignment'] = False
        print(f"❌ Missing predictions for {len(missing_preds)} records")
    
    if extra_preds:
        cross_validation['extra_predictions'] = list(extra_preds)[:10]  # Show first 10
        print(f"⚠️  Extra predictions for {len(extra_preds)} records")
    
    if not missing_preds and not extra_preds:
        print("✅ Perfect ID alignment between predictions and prepared data")
    
    # Check timestamp alignment
    if 'timestamp' in predictions_df.columns and 'timestamp' in prepared_df.columns:
        pred_timestamps = set(pd.to_datetime(predictions_df['timestamp']))
        prep_timestamps = set(pd.to_datetime(prepared_df['timestamp']))
        
        if pred_timestamps != prep_timestamps:
            cross_validation['timestamp_alignment'] = False
            cross_validation['errors'].append("Timestamp mismatch between predictions and prepared data")
            print("❌ Timestamp alignment issues detected")
        else:
            print("✅ Timestamp alignment verified")
    
    # Check ticker alignment
    if 'ticker' in predictions_df.columns and 'ticker' in prepared_df.columns:
        pred_tickers = set(predictions_df['ticker'])
        prep_tickers = set(prepared_df['ticker'])
        
        if pred_tickers != prep_tickers:
            cross_validation['ticker_alignment'] = False
            cross_validation['errors'].append("Ticker mismatch between predictions and prepared data")
            print("❌ Ticker alignment issues detected")
        else:
            print("✅ Ticker alignment verified")
    
    return cross_validation


def analyze_error_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze error patterns and provide troubleshooting guidance."""
    print("\n🚨 Analyzing error patterns...")
    
    error_analysis = {
        'total_errors': 0,
        'error_types': {},
        'temporal_patterns': {},
        'ticker_patterns': {},
        'troubleshooting_guidance': []
    }
    
    if 'format_valid' not in df.columns:
        print("⚠️  No format_valid column found")
        return error_analysis
    
    error_mask = df['format_valid'] == False
    error_analysis['total_errors'] = error_mask.sum()
    
    if error_analysis['total_errors'] == 0:
        print("✅ No prediction errors found!")
        return error_analysis
    
    print(f"📊 Total errors: {error_analysis['total_errors']:,} ({error_analysis['total_errors']/len(df):.2%})")
    
    # Analyze error messages
    if 'error_message' in df.columns:
        error_messages = df[error_mask]['error_message'].dropna()
        if len(error_messages) > 0:
            error_types = error_messages.value_counts()
            error_analysis['error_types'] = error_types.to_dict()
            
            print(f"\n🔍 Error type breakdown:")
            for error_type, count in error_types.head(10).items():
                percentage = count / error_analysis['total_errors']
                print(f"  {count:,} ({percentage:.1%}): {error_type}")
    
    # Temporal patterns
    if 'timestamp' in df.columns:
        error_timestamps = pd.to_datetime(df[error_mask]['timestamp'])
        if len(error_timestamps) > 0:
            # Errors by hour
            error_hours = error_timestamps.dt.hour.value_counts().sort_index()
            if len(error_hours) > 0:
                error_analysis['temporal_patterns']['by_hour'] = error_hours.to_dict()
                
                peak_error_hour = error_hours.idxmax()
                print(f"\n⏰ Peak error hour: {peak_error_hour}:00 ({error_hours[peak_error_hour]} errors)")
    
    # Ticker patterns
    if 'ticker' in df.columns:
        ticker_errors = df[error_mask]['ticker'].value_counts()
        if len(ticker_errors) > 0:
            error_analysis['ticker_patterns'] = ticker_errors.to_dict()
            
            print(f"\n📊 Top tickers with errors:")
            for ticker, count in ticker_errors.head(5).items():
                total_ticker = (df['ticker'] == ticker).sum()
                error_rate = count / total_ticker
                print(f"  {ticker}: {count:,}/{total_ticker:,} ({error_rate:.2%})")
    
    # Generate troubleshooting guidance
    success_rate = (len(df) - error_analysis['total_errors']) / len(df)
    
    if success_rate >= 0.95:
        error_analysis['troubleshooting_guidance'].append("Excellent success rate - model is performing very well")
    elif success_rate >= 0.90:
        error_analysis['troubleshooting_guidance'].append("Good success rate - minor optimizations possible")
    elif success_rate >= 0.80:
        error_analysis['troubleshooting_guidance'].append("Moderate success rate - investigate common error patterns")
    else:
        error_analysis['troubleshooting_guidance'].append("Low success rate - significant investigation needed")
    
    if error_analysis['error_types']:
        most_common_error = max(error_analysis['error_types'].items(), key=lambda x: x[1])
        error_analysis['troubleshooting_guidance'].append(f"Most common error: {most_common_error[0]} ({most_common_error[1]} occurrences)")
    
    return error_analysis


def generate_validation_report(
    validation_results: Dict[str, Any],
    quality_analysis: Dict[str, Any],
    cross_validation: Dict[str, Any],
    error_analysis: Dict[str, Any]
) -> None:
    """Generate comprehensive validation report."""
    print("\n" + "=" * 70)
    print("📋 PREDICTION VALIDATION REPORT")
    print("=" * 70)
    
    # Overall Status
    overall_success = (
        validation_results['required_fields_present'] and
        validation_results['data_types_valid'] and
        validation_results['prediction_values_valid'] and
        cross_validation['data_alignment']
    )
    
    status_icon = "✅" if overall_success else "❌"
    status_text = "PASSED" if overall_success else "FAILED"
    
    print(f"\n🎯 Overall Validation Status: {status_icon} {status_text}")
    
    # Format Validation
    print(f"\n📋 Format Validation:")
    print(f"  Required fields present: {'✅' if validation_results['required_fields_present'] else '❌'}")
    print(f"  Data types valid: {'✅' if validation_results['data_types_valid'] else '❌'}")
    print(f"  Prediction values valid: {'✅' if validation_results['prediction_values_valid'] else '❌'}")
    print(f"  Format valid flags: {'✅' if validation_results['format_valid_flags'] else '❌'}")
    
    if validation_results['missing_fields']:
        print(f"  Missing fields: {validation_results['missing_fields']}")
    
    if validation_results['errors']:
        print(f"  Errors:")
        for error in validation_results['errors']:
            print(f"    - {error}")
    
    # Data Quality
    overall_stats = quality_analysis['overall_stats']
    print(f"\n📊 Data Quality:")
    print(f"  Total records: {overall_stats['total_records']:,}")
    print(f"  Valid predictions: {overall_stats['valid_predictions']:,}")
    print(f"  Success rate: {overall_stats['success_rate']:.2%}")
    
    # Prediction Statistics
    if quality_analysis['by_horizon']:
        print(f"\n📈 Prediction Statistics:")
        for horizon, stats in quality_analysis['by_horizon'].items():
            print(f"  {horizon}: mean={stats['mean']:.2f}bps, std={stats['std']:.2f}bps, "
                  f"range=[{stats['min']:.2f}, {stats['max']:.2f}]bps")
    
    # Cross-Validation
    print(f"\n🔗 Cross-Validation:")
    print(f"  Data alignment: {'✅' if cross_validation['data_alignment'] else '❌'}")
    print(f"  Timestamp alignment: {'✅' if cross_validation['timestamp_alignment'] else '❌'}")
    print(f"  Ticker alignment: {'✅' if cross_validation['ticker_alignment'] else '❌'}")
    
    if cross_validation['missing_predictions']:
        print(f"  Missing predictions: {len(cross_validation['missing_predictions'])} records")
    
    if cross_validation['extra_predictions']:
        print(f"  Extra predictions: {len(cross_validation['extra_predictions'])} records")
    
    # Error Analysis
    if error_analysis['total_errors'] > 0:
        print(f"\n🚨 Error Analysis:")
        print(f"  Total errors: {error_analysis['total_errors']:,}")
        
        if error_analysis['error_types']:
            most_common = max(error_analysis['error_types'].items(), key=lambda x: x[1])
            print(f"  Most common error: {most_common[0]} ({most_common[1]} occurrences)")
        
        if error_analysis['troubleshooting_guidance']:
            print(f"\n💡 Troubleshooting Guidance:")
            for guidance in error_analysis['troubleshooting_guidance']:
                print(f"  - {guidance}")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    
    if overall_success:
        print("  ✅ Predictions are ready for scoring and backtesting")
        print("  ✅ All validation checks passed successfully")
    else:
        print("  ❌ Address validation issues before proceeding")
        
        if not validation_results['required_fields_present']:
            print("  - Fix missing required fields")
        
        if not validation_results['prediction_values_valid']:
            print("  - Investigate invalid prediction values")
        
        if not cross_validation['data_alignment']:
            print("  - Check data alignment issues")
    
    success_rate = overall_stats['success_rate']
    if success_rate >= 0.95:
        print("  🎉 Excellent model performance!")
    elif success_rate >= 0.90:
        print("  👍 Good model performance")
    elif success_rate >= 0.80:
        print("  ⚠️  Monitor model performance")
    else:
        print("  🚨 Model performance needs attention")
    
    print(f"\n📁 Validation complete - results ready for next phase")
    print("=" * 70)


def save_validation_report(
    validation_results: Dict[str, Any],
    quality_analysis: Dict[str, Any],
    cross_validation: Dict[str, Any],
    error_analysis: Dict[str, Any]
) -> None:
    """Save validation report to JSON file."""
    report = {
        'timestamp': datetime.now().isoformat(),
        'validation_results': validation_results,
        'quality_analysis': quality_analysis,
        'cross_validation': cross_validation,
        'error_analysis': error_analysis
    }
    
    report_path = Path('eval_harness/outputs/validation_report.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"📁 Validation report saved to: {report_path}")


def main():
    """Main validation function."""
    print("🔍 Prediction Validation Suite")
    print("=" * 50)
    
    try:
        # Load predictions
        predictions_df = load_predictions()
        
        # Load prepared data for cross-validation
        prepared_df = load_prepared_data()
        
        # Run validation suite
        print("\n🧪 Running validation suite...")
        
        # 1. Validate data format
        validation_results = validate_data_format(predictions_df)
        
        # 2. Analyze prediction quality
        quality_analysis = analyze_prediction_quality(predictions_df)
        
        # 3. Cross-validate with prepared data
        cross_validation = cross_validate_with_prepared_data(predictions_df, prepared_df)
        
        # 4. Analyze error patterns
        error_analysis = analyze_error_patterns(predictions_df)
        
        # 5. Generate comprehensive report
        generate_validation_report(
            validation_results, quality_analysis, cross_validation, error_analysis
        )
        
        # 6. Save validation report
        save_validation_report(
            validation_results, quality_analysis, cross_validation, error_analysis
        )
        
        # Determine exit code
        overall_success = (
            validation_results['required_fields_present'] and
            validation_results['data_types_valid'] and
            validation_results['prediction_values_valid'] and
            cross_validation['data_alignment']
        )
        
        if overall_success:
            print("\n🎉 Validation completed successfully!")
            return 0
        else:
            print("\n⚠️  Validation completed with issues - check report for details")
            return 1
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
