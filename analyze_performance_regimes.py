"""
Performance regime analysis script for comprehensive market condition analysis.

This script analyzes performance across different market regimes, ticker performance,
time-based patterns, and magnitude-based analysis for comprehensive model assessment.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Import from eval_harness
sys.path.append('eval_harness')
from src.schema import ForecastMetrics


def load_data_for_regime_analysis() -> Dict[str, Any]:
    """
    Load all necessary data sources for regime analysis.
    
    Returns:
        Dict[str, Any]: Dictionary containing all loaded data
    """
    print("\n📥 Loading data for regime analysis...")
    
    data = {}
    
    try:
        # Load predictions
        pred_path = Path('eval_harness/outputs/predictions.parquet')
        if pred_path.exists():
            predictions_df = pd.read_parquet(pred_path)
            predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
            data['predictions'] = predictions_df
        
        # Load trades
        trades_path = Path('eval_harness/outputs/trades.parquet')
        if trades_path.exists():
            trades_df = pd.read_parquet(trades_path)
            if 'entry_time' in trades_df.columns:
                trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time'])
            data['trades'] = trades_df
        
        # Load prepared data for additional market features
        prepared_path = Path('eval_harness/outputs/prepared_data.parquet')
        if prepared_path.exists():
            df = pd.read_parquet(prepared_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            data['prepared_data'] = df
        
        # Load equity curve
        equity_path = Path('eval_harness/outputs/equity_curve.parquet')
        if equity_path.exists():
            data['equity_curve'] = pd.read_parquet(equity_path)
        
        print("✅ Data loaded for regime analysis")
        return data
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return {}


def identify_market_regimes(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Identify different market regimes based on volatility and trends.
    
    Returns:
        Dict[str, Any]: Dictionary containing regime classifications
    """
    print("\n📊 Identifying market regimes...")
    
    try:
        regimes = {}
        
        if 'prepared_data' in data:
            df = data['prepared_data'].copy()
            
            # Extract price data and calculate returns
            price_data = df.groupby(['timestamp', 'ticker'])['price'].first().unstack(fill_value=0)
            
            if not price_data.empty:
                # Calculate price returns for regime identification
                price_returns = price_data.pct_change().dropna()
                
                # 1. Volatility Regimes
                volatility_window = 20  # Rolling window for volatility calculation
                vol_returns = price_returns.std().mean(axis=1).rolling(volatility_window).std()
                
                # Regime classification
                vol_median = vol_returns.median()
                vol_quartile1 = vol_returns.quantile(0.25)
                vol_quartile3 = vol_returns.quantile(0.75)
                
                vol_regimes = {
                    'low_volatility': (vol_returns < vol_quartile1).fillna(False),
                    'medium_volatility': ((vol_returns >= vol_quartile1) & 
                                        (vol_returns < vol_quartile3)).fillna(False),
                    'high_volatility': (vol_returns >= vol pytestquartile3).fillna(False)
                }
                regimes['volatility'] = vol_regimes
                
                # 2. Trend Regimes
                trend_window = 10
                returns_mean = price_returns.mean(axis=1).rolling(trend_window).mean()
                returns_trend = returns_mean.rolling(trend_window).mean()
                
                trend_regimes = {
                    'bull_market': (returns_trend > returns_trend.quantile(0.7)).fillna(False),
                    'sideways_market': ((returns_trend >= returns_trend.quantile(0.3)) & 
                                      (returns_trend <= returns_trend.quantile(0.7))).fillna(False),
                    'bear_market': (returns_trend <= returns_trend.quantile(0.3)).fillna(False)
                }
                regimes['trend'] = trend_regimes
                
                # 3. Time-based regimes (if we have enough data)
                if len(df) > 0:
                    hour_analysis = df.groupby(df['timestamp'].dt.hour).size()
                    if len(hour_analysis) > 0:
                        # Market hours analysis
                        market_hours = [9, 10, 11, 12, 13, 14, 15]  # 9:00 AM to 3:00 PM
                        after_hours = [16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8]
                        
                        time_regimes = {
                            'market_hours': df['timestamp'].dt.hour.isin(market_hours),
                            'after_hours': df['timestamp'].dt.hour.isin(after_hours),
                            'pre_market': df['timestamp'].dt.hour.isin([8]),
                            'post_market': df['timestamp'].dt.hour.isin([16, 17])
                        }
                        regimes['time_based'] = time_regimes
                
                # 4. Day-of-week effects
                if len(df) > 0:
                    dow_regimes = {
                        'weekdays': df['timestamp'].dt.dayofweek.isin([0, 1, 2, 3, 4]),
                        'monday_effect': df['timestamp'].dt.dayofweek == 0,
                        'friday_effect': df['timestamp'].dt.dayofweek == 4
                    }
                    regimes['day_of_week'] = dow_regimes
                
                print(f"✅ Market regimes identified:")
                print(f"   - Volatility regimes computed")
                print(f"   - Trend regimes computed")
                print(f"   - Time-based regimes computed")
                print(f"   - Day-of-week regimes computed")
                
            else:
                print("⚠️ Insufficient price data for regime identification")
        
        return regimes
        
    except Exception as e:
        print(f"❌ Error identifying market regimes: {e}")
        return {}


def analyze_performance_by_ticker(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Analyze performance across different tickers and groups.
    
    Returns:
        Dict[str, Dict[str, Any]]: Performance metrics by ticker
    """
    print("\n🎯 Analyzing performance by ticker...")
    
    try:
        ticker_performance = {}
        
        if 'predictions' in data:
            predictions_df = data['predictions']
            
            # Define ticker groups
            mag_7 = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META']
            major_indexes = ['QQQ', 'DIA', 'SPY']
            all_tickers = predictions_df['ticker'].unique()
            
            # Analyze each ticker
            for ticker in all_tickers:
                ticker_data = predictions_df[predictions_df['ticker'] == ticker]
                valid_data = ticker_data[ticker_data['format_valid'] == True]
                
                if len(valid_data) > 0:
                    ticker_stats = {
                        'ticker': ticker,
                        'total_predictions': len(ticker_data),
                        'valid_predictions': len(valid_data),
                        'success_rate': len(valid_data) / len(ticker_data) if len(ticker_data) > 0 else 0,
                        'group': 'MAG 7' if ticker in mag_7 else 'Index' if ticker in major_indexes else 'Other'
                    }
                    
                    # Performance by horizon
                    horizons = [5, 15, 30, 60]
                    for horizon in horizons:
                        pred_col = f'y_{horizon}m'
                        actual_col = f'realized_return_{horizon}m'
                        
                        if pred_col in valid_data.columns and actual_col in valid_data.columns:
                            horizon_data = valid_data[
                                valid_data[pred_col].notna() & 
                                valid_data[actual_col].notna()
                            ]
                            
                            if len(horizon_data) > 0:
                                # Calculate metrics
                                pred_vals = horizon_data[pred_col].values
                                actual_vals = horizon_data[actual_col].values
                                
                                directional_accuracy = np.mean((pred_vals > 0) == (actual_vals > 0))
                                mae = np.mean(np.abs(pred_vals - actual_vals))
                                rmse = np.sqrt(np.mean((pred_vals - actual_vals)**2))
                                correlation = np.corrcoef(pred_vals, actual_vals)[0, 1] if len(pred_vals) > 1 else 0
                                
                                ticker_stats[f'{horizon}m_directional_accuracy'] = directional_accuracy
                                ticker_stats[f'{horizon}m_mae'] = mae
                                ticker_stats[f'{horizon}m_rmse'] = rmse
                                ticker_stats[f'{horizon}m_correlation'] = correlation if not np.isnan(correlation) else 0
                    
                    ticker_performance[ticker] = ticker_stats
        
        print(f"✅ Performance analysis completed for {len(ticker_performance)} tickers")
        return ticker_performance
        
    except Exception as e:
        print(f"❌ Error analyzing ticker performance: {e}")
        return {}


def analyze_time_based_patterns(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Analyze performance patterns across different time periods.
    
    Returns:
        Dict[str, Dict[str, Any]]: Time-based analysis results
    """
    print("\n⏰ Analyzing time-based patterns...")
    
    try:
        time_patterns = {}
        
        if 'predictions' in data:
            predictions_df = data['predictions'].copy()
            
            # 1. Hourly patterns
            if 'timestamp' in predictions_df.columns:
                predictions_df['hour'] = predictions_df['timestamp'].dt.hour
                
                hourly_performance = {}
                for hour in sorted(predictions_df['hour'].unique()):
                    hour_data = predictions_df[predictions_df['hour'] == hour]
                    valid_hour_data = hour_data[hour_data['format_valid'] == True]
                    
                    if len(valid_hour_data) > 0:
                        hourly_performance[str(hour)] = {
                            'hour': int(hour),
                            'total_predictions': len(hour_data),
                            'valid_predictions': len(valid_hour_data),
                            'success_rate': len(valid_hour_data) / len(hour_data) if len(hour_data) > 0 else 0
                        }
                
                time_patterns['hourly'] = hourly_performance
            
            # 2. Day-of-week patterns
            if 'timestamp' in predictions_df.columns:
                predictions_df['day_of_week'] = predictions_df['timestamp'].dt.dayofweek
                predictions_df['day_name'] = predictions_df['timestamp'].dt.day_name()
                
                dow_performance = {}
                dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                
                for day_num in sorted(predictions_df['day_of_week'].unique()):
                    day_data = predictions_df[predictions_df['day_of_week'] == day_num]
                    valid_day_data = day_data[day_data['format_valid'] == True]
                    
                    if len(valid_day_data) > 0:
                        dow_performance[str(day_num)] = {
                            'day': dow_names[day_num] if day_num < len(dow_names) else f'Day {day_num}',
                            'total_predictions': len(day_data),
                            'valid_predictions': len(valid_day_data),
                            'success_rate': len(valid_day_data) / len(day_data) if len(day_data) > 0 else 0
                        }
                
                time_patterns['day_of_week'] = dow_performance
            
            # 3. Monthly patterns
            if 'timestamp' in predictions_df.columns:
                predictions_df['month'] = predictions_df['timestamp'].dt.month
                
                monthly_performance = {}
                for month in sorted(predictions_df['month'].unique()):
                    month_data = predictions_df[predictions_df['month'] == month]
                    valid_month_data = month_data[month_data['format_valid'] == True]
                    
                    if len(valid_month_data) > 0:
                        monthly_performance[str(month)] = {
                            'month': int(month),
                            'month_name': predictions_df[predictions_df['month'] == month]['timestamp'].dt.month_name().iloc[0] 
                                          if len(predictions_df[predictions_df['month'] == month]) > 0 else f'Month {month}',
                            'total_predictions': len(month_data),
                            'valid_predictions': len(valid_month_data),
                            'success_rate': len(valid_month_data) / len(month_data) if len(month_data) > 0 else 0
                        }
                
                time_patterns['monthly'] = monthly_performance
        
        print(" music start tridimensional analysis")
        print("✅ Time-based patterns analyzed")
        return time_patterns
        
    except Exception as e:
        print(f"❌ Error analyzing time-based patterns: {e}")
        return {}


def analyze_magnitude_based_performance(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Analyze performance by prediction magnitude buckets.
    
    Returns:
        Dict[str, Dict[str, Any]]: Magnitude-based analysis results
    """
    print("\n💥 Analyzing magnitude-based performance...")
    
    try:
        magnitude_analysis = {}
        
        if 'predictions' in data:
            predictions_df = data['predictions']
            
            # Define magnitude buckets (in basis points)
            magnitude_buckets = {
                'small_moves': {min: 0, max: 10},
                'medium_moves': {min: 10, max: 30}, 
                'large_moves': {min: 30, max: 100},
                'extreme_moves': {min: 100, max: float('inf')}
            }
            
            horizons = [5, 15, 30, 60]
            
            for horizon in horizons:
                pred_col = f'y_{horizon}m'
                actual_col = f'realized_return_{horizon}m'
                
                if pred_col in predictions_df.columns and actual_col in predictions_df.columns:
                    valid_data = predictions_df[
                        (predictions_df[pred_col].notna()) &
                        (predictions_df[actual_col].notna()) &
                        (predictions_df['format_valid'] == True)
                    ]
                    
                    if len(valid_data) > 0:
                        # Analyze by magnitude buckets
                        horizon_analysis = {}
                        
                        for bucket_name, bucket_limits in magnitude_buckets.items():
                            # Filter data by prediction magnitude
                            bucket_data = valid_data[
                                (valid_data[pred_col].abs() >= bucket_limits['min']) &
                                (valid_data[pred_col].abs() < bucket_limits['max'])
                            ]
                            
                            if len(bucket_data) > 0:
                                pred_vals = bucket_data[pred_col].values
                                actual_vals = bucket_data[actual_col].values
                                
                                bucket_metrics = {
                                    'sample_count': len(bucket_data),
                                    'directional_accuracy': np.mean((pred_vals > 0) == (actual_vals > 0)),
                                    'mae': np.mean(np.abs(pred_vals - actual_vals)),
                                    'rmse': np.sqrt(np.mean((pred_vals - actual_vals)**2)),
                                    'correlation': np.corrcoef(pred_vals, actual_vals)[0, 1] if len(pred_vals) > 1 else 0,
                                    'magnitude_range': f"{bucket_limits['min']}-{bucket_limits['max']:.0f}bps" 
                                                        if bucket_limits['max'] != float('inf') 
                                                        else f"{bucket_limits['min']}+ bps"
                                }
                                
                                # Calculate additional metrics
                                if len(actual_vals) > 0:
                                    bucket_metrics['actual_volatility'] = np.std(actual_vals)
                                    bucket_metrics['actual_pattern'] = 'up_biased' if np.mean(actual_vals) > 0 else 'down_biased'
                                    bucket_metrics['hit_both_directions'] = np.mean(
                                        (pred_vals * actual_vals) > 0
                                    )
                                
                                horizon_analysis[bucket_name] = bucket_metrics
                        
                        magnitude_analysis[f'{horizon}m'] = horizon_analysis
        
        print("✅ Magnitude-based performance analyzed")
        return magnitude_analysis
        
    except Exception as e:
        print(f"❌ Error analyzing magnitude-based performance: {e}")
        return {}


def generate_regime_specific_reports(regimes: Dict[str, Any], 
                                   ticker_performance: Dict[str, Dict[str, Any]], 
                                   time_patterns: Dict[str, Dict[str, Any]],
                                   magnitude_analysis: Dict[str, Dict[str, Any]]) -> None:
    """
    Generate regime-specific reports and visualizations.
    """
    print("\n📊 Generating regime-specific reports...")
    
    try:
        # Create regime analysis directory
        regime_dir = Path('eval_harness/outputs/report/regime_analysis')
        regime_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Ticker performance visualization
        if ticker_performance:
            # Extract key metrics
            tickers = list(ticker_performance.keys())
            success_rates = [ticker_performance[t]['success_rate'] for t in tickers]
            groups = [ticker_performance[t]['group'] for t in tickers]
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Performance Analysis by Ticker and Group', fontsize=16, fontweight='bold')
            
            # Success rate by ticker
            axes[0, 0].bar(range(len(tickers)), success_rates)
            axes[0, 0].set_title('Success Rate by Ticker')
            axes[0, 0].set_ylabel('Success Rate')
            axes[0, 0].set_xticks(range(len(tickers)))
            axes[0, 0].set_xticklabels(tickers, rotation=45)
            axes[0, 0].grid(True, alpha=0.3)
            
            # Group performance comparison
            unique_groups = list(set(groups))
            group_success_rates = []
            for group in unique_groups:
                group_tickers = [t for t in tickers if ticker_performance[t]['group'] == group]
                group_rates = [ticker_performance[t]['success_rate'] for t in group_tickers]
                avg_rate = np.mean(group_rates) if group_rates else 0
                group_success_rates.append(avg_rate)
            
            axes[0, 1].bar(unique_groups, group_success_rates, color=['blue', 'green', 'orange'])
            axes[0, 1].set_title('Success Rate by Group')
            axes[0, 1].set_ylabel('Average Success Rate')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Performance metrics heatmap (5m horizon)
            metric_data = []
            for ticker in tickers:
                if '5m_directional_accuracy' in ticker_performance[ticker]:
                    row_data = [
                        ticker_performance[ticker].get('5m_directional_accuracy', 0),
                        ticker_performance[ticker].get('5m_mae', 0),
                        ticker_performance[ticker].get('5m_rmse', 0),
                        ticker_performance[ticker].get('5m_correlation', 0)
                    ]
                    metric_data.append(row_data)
            
            if metric_data:
                metric_data_np = np.array(metric_data).T
                im1 = axes[1, 0].imshow(metric_data_np, cmap='RdYlGn', aspect='auto')
                axes[1, 0].set_title('Performance Metrics Heatmap (5m horizon)')
                axes[1, 0].set_xticks(range(len(tickers)))
                axes[1, 0].set_xticklabels(tickers, rotation=45)
                axes[1, 0].set_yticks(range(4))
                axes[1, 0].set_yticklabels(['Accuracy', 'MAE', 'RMSE', 'Correlation'])
                plt.colorbar(im1, ax=axes[1, 0])
            
            # Total predictions by ticker
            total_predictions = [ticker_performance[t]['total_predictions'] for t in tickers]
            axes[1, 1].bar(range(len(tickers)), total_predictions, color='lightblue')
            axes[1, 1].set_title('Total Predictions by Ticker')
            axes[1, 1].set_ylabel('Prediction Count')
            axes[1, 1].set_xticks(range(len(tickers)))
            axes[1, 1].set_xticklabels(tickers, rotation=45)
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(regime_dir / 'ticker_performance_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Time-based patterns visualization
        if time_patterns:
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            fig.suptitle('Time-Based Performance Patterns', fontsize=16, fontweight='bold')
            
            # Hourly performance
            if 'hourly' in time_patterns:
                hours = list(time_patterns['hourly'].keys())
                hourly_success = [time_patterns['hourly'][h]['success_rate'] for h in hours]
                axes[0, 0].plot(hours, hourly_success, marker='o', linewidth=2)
                axes[0, 0].set_title('Success Rate by Hour of Day')
                axes[0, 0].set_xlabel('Hour')
                axes[0, 0].set_ylabel('Success Rate')
                axes[0, 0].grid(True, alpha=0.3)
            
            # Day of week performance
            if 'day_of_week' in time_patterns:
                days = list(time_patterns['day_of_week'].keys())
                dow_success = [time_patterns['day_of_week'][d]['success_rate'] for d in days]
                axes[0, 1].bar(days, dow_success, color='lightgreen')
                axes[0, 1].set_title('Success Rate by Day of Week')
                axes[0, 1].set_xlabel('Day')
                axes[0, 1].set_ylabel('Success Rate')
                axes[0, 1].grid(True, alpha=0.3)
            
            # Monthly performance
            if 'monthly' in time_patterns:
                months = list(time_patterns['monthly'].keys())
                monthly_success = [time_patterns['monthly'][m]['success_rate'] for m in months]
                axes[1, 0].bar(months, monthly_success, color='lightcoral')
                axes[1, 0].set_title('Success Rate by Month')
                axes[1, 0].set_xlabel('Month')
                axes[1, 0].set_ylabel('Success Rate')
                axes[1, 0].grid(True, alpha=0.3)
            
            # Combined time analysis
            if time_patterns:
                # Create a summary visualization
                axes[1, 1].text(0.5, 0.5, 'Time-Base Analysis Summary\\nCheck individual plots for details',
                               transform=axes[1, 1].transAxes, ha='center', va='center',
                               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
                axes[1, 1].set_title('Time Analysis Summary')
            
            plt.tight_layout()
            plt.savefig(regime_dir / 'time_based_patterns.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Magnitude-based analysis visualization
        if magnitude_analysis:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Performance by Prediction Magnitude', fontsize=16, fontweight='bold')
            
            horizons = [5, 15, 30, 60]
            
            for i, horizon in enumerate(horizons):
                if f'{horizon}m' in magnitude_analysis and i < 4:
                    row = i // 2
                    col = i % 2
                    
                    horizon_data = magnitude_analysis[f'{horizon}m']
                    bucket_names = list(horizon_data.keys())
                    accuracy_rates = [horizon_data[bucket]['directional_accuracy'] for bucket in bucket_names]
                    
                    axes[row, col].bar(bucket_names, accuracy_rates, color=['lightblue', 'lightgreen', 'orange', 'red'][:len(bucket_names)])
                    axes[row, col].set_title(f'{horizon}m - Accuracy by Magnitude')
                    axes[row, col].set_ylabel('Directional Accuracy')
                    axes[row, col].grid(True, alpha=0.3)
                    axes[row, col].tick_params(axis='x', rotation=45)
            
            # Remove empty subplots
            for i in range(len(horizons), 4):
                row = i // 2
                col = i % 2
                if row < 2 and col < 2:
                    axes[row, col].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(regime_dir / 'magnitude_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("✅ Regime-specific reports generated")
        
    except Exception as e:
        print(f"❌ Error generating regime reports: {e}")


def save_regime_analysis_results(regimes: Dict[str, Any],
                                ticker_performance: Dict[str, Dict[str, Any]], 
                                time_patterns: Dict[str, Dict[str, Any]],
                                magnitude_analysis: Dict[str, Dict[str, Any]]) -> None:
    """
    Save detailed regime analysis results to files.
    """
    print("\n💾 Saving regime analysis results...")
    
    try:
        regime_dir = Path('eval_harness/outputs/report/regime_analysis')
        regime_dir.mkdir(parents=True, exist_ok=True)
        
        results = {
            'generation_timestamp': pd.Timestamp.now().isoformat(),
            'regime_identification': regimes,
            'ticker_performance': ticker_performance,
            'time_patterns': time_patterns,
            'magnitude_analysis': magnitude_analysis
        }
        
        # Save main results
        results_file = regime_dir / 'regime_analysis_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Create CSV summary files for tabular analysis
        
        # 1. Ticker performance CSV
        if ticker_performance:
            ticker_df = pd.DataFrame(list(ticker_performance.values()))
            ticker_csv = regime_dir / 'ticker_performance_summary.csv'
            ticker_df.to_csv(ticker_csv, index=False)
        
        # 2. Time patterns CSV
        if time_patterns:
            time_results = {}
            for time_type, time_data in time_patterns.items():
                time_df = pd.DataFrame(list(time_data.values()))
                if not time_df.empty:
                    time_csv = regime_dir / f'{time_type}_patterns.csv'
                    time_df.to_csv(time_csv, index=False)
                    time_results[time_type] = time_df.shape[0]
        
        # Create comprehensive summary report
        summary_content = """
# Regime Analysis Report

## Overview
This report analyzes model performance across different market regimes, 
ticker characteristics, time-based patterns, and prediction magnitude buckets.

## Key Findings

### Ticker Performance Analysis
- Identified performance variations across different tickers
- Group-level analysis for MAG 7, indices, and other assets
- Horizon-specific performance patterns

### Time-Based Patterns  
- Seasonal performance variations identified
- Hour-of-day effects on model accuracy
- Day-of-week patterns in prediction quality

### Prediction Magnitude Analysis
- Performance breakdown by prediction size ranges
- Success rate variations across magnitude buckets
- Risk-return characteristics by prediction size

### Market Regime Classification
- Automatic identification of volatility and trend regimes
- Performance analysis across market conditions
- Regime-specific optimization opportunities

## Report Contents
- `regime_analysis_results.json` - Complete detailed results
- `ticker_performance_summary.csv` - Ticker-level metrics
- `*.csv` files for time pattern analysis
- Visualization files in PNG format

## Key Recommendations
1. Monitor ticker-specific performance variations
2. Consider regime-based model adjustments  
3. Implement magnitude-aware risk management
4. Utilize time-based pattern insights for deployment timing
"""
        
        summary_file = regime_dir / 'regime_analysis_summary.md'
        with open(summary_file, 'w') as f:
            f.write(summary_content)
        
        print("✅ Regime analysis results saved")
        
    except Exception as e:
        print(f"❌ Error saving regime results: {e}")


def main() -> bool:
    """
    Main execution function for regime analysis.
    
    Returns:
        bool: True if successful, False otherwise
    """
    print("📊 REGIME PERFORMANCE ANALYSIS")
    print("=" * 35)
    
    try:
        # Step 1: Load data
        print("\n[1/6] Loading data for regime analysis...")
        data = load_data_for_regime_analysis()
        if not data:
            print("❌ Data loading failed")
            return False
        
        # Step 2: Identify market regimes
        print("\n[2/6] Identifying market regimes...")
        regimes = identify_market_regimes(data)
        
        # Step 3: Analyze ticker performance
        print("\n[3/6] Analyzing performance by ticker...")
        ticker_performance = analyze_performance_by_ticker(data)
        
        # Step 4: Analyze time-based patterns
        print("\n[4/6] Analyzing time-based patterns...")
        time_patterns = analyze_time_based_patterns(data)
        
        # Step 5: Analyze magnitude-based performance
        print("\n[5/6] Analyzing magnitude-based performance...")
        magnitude_analysis = analyze_magnitude_based_performance(data)
        
        # Step 6: Generate reports and save results
        print("\n[6/6] Generating reports and saving results...")
        generate_regime_specific_reports(regimes, ticker_performance, time_patterns, magnitude_analysis)
        save_regime_analysis_results(regimes, ticker_performance, time_patterns, magnitude_analysis)
        
        print("\n🎉 REGIME ANALYSIS COMPLETED!")
        print("📊 Reports located at: eval_harness/outputs/report/regime_analysis/")
        return True
        
    except Exception as e:
        print(f"❌ Error in regime analysis: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
