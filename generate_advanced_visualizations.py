"""
Advanced visualization generation script for the evaluation harness.

This script creates comprehensive visualizations beyond the base report including
multi-horizon equity curves, prediction vs actual analysis, calibration curves,
performance heatmaps, and interactive dashboards.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from plotly.offline import plot as plot_html

# Import from eval_harness
sys.path.append('eval_harness')
from src.schema import ForecastMetrics, BacktestMetrics


def load_all_data_sources() -> Dict[str, Any]:
    """
    Load data from multiple sources for visualization generation.
    
    Returns:
        Dict[str, Any]: Dictionary containing all loaded data
    """
    print("\n📥 Loading all data sources...")
    
    data = {}
    
    try:
        # Load forecast metrics
        metrics_path = Path('eval_harness/outputs/metrics.json')
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                data['forecast_metrics'] = json.load(f)
        
        # Load backtest metrics
        backtest_path = Path('eval_harness/outputs/backtest_metrics.json')
        if backtest_path.exists():
            with open(backtest_path, 'r') as f:
                data['backtest_metrics'] = json.load(f)
        
        # Load predictions
        pred_path = Path('eval_harness/outputs/predictions.parquet')
        if pred_path.exists():
            data['predictions'] = pd.read_parquet(pred_path)
        
        # Load trades
        trades_path = Path('eval_harness/outputs/trades.parquet')
        if trades_path.exists():
            data['trades'] = pd.read_parquet(trades_path)
        
        # Load equity curve
        equity_path = Path('eval_harness/outputs/equity_curve.parquet')
        if equity_path.exists():
            data['equity_curve'] = pd.read_parquet(equity_path)
        
        # Load prepared data for additional analysis
        prepared_path = Path('eval_harness/outputs/prepared_data.parquet')
        if prepared_path.exists():
            data['prepared_data'] = pd.read_parquet(prepared_path)
        
        print("✅ All data sources loaded successfully")
        return data
        
    except Exception as e:
        print(f"❌ Error loading data sources: {e}")
        return {}


def create_multi_horizon_equity_curves(data: Dict[str, Any]) -> None:
    """
    Create multi-horizon equity curve visualizations.
    """
    print("\n📈 Creating multi-horizon equity curves...")
    
    if 'equity_curve' not in data or data['equity_curve'].empty:
        print("⚠️ Equity curve data not available")
        return
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        equity_df = data['equity_curve']
        
        # Create comprehensive equity curve visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Multi-Horizon Equity Curves with Performance Analysis', fontsize=16, fontweight='bold')
        
        horizons = [5, 15, 30, 60]
        
        for i, horizon in enumerate(horizons):
            row = i // 2
            col = i % 2
            
            if f'return_{horizon}m' in equity_df.columns:
                # Extract returns for this horizon
                returns = equity_df[f'return_{horizon}m'].dropna()
                
                if len(returns) > 0:
                    # Calculate cumulative returns
                    cumulative = (1 + returns).cumprod()
                    
                    # Plot cumulative returns
                    axes[row, col].plot(cumulative.index, cumulative.values, 
                                      linewidth=2, color=f'C{i}', alpha=0.8)
                    
                    # Calculate and display key statistics
                    total_return = (cumulative.iloc[-1] - 1) * 100
                    volatility = returns.std() * np.sqrt(252 * 24 * 12)  # Annualized
                    sharpe = total_return / (volatility if volatility > 0 else 1)
                    max_dd = 0
                    
                    if len(cumulative) > 0:
                        peak = cumulative.cummax()
                        drawdown = (cumulative - peak) / peak
                        max_dd = drawdown.min() * 100
                    
                    # Add statistical annotations
                    stats_text = f'{horizon}m Horizon\\n'
                    stats_text += f'Total Return: {total_return:.1f}%\\n'
                    stats_text += f'Volatility: {volatility:.1f}%\\n'
                    stats_text += f'Sharpe: {sharpe:.2f}\\n'
                    stats_text += f'Max DD: {max_dd:.1f}%'
                    
                    axes[row, col].text(0.02, 0.98, stats_text,
                                      transform=axes[row, col].transAxes,
                                      verticalalignment='top',
                                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    
                    axes[row, col].set_title(f'{horizon}-Minute Horizon')
                    axes[row, col].set_ylabel('Cumulative Return')
                    axes[row, col].grid(True, alpha=0.3)
                    axes[row, col].set_ylim([cumulative.min() * 0.95, cumulative.max() * 1.05])
        
        # Remove empty subplots
        for i in range(len(horizons), 4):
            row = i // 2
            col = i % 2
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'multi_horizon_equity_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create combined comparison plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        colors = ['blue', 'green', 'orange', 'red']
        
        for horizon, color in zip(horizons, colors):
            if f'return_{horizon}m' in equity_df.columns:
                returns = equity_df[f'return_{horizon}m'].dropna()
                
                if len(returns) > 0:
                    cumulative = (1 + returns).cumprod()
                    ax.plot(cumulative.index, cumulative.values, 
                           label=f'{horizon}m horizon', 
                           linewidth=2, color=color, alpha=0.8)
        
        ax.set_title('Combined Multi-Horizon Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel('Cumulative Return', fontsize=12)
        ax.set_xlabel('Time Period', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add performance summary
        ax.text(0.02, 0.98, f'Performance Summary\\nGenerated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}',
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'combined_multi_horizon_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Multi-horizon equity curves created")
        
    except Exception as e:
        print(f"❌ Error creating multi-horizon equity curves: {e}")


def create_prediction_vs_actual_analysis(data: Dict[str, Any]) -> None:
    """
    Create prediction vs actual scatter plots with detailed analysis.
    """
    print("\n🎯 Creating prediction vs actual analysis...")
    
    if 'predictions' not in data or data['predictions'].empty:
        print("⚠️ Predictions data not available")
        return
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        predictions_df = data['predictions']
        horizons = [5, 15, 30, 60]
        
        # Create comprehensive prediction vs actual plots
        for horizon in horizons:
            pred_col = f'y_{horizon}m'
            actual_col = f'realized_return_{horizon}m'
            
            if pred_col in predictions_df.columns and actual_col in predictions_df.columns:
                # Filter valid data
                valid_data = predictions_df[
                    (predictions_df[pred_col].notna()) & 
                    (predictions_df[actual_col].notna()) &
                    (predictions_df['format_valid'] == True)
                ]
                
                if len(valid_data) > 0:
                    # Create scatter plot with hexbin for density
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
                    
                    # Regular scatter plot
                    ax1.scatter(valid_data[pred_col], valid_data[actual_col], 
                              alpha=0.6, s=20, c='blue')
                    
                    # Add perfect prediction line
                    min_val = min(valid_data[pred_col].min(), valid_data[actual_col].min())
                    max_val = max(valid_data[pred_col].max(), valid_data[actual_col].max())
                    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2, label='Perfect Prediction')
                    
                    # Calculate metrics
                    mae = np.mean(np.abs(valid_data[pred_col] - valid_data[actual_col]))
                    rmse = np.sqrt(np.mean((valid_data[pred_col] - valid_data[actual_col])**2))
                    correlation = valid_data[pred_col].corr(valid_data[actual_col])
                    direction_accuracy = np.mean((valid_data[pred_col] > 0) == (valid_data[actual_col] > 0))
                    
                    # Add metrics annotations
                    metrics_text = f'MAE: {mae:.2f} bps\\nRMSE: {rmse:.2f} bps\\nCorrelation: {correlation:.3f}\\nDirection Accuracy: {direction_accuracy:.3f}'
                    ax1.text(0.05, 0.95, metrics_text,
                           transform=ax1.transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    
                    ax1.set_xlabel(f'Predicted Returns ({horizon}m)')
                    ax1.set_ylabel(f'Actual Returns ({horizon}m)')
                    ax1.set_title(f'Prediction vs Actual Scatter ({horizon}m)')
                    ax1.grid(True, alpha=0.3)
                    ax1.legend()
                    
                    # Hexbin density plot
                    hb = ax2.hexbin(valid_data[pred_col], valid_data[actual_col], 
                                   gridsize=30, cmap='Blues', alpha=0.7)
                    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
                    ax2.set_xlabel(f'Predicted Returns ({horizon}m)')
                    ax2.set_ylabel(f'Actual Returns ({horizon}m)')
                    ax2.set_title(f'Prediction Density Map ({horizon}m)')
                    plt.colorbar(hb, ax=ax2, label='Density')
                    ax2.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plt.savefig(vis_dir / f'prediction_analysis_{horizon}m.png', dpi=300, bbox_inches='tight')
                    plt.close()
        
        print("✅ Prediction vs actual analysis created")
        
    except Exception as e:
        print(f"❌ Error creating prediction vs actual analysis: {e}")


def create_calibration_analysis(data: Dict[str, Any]) -> None:
    """
    Create calibration curves for prediction quality assessment.
    """
    print("\n🔍 Creating calibration analysis...")
    
    if 'predictions' not in data or data['predictions'].empty:
        print("⚠️ Predictions data not available")
        return
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        predictions_df = data['predictions']
        horizons = [5, 15, 30, 60]
        
        # Create calibration plots for each horizon
        for horizon in horizons:
            pred_col = f'y_{horizon}m'
            actual_col = f'realized_return_{horizon}m'
            
            if pred_col in predictions_df.columns and actual_col in predictions_df.columns:
                valid_data = predictions_df[
                    (predictions_df[pred_col].notna()) & 
                    (predictions_df[actual_col].notna()) &
                    (predictions_df['format_valid'] == True)
                ]
                
                if len(valid_data) > 10:  # Need sufficient data for calibration
                    # Calculate absolute returns for magnitude-based calibration
                    pred_magnitude = np.abs(valid_data[pred_col])
                    actual_magnitude = np.abs(valid_data[actual_col])
                    
                    # Create bins for calibration
                    n_bins = 10
                    quantiles = np.linspace(0, 1, n_bins + 1)
                    
                    pred_quantiles = pred_magnitude.quantile(quantiles).values
                    
                    bin_centers = []
                    actual_means = []
                    bin_counts = []
                    
                    for i in range(n_bins):
                        if i == n_bins - 1:
                            mask = (pred_magnitude >= pred_quantiles[i]) & (pred_magnitude <= pred_quantiles[i + 1])
                        else:
                            mask = (pred_magnitude >= pred_quantiles[i]) & (pred_magnitude < pred_quantiles[i + 1])
                        
                        bin_data = actual_magnitude[mask]
                        if len(bin_data) > 0:
                            bin_centers.append((pred_quantiles[i] + pred_quantiles[i + 1]) / 2)
                            actual_means.append(bin_data.mean())
                            bin_counts.append(len(bin_data))
                    
                    if bin_centers and actual_means:
                        # Create calibration plot
                        fig, ax = plt.subplots(figsize=(10, 8))
                        
                        # Scatter plot with point sizes proportional to bin counts
                        scatter = ax.scatter(bin_centers, actual_means, 
                                           s=[count * 3 for count in bin_counts],
                                           alpha=0.7, c=bin_counts, cmap='viridis')
                        
                        # Add perfect calibration line
                        min_val = min(min(bin_centers), min(actual_means))
                        max_val = max(max(bin_centers), max(actual_means))
                        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2, label='Perfect Calibration')
                        
                        # Add statistics
                        mean_pred = np.mean(bin_centers)
                        mean_actual = np.mean(actual_means)
                        calibration_error = np.mean(np.abs(np.array(bin_centers) - np.array(actual_means)))
                        
                        stats_text = f'Mean Predicted: {mean_pred:.3f}\\nMean Actual: {mean_actual:.3f}\\nCalibration Error: {calibration_error:.3f}'
                        ax.text(0.05, 0.95, stats_text,
                               transform=ax.transAxes, verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                        
                        plt.colorbar(scatter, ax=ax, label='Sample Count')
                        ax.set_xlabel(f'Predicted Magnitude ({horizon}m)')
                        ax.set_ylabel(f'Actual Magnitude ({horizon}m)')
                        ax.set_title(f'Calibration Curve ({horizon}m)')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        plt.savefig(vis_dir / f'calibration_{horizon}m.png', dpi=300, bbox_inches='tight')
                        plt.close()
        
        print("✅ Calibration analysis created")
        
    except Exception as e:
        print(f"❌ Error creating calibration analysis: {e}")


def create_performance_heatmaps(data: Dict[str, Any]) -> None:
    """
    Create performance heatmaps for cross-sectional analysis.
    """
    print("\n🔥 Creating performance heatmaps...")
    
    if 'predictions' not in data or data['predictions'].empty:
        print("⚠️ Predictions data not available")
        return
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        predictions_df = data['predictions']
        tickers = predictions_df['ticker'].unique()
        horizons = [5, 15, 30, 60]
        
        # Performance by ticker and horizon heatmap
        accuracy_matrix = []  # For directional accuracy
        mae_matrix = []      # For MAE
        corr_matrix = []      # For correlation
        
        for ticker in tickers:
            ticker_row_acc = []
            ticker_row_mae = []
            ticker_row_corr = []
            
            for horizon in horizons:
                pred_col = f'y_{horizon}m'
                actual_col = f'realized_return_{horizon}m'
                
                ticker_data = predictions_df[
                    (predictions_df['ticker'] == ticker) & 
                    (predictions_df[pred_col].notna()) & 
                    (predictions_df[actual_col].notna()) &
                    (predictions_df['format_valid'] == True)
                ]
                
                if len(ticker_data) > 0:
                    pred_vals = ticker_data[pred_col].values
                    actual_vals = ticker_data[actual_col].values
                    
                    # Directional accuracy
                    directional_accuracy = np.mean((pred_vals > 0) == (actual_vals > 0))
                    ticker_row_acc.append(directional_accuracy)
                    
                    # MAE
                    mae = np.mean(np.abs(pred_vals - actual_vals))
                    ticker_row_mae.append(mae)
                    
                    # Correlation
                    correlation = np.corrcoef(pred_vals, actual_vals)[0, 1] if len(pred_vals) > 1 else 0
                    ticker_row_corr.append(correlation if not np.isnan(correlation) else 0)
                else:
                    ticker_row_acc.append(0)
                    ticker_row_mae.append(np.nan)
                    ticker_row_corr.append(0)
            
            accuracy_matrix.append(ticker_row_acc)
            mae_matrix.append(ticker_row_mae)
            corr_matrix.append(ticker_row_corr)
        
        # Create subplots for different metrics
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Performance Analysis Heatmaps', fontsize=16, fontweight='bold')
        
        # Directional Accuracy Heatmap
        im1 = axes[0, 0].imshow(np.array(accuracy_matrix), cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        axes[0, 0].set_title('Directional Accuracy')
        axes[0, 0].set_xticks(range(len(horizons)))
        axes[0, 0].set_xticklabels([f'{h}m' for h in horizons])
        axes[0, 0].set_yticks(range(len(tickers)))
        axes[0, 0].set_yticklabels(tickers)
        axes[0, 0].set_ylabel('Ticker')
        axes[0, 0].set_xlabel('Horizon')
        
        # Add text annotations with values
        for i in range(len(tickers)):
            for j in range(len(horizons)):
                text = axes[0, 0].text(j, i, f'{accuracy_matrix[i][j]:.3f}',
                                     ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im1, ax=axes[0, 0])
        
        # MAE Heatmap
        mae_array = np.array(mae_matrix)
        valid_mae = np.isfinite(mae_array)
        if np.any(valid_mae):
            mae_min, mae_max = np.nanmin(mae_array[valid_mae]), np.nanmax(mae_array[valid_mae])
        else:
            mae_min, mae_max = 0, 1
        
        im2 = axes[0, 1].imshow(mae_array, cmap='Reds_r', aspect='auto', vmin=mae_min, vmax=mae_max)
        axes[0, 1].set_title('Mean Absolute Error')
        axes[0, 1].set_xticks(range(len(horizons)))
        axes[0, 1].set_xticklabels([f'{h}m' for h in horizons])
        axes[0, 1].set_yticks(range(len(tickers)))
        axes[0, 1].set_yticklabels(tickers)
        axes[0, 1].set_ylabel('Ticker')
        axes[0, 1].set_xlabel('Horizon')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # Correlation Heatmap
        im3 = axes[1, 0].imshow(np.array(corr_matrix), cmap='RdYlBu', aspect='auto', vmin=-1, vmax=1)
        axes[1, 0].set_title('Prediction-Actual Correlation')
        axes[1, 0].set_xticks(range(len(horizons)))
        axes[1, 0].set_xticklabels([f'{h}m' for h in horizons])
        axes[1, 0].set_yticks(range(len(tickers)))
        axes[1, 0].set_yticklabels(tickers)
        axes[1, 0].set_ylabel('Ticker')
        axes[1, 0].set_xlabel('Horizon')
        plt.colorbar(im3, ax=axes[1, 0])
        
        # Success Rate Heatmap
        success_matrix = []
        for ticker in tickers:
            ticker_data = predictions_df[predictions_df['ticker'] == ticker]
            if len(ticker_data) > 0:
                success_rate = ticker_data['format_valid'].mean()
                success_matrix.append([success_rate] * len(horizons))
            else:
                success_matrix.append([0] * len(horizons))
        
        im4 = axes[1, 1].imshow(np.array(success_matrix), cmap='Blues', aspect='auto', vmin=0, vmax=1)
        axes[1, 1].set_title('Format Success Rate')
        axes[1, 1].set_xticks(range(len(horizons)))
        axes[1, 1].set_xticklabels([f'{h}m' for h in horizons])
        axes[1, 1].set_yticks(range(len(tickers)))
        axes[1, 1].set_yticklabels(tickers)
        axes[1, 1].set_ylabel('Ticker')
        axes[1, 1].set_xlabel('Horizon')
        plt.colorbar(im4, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'multi_metric_heatmaps.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Performance heatmaps created")
        
    except Exception as e:
        print(f"❌ Error creating performance heatmaps: {e}")


def create_interactive_charts(data: Dict[str, Any]) -> None:
    """
    Create interactive Plotly charts for dynamic analysis.
    """
    print("\n🎭 Creating interactive charts...")
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # Interactive prediction vs actual analysis
        if 'predictions' in data and not data['predictions'].empty:
            predictions_df = data['predictions']
            valid_data = predictions_df[
                (predictions_df['format_valid'] == True) &
                (predictions_df['y_5m'].notna()) &
                (predictions_df['realized_return_5m'].notna())
            ]
            
            if len(valid_data) > 0:
                # Create interactive scatter plot
                fig = px.scatter(
                    valid_data,
                    x='y_5m',
                    y='realized_return_5m',
                    color='ticker',
                    size='ticker',
                    hover_data=['timestamp', 'ticker'],
                    title='Interactive Prediction vs Actual Analysis (5-minute horizon)',
                    labels={
                        'y_5m': 'Predicted Returns (5m)',
                        'realized_return_5m': 'Actual Returns (5m)',
                        'ticker': 'Ticker'
                    }
                )
                
                # Add perfect prediction line
                min_val = min(valid_data['y_5m'].min(), valid_data['realized_return_5m'].min())
                max_val = max(valid_data['y_5m'].max(), valid_data['realized_return_5m'].max())
                
                fig.add_trace(go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(color='red', dash='dash'),
                    showlegend=True
                ))
                
                fig.update_layout(
                    width=900,
                    height=600,
                    title_x=0.5
                )
                
                html_path = vis_dir / 'interactive_prediction_analysis.html'
                plot_html(fig, filename=str(html_path), auto_open=False)
        
        # Interactive metrics dashboard
        if 'forecast_metrics' in data:
            metrics_data = data['forecast_metrics']
            
            # Extract data for visualization
            horizons = []
            accuracies = []
            maes = []
            correlations = []
            
            for horizon_str, metrics in metrics_data.items():
                if isinstance(metrics, dict) and 'directional_accuracy' in metrics:
                    horizons.append(horizon_str)
                    accuracies.append(metrics.get('directional_accuracy', 0))
                    maes.append(metrics.get('mae', 0))
                    correlations.append(metrics.get('spearman_corr', 0))
            
            if horizons:
                # Create multi-metric bar chart
                fig = make_subplots(
                    rows=1, cols=3,
                    subplot_titles=('Directional Accuracy', 'Mean Absolute Error', 'Correlation'),
                    specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
                )
                
                fig.add_trace(
                    go.Bar(x=horizons, y=accuracies, name='Accuracy', marker_color='lightblue'),
                    row=1, col=1
                )
                
                fig.add_trace(
                    go.Bar(x=horizons, y=maes, name='MAE', marker_color='lightcoral'),
                    row=1, col=2
                )
                
                fig.add_trace(
                    go.Bar(x=horizons, y=correlations, name='Correlation', marker_color='lightgreen'),
                    row=1, col=3
                )
                
                fig.update_layout(
                    title_text="Interactive Forecast Metrics Dashboard",
                    showlegend=True,
                    width=1200,
                    height=500
                )
                
                html_path = vis_dir / 'interactive_metrics_dashboard.html'
                plot_html(fig, filename=str(html_path), auto_open=False)
        
        # Create interactive equity curve if available
        if 'equity_curve' in data and not data['equity_curve'].empty:
            equity_df = data['equity_curve']
            
            fig = go.Figure()
            
            horizons = [5, 15, 30, 60]
            colors = ['blue', 'green', 'orange', 'red']
            
            for horizon, color in zip(horizons, colors):
                if f'return_{horizon}m' in equity_df.columns:
                    returns = equity_df[f'return_{horizon}m'].dropna()
                    if len(returns) > 0:
                        cumulative = (1 + returns).cumprod()
                        fig.add_trace(go.Scatter(
                            x=list(range(len(cumulative))),
                            y=cumulative.values,
                            mode='lines',
                            name=f'{horizon}m horizon',
                            line=dict(color=color, width=2)
                        ))
            
            fig.update_layout(
                title='Interactive Multi-Horizon Equity Curves',
                xaxis_title='Time Period',
                yaxis_title='Cumulative Return',
                width=1000,
                height=600,
                hovermode='x unified'
            )
            
            html_path = vis_dir / 'interactive_equity_curves.html'
            plot_html(fig, filename=str(html_path), auto_open=False)
        
        print("✅ Interactive charts created")
        
    except Exception as e:
        print(f"❌ Error creating interactive charts: {e}")


def create_statistical_analysis_plots(data: Dict[str, Any]) -> None:
    """
    Create statistical analysis plots for performance distribution.
    """
    print("\n📊 Creating statistical analysis plots...")
    
    if 'predictions' not in data or data['predictions'].empty:
        print("⚠️ Predictions data not available")
        return
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        predictions_df = data['predictions']
        horizons = [5, 15, 30, 60]
        
        # Create distribution analysis
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Statistical Analysis of Prediction Distributions', fontsize=16, fontweight='bold')
        
        for i, horizon in enumerate(horizons):
            pred_col = f'y_{horizon}m'
            actual_col = f'realized_return_{horizon}m'
            
            if pred_col in predictions_df.columns and actual_col in predictions_df.columns:
                row = i // 2
                col = i % 2
                
                valid_data = predictions_df[
                    (predictions_df[pred_col].notna()) &
                    (predictions_df[actual_col].notna()) &
                    (predictions_df['format_valid'] == True)
                ]
                
                if len(valid_data) > 0:
                    pred_vals = valid_data[pred_col].values
                    actual_vals = valid_data[actual_col].values
                    
                    # Create kernel density plots
                    axes[row, col].hist(pred_vals, bins=50, alpha=0.7, label='Predicted', density=True, color='blue')
                    axes[row, col].hist(actual_vals, bins=50, alpha=0.7, label='Actual', density=True, color='red')
                    
                    # Add statistics
                    pred_mean = np.mean(pred_vals)
                    pred_std = np.std(pred_vals)
                    actual_mean = np.mean(actual_vals)
                    actual_std = np.std(actual_vals)
                    
                    stats_text = f'{horizon}m Distribution\\n'
                    stats_text += f'Pred: μ={pred_mean:.2f}, σ={pred_std:.2f}\\n'
                    stats_text += f'Actual: μ={actual_mean:.2f}, σ={actual_std:.2f}'
                    
                    axes[row, col].text(0.05, 0.95, stats_text,
                                      transform=axes[row, col].transAxes,
                                      verticalalignment='top',
                                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    
                    axes[row, col].set_title(f'{horizon}-Minute Distribution')
                    axes[row, col].set_xlabel('Returns (bps)')
                    axes[row, col].set_ylabel('Density')
                    axes[row, col].legend()
                    axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'statistical_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create correlation analysis
        correlation_data = []
        correlation_horizons = []
        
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
                    correlation = valid_data[pred_col].corr(valid_data[actual_col])
                    correlation_data.append(correlation if not np.isnan(correlation) else 0)
                    correlation_horizons.append(f'{horizon}m')
        
        if correlation_data:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            colors = ['green' if c > 0.1 else 'orange' if c > 0 else 'red' for c in correlation_data]
            bars = ax.bar(correlation_horizons, correlation_data, color=colors, alpha=0.7)
            
            ax.set_title('Prediction-Actual Correlation by Horizon')
            ax.set_ylabel('Correlation Coefficient')
            ax.set_xlabel('Horizon')
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, val in zip(bars, correlation_data):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(vis_dir / 'correlation_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("✅ Statistical analysis plots created")
        
    except Exception as e:
        print(f"❌ Error creating statistical analysis plots: {e}")


def save_visualization_metadata(data: Dict[str, Any]) -> None:
    """
    Save metadata for all generated visualizations.
    """
    print("\n💾 Saving visualization metadata...")
    
    try:
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # Create visualization index
        visualizations_list = [
            'multi_horizon_equity_curves.png',
            'combined_multi_horizon_performance.png',
            'interactive_prediction_analysis.html',
            'interactive_metrics_dashboard.html',
            'interactive_equity_curves.html',
            'multi_metric_heatmaps.png',
            'statistical_distribution_analysis.png',
            'correlation_analysis.png'
        ]
        
        # Add horizon-specific files
        for horizon in [5, 15, 30, 60]:
            visualizations_list.extend([
                f'prediction_analysis_{horizon}m.png',
                f'calibration_{horizon}m.png'
            ])
        
        metadata = {
            'generation_timestamp': pd.Timestamp.now().isoformat(),
            'visualization_count': len(visualizations_list),
            'available_horizons': [5, 15, 30, 60],
            'visualization_types': [
                'equity_curves',
                'prediction_analysis',
                'calibration_analysis',
                'performance_heatmaps',
                'statistical_analysis',
                'interactive_dashboards'
            ],
            'files_generated': visualizations_list
        }
        
        metadata_path = vis_dir / 'visualization_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create visualization README
        readme_content = """
# Advanced Visualization Suite

## Overview
This directory contains comprehensive visualizations for model performance analysis,
including multi-horizon equity curves, prediction quality assessment, calibration analysis,
performance heatmaps, and interactive dashboards.

## File Organization

### Core Visualizations
- `multi_horizon_equity_curves.png` - Individual equity curves for each horizon
- `combined_multi_horizon_performance.png` - Combined performance comparison
- `multi_metric_heatmaps.png` - Cross-horizon and ticker performance analysis

### Prediction Analysis
- `prediction_analysis_*.png` - Prediction vs actual scatter plots by horizon
- `calibration_*.png` - Calibration curves by horizon
- `statistical_distribution_analysis.png` - Distribution comparisons

### Interactive Dashboards
- `interactive_prediction_analysis.html` - Interactive prediction vs actual
- `interactive_metrics_dashboard.html` - Metrics dashboard
- `interactive_equity_curves.html` - Interactive equity curves

### Statistical Analysis
- `correlation_analysis.png` - Prediction-actual correlations by horizon
- `statistical_distribution_analysis.png` - Return distribution analysis

## Usage Notes
- Interactive HTML files can be opened in web browsers for detailed analysis
- PNG files are optimized for report inclusion
- All visualizations are generated with high resolution (300 DPI)

## Technical Implementation
Generated using Python visualization libraries including Matplotlib, Seaborn, and Plotly
for maximum compatibility and professional presentation quality.
"""

        readme_path = vis_dir / 'README.md'
        with open(readme_path, 'w') as f:
            f.write(readme_content)
        
        print("✅ Visualization metadata saved")
        
    except Exception as e:
        print(f"❌ Error saving visualization metadata: {e}")


def main() -> bool:
    """
    Main execution function for advanced visualization generation.
    
    Returns:
        bool: True if successful, False otherwise
    """
    print("🎨 ADVANCED VISUALIZATION GENERATION")
    print("=" * 45)
    
    try:
        # Load all data sources
        print("\n[1/7] Loading data sources...")
        data = load_all_data_sources()
        if not data:
            print("❌ Data loading failed")
            return False
        
        # Create multi-horizon equity curves
        print("\n[2/7] Creating multi-horizon equity curves...")
        create_multi_horizon_equity_curves(data)
        
        # Create prediction vs actual analysis
        print("\n[3/7] Creating prediction vs actual analysis...")
        create_prediction_vs_actual_analysis(data)
        
        # Create calibration analysis
        print("\n[4/7] Creating calibration analysis...")
        create_calibration_analysis(data)
        
        # Create performance heatmaps
        print("\n[5/7] Creating performance heatmaps...")
        create_performance_heatmaps(data)
        
        # Create interactive charts
        print("\n[6/7] Creating interactive charts...")
        create_interactive_charts(data)
        
        # Create statistical analysis
        print("\n[7/7] Creating statistical analysis and saving metadata...")
        create_statistical_analysis_plots(data)
        save_visualization_metadata(data)
        
        print("\n🎉 ADVANCED VISUALIZATION GENERATION COMPLETED!")
        print("📊 Visualization files located at: eval_harness/outputs/report/visualizations/")
        return True
        
    except Exception as e:
        print(f"❌ Error in advanced visualization generation: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
