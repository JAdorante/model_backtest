#!/usr/bin/env python3
"""
Comprehensive Backtesting Execution Script

This script executes multi-horizon backtesting using the evaluation harness CLI.
It runs trading simulations for all horizons with configured thresholds and
transaction costs, generating comprehensive performance metrics.

References:
- eval_harness/src/cli.py
- eval_harness/src/backtest.py
- eval_harness/config.yaml
"""

import os
import sys
import json
import subprocess
import pandas as pd
import shutil
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('backtesting.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class BacktestingExecutor:
    """Executes comprehensive multi-horizon backtesting pipeline"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.eval_harness_dir = self.base_dir / "eval_harness"
        self.outputs_dir = self.eval_harness_dir / "outputs"
        self.predictions_file = self.outputs_dir / "predictions.parquet"
        self.config_file = self.eval_harness_dir / "config.yaml"
        
        # Horizon configurations (thresholds in bps)
        self.horizon_configs = {
            '5': {'threshold': 5, 'name': '5-minute'},
            '15': {'threshold': 7, 'name': '15-minute'},
            '30': {'threshold': 10, 'name': '30-minute'},
            '60': {'threshold': 12, 'name': '60-minute'}
        }
        
        # Transaction costs (from config.yaml)
        self.transaction_costs = {
            'spread': 2,  # bps
            'slippage': 1,  # bps
            'commission': 0  # bps
        }
        
        # Output files
        self.trades_file = self.outputs_dir / "trades.parquet"
        self.equity_curve_file = self.outputs_dir / "equity_curve.parquet"
        self.backtest_metrics_file = self.outputs_dir / "backtest_metrics.json"
        
    def validate_prerequisites(self):
        """Validate that prerequisites are met for backtesting"""
        logger.info("Validating prerequisites for backtesting...")
        
        # Check if predictions file exists
        if not self.predictions_file.exists():
            raise FileNotFoundError(
                f"Predictions file not found: {self.predictions_file}\n"
                "Please run the prediction pipeline first."
            )
        
        # Check if evaluation harness is properly set up
        cli_path = self.eval_harness_dir / "src" / "cli.py"
        if not cli_path.exists():
            raise FileNotFoundError(
                f"Evaluation harness CLI not found: {cli_path}\n"
                "Please ensure the evaluation harness is properly installed."
            )
        
        # Check if config file exists
        if not self.config_file.exists():
            raise FileNotFoundError(
                f"Config file not found: {self.config_file}\n"
                "Please ensure the evaluation harness configuration is available."
            )
        
        # Ensure outputs directory exists
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("✓ Prerequisites validated successfully")
        return True
    
    def execute_horizon_backtest(self, horizon, threshold):
        """Execute backtesting for a specific horizon"""
        logger.info(f"Executing {self.horizon_configs[horizon]['name']} backtesting (threshold: {threshold} bps)...")
        
        # Change to evaluation harness directory
        original_cwd = os.getcwd()
        os.chdir(self.eval_harness_dir)
        
        try:
            # Run the backtest command with only supported options
            cmd = [
                sys.executable, "src/cli.py", "backtest",
                "--horizon", horizon,
                "--threshold", str(threshold)
            ]
            
            logger.info(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info(f"✓ {self.horizon_configs[horizon]['name']} backtesting completed")
            logger.info(f"STDOUT: {result.stdout}")
            
            if result.stderr:
                logger.warning(f"STDERR: {result.stderr}")
            
            # Post-run renaming/copying to preserve per-horizon results
            self.preserve_horizon_outputs(horizon)
                
            return True
                
        except subprocess.CalledProcessError as e:
            logger.error(f"{self.horizon_configs[horizon]['name']} backtesting failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
        finally:
            os.chdir(original_cwd)
    
    def preserve_horizon_outputs(self, horizon):
        """Preserve per-horizon outputs by copying/renaming files"""
        logger.info(f"Preserving outputs for horizon {horizon}m...")
        
        # Define source and target files for this horizon
        source_files = {
            'trades': self.outputs_dir / "trades.parquet",
            'equity_curve': self.outputs_dir / "equity_curve.parquet", 
            'metrics': self.outputs_dir / "backtest_metrics.json"
        }
        
        target_files = {
            'trades': self.outputs_dir / f"trades_{horizon}m.parquet",
            'equity_curve': self.outputs_dir / f"equity_curve_{horizon}m.parquet",
            'metrics': self.outputs_dir / f"backtest_metrics_{horizon}m.json"
        }
        
        # Copy/move files if they exist
        for file_type, source_path in source_files.items():
            target_path = target_files[file_type]
            
            if source_path.exists():
                try:
                    shutil.copy2(source_path, target_path)
                    logger.info(f"✓ Copied {file_type} to {target_path}")
                except Exception as e:
                    logger.warning(f"Failed to copy {file_type}: {e}")
            else:
                logger.warning(f"Missing file: {source_path}")
    
    def execute_multi_horizon_backtesting(self):
        """Execute backtesting for all horizons"""
        logger.info("Executing multi-horizon backtesting...")
        
        results = {}
        
        for horizon, config in self.horizon_configs.items():
            try:
                success = self.execute_horizon_backtest(horizon, config['threshold'])
                results[horizon] = {
                    'success': success,
                    'threshold': config['threshold'],
                    'name': config['name']
                }
            except Exception as e:
                logger.error(f"Failed to execute {config['name']} backtesting: {e}")
                results[horizon] = {
                    'success': False,
                    'threshold': config['threshold'],
                    'name': config['name'],
                    'error': str(e)
                }
        
        # Check if any backtests succeeded
        successful_backtests = [h for h, r in results.items() if r['success']]
        if not successful_backtests:
            raise RuntimeError("All backtesting horizons failed")
        
        logger.info(f"✓ Multi-horizon backtesting completed ({len(successful_backtests)}/{len(self.horizon_configs)} successful)")
        return results
    
    def consolidate_backtest_results(self):
        """Consolidate results from all horizon backtests"""
        logger.info("Consolidating backtest results...")
        
        # Initialize consolidated results
        consolidated_results = {
            'timestamp': datetime.now().isoformat(),
            'horizons': {},
            'overall_metrics': {},
            'transaction_costs': self.transaction_costs,
            'configuration': self.horizon_configs
        }
        
        # Process each horizon's results
        for horizon in self.horizon_configs.keys():
            horizon_trades_file = self.outputs_dir / f"trades_{horizon}m.parquet"
            horizon_equity_file = self.outputs_dir / f"equity_curve_{horizon}m.parquet"
            horizon_metrics_file = self.outputs_dir / f"backtest_metrics_{horizon}m.json"
            
            if horizon_trades_file.exists() and horizon_equity_file.exists():
                # Load trade records
                trades_df = pd.read_parquet(horizon_trades_file)
                
                # Load equity curve
                equity_df = pd.read_parquet(horizon_equity_file)
                
                # Load metrics if available
                metrics = {}
                if horizon_metrics_file.exists():
                    with open(horizon_metrics_file, 'r') as f:
                        metrics = json.load(f)
                
                # Calculate additional metrics
                horizon_metrics = self.calculate_horizon_metrics(trades_df, equity_df, metrics)
                
                consolidated_results['horizons'][horizon] = {
                    'name': self.horizon_configs[horizon]['name'],
                    'threshold': self.horizon_configs[horizon]['threshold'],
                    'trades_count': len(trades_df),
                    'metrics': horizon_metrics,
                    'trades_file': str(horizon_trades_file),
                    'equity_file': str(horizon_equity_file)
                }
        
        # Calculate overall metrics
        consolidated_results['overall_metrics'] = self.calculate_overall_metrics(consolidated_results['horizons'])
        
        # Save consolidated results
        with open(self.backtest_metrics_file, 'w') as f:
            json.dump(consolidated_results, f, indent=2)
        
        # Optionally concatenate per-horizon trades and equity curves
        self.concatenate_horizon_outputs(consolidated_results)
        
        logger.info("✓ Backtest results consolidated successfully")
        return consolidated_results
    
    def concatenate_horizon_outputs(self, consolidated_results):
        """Concatenate per-horizon trades and equity curves with horizon column"""
        logger.info("Concatenating per-horizon outputs...")
        
        trades_dfs = []
        equity_dfs = []
        
        # Collect per-horizon data
        for horizon in consolidated_results['horizons'].keys():
            horizon_trades_file = self.outputs_dir / f"trades_{horizon}m.parquet"
            horizon_equity_file = self.outputs_dir / f"equity_curve_{horizon}m.parquet"
            
            if horizon_trades_file.exists() and horizon_equity_file.exists():
                try:
                    # Read and add horizon column
                    trades_df = pd.read_parquet(horizon_trades_file)
                    trades_df['horizon'] = f"{horizon}m"
                    trades_dfs.append(trades_df)
                    
                    equity_df = pd.read_parquet(horizon_equity_file) 
                    equity_df['horizon'] = f"{horizon}m"
                    equity_dfs.append(equity_df)
                    
                except Exception as e:
                    logger.warning(f"Failed to read horizon {horizon} files: {e}")
        
        # Concatenate if we have data
        if trades_dfs:
            combined_trades = pd.concat(trades_dfs, ignore_index=True)
            combined_trades.to_parquet(self.trades_file, index=False)
            logger.info(f"✓ Concatenated {len(trades_dfs)} horizon trades files")
        else:
            logger.warning("No per-horizon trades files found for concatenation")
        
        if equity_dfs:
            combined_equity = pd.concat(equity_dfs, ignore_index=True)
            combined_equity.to_parquet(self.equity_curve_file, index=False)
            logger.info(f"✓ Concatenated {len(equity_dfs)} horizon equity files")
        else:
            logger.warning("No per-horizon equity files found for concatenation")
    
    def calculate_horizon_metrics(self, trades_df, equity_df, existing_metrics):
        """Calculate comprehensive metrics for a horizon"""
        metrics = existing_metrics.copy()
        
        if len(trades_df) == 0:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'cagr': 0,
                'volatility': 0
            }
        
        # Basic trade statistics
        metrics['total_trades'] = len(trades_df)
        
        if 'pnl' in trades_df.columns:
            winning_trades = trades_df[trades_df['pnl'] > 0]
            losing_trades = trades_df[trades_df['pnl'] < 0]
            
            metrics['win_rate'] = len(winning_trades) / len(trades_df) if len(trades_df) > 0 else 0
            metrics['total_wins'] = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
            metrics['total_losses'] = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0
            metrics['profit_factor'] = metrics['total_wins'] / metrics['total_losses'] if metrics['total_losses'] > 0 else float('inf')
            
            metrics['avg_win'] = winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0
            metrics['avg_loss'] = losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0
        
        # Equity curve metrics
        if len(equity_df) > 0 and 'equity' in equity_df.columns:
            equity_values = equity_df['equity'].values
            returns = equity_values[1:] / equity_values[:-1] - 1
            
            if len(returns) > 0:
                metrics['cagr'] = (equity_values[-1] / equity_values[0]) ** (252 / len(returns)) - 1
                metrics['volatility'] = returns.std() * (252 ** 0.5)
                metrics['sharpe_ratio'] = metrics['cagr'] / metrics['volatility'] if metrics['volatility'] > 0 else 0
                
                # Maximum drawdown
                peak = equity_values[0]
                max_dd = 0
                for value in equity_values:
                    if value > peak:
                        peak = value
                    dd = (peak - value) / peak
                    if dd > max_dd:
                        max_dd = dd
                metrics['max_drawdown'] = max_dd
        
        return metrics
    
    def calculate_overall_metrics(self, horizon_results):
        """Calculate overall performance metrics across all horizons"""
        overall_metrics = {
            'total_horizons': len(horizon_results),
            'total_trades': 0,
            'weighted_sharpe': 0,
            'best_horizon': None,
            'worst_horizon': None
        }
        
        if not horizon_results:
            return overall_metrics
        
        # Aggregate metrics
        total_trades = 0
        horizon_performance = {}
        weights = []
        sharpe_vals = []
        
        for horizon, data in horizon_results.items():
            metrics = data['metrics']
            horizon_trades = metrics.get('total_trades', 0)
            total_trades += horizon_trades
            
            sharpe = metrics.get('sharpe_ratio', 0)
            weights.append(horizon_trades)
            sharpe_vals.append(sharpe)
            horizon_performance[horizon] = {
                'sharpe_ratio': sharpe,
                'win_rate': metrics.get('win_rate', 0),
                'profit_factor': metrics.get('profit_factor', 0),
                'total_trades': horizon_trades
            }
        
        overall_metrics['total_trades'] = total_trades
        # Apply weighting by total_trades per horizon
        import numpy as np
        weights = np.array(weights)
        sharpe_vals = np.array(sharpe_vals)
        if weights.sum() > 0:
            overall_metrics['weighted_sharpe'] = float(np.average(sharpe_vals, weights=weights))
        else:
            overall_metrics['weighted_sharpe'] = 0.0
        
        # Find best and worst performing horizons
        if horizon_performance:
            best_horizon = max(horizon_performance.items(), key=lambda x: x[1]['sharpe_ratio'])
            worst_horizon = min(horizon_performance.items(), key=lambda x: x[1]['sharpe_ratio'])
            
            overall_metrics['best_horizon'] = {
                'horizon': best_horizon[0],
                'name': self.horizon_configs[best_horizon[0]]['name'],
                'sharpe_ratio': best_horizon[1]['sharpe_ratio']
            }
            
            overall_metrics['worst_horizon'] = {
                'horizon': worst_horizon[0],
                'name': self.horizon_configs[worst_horizon[0]]['name'],
                'sharpe_ratio': worst_horizon[1]['sharpe_ratio']
            }
        
        return overall_metrics
    
    def provide_performance_analysis(self, consolidated_results):
        """Provide comprehensive performance analysis"""
        logger.info("=" * 60)
        logger.info("BACKTESTING PERFORMANCE ANALYSIS")
        logger.info("=" * 60)
        
        # Overall summary
        overall = consolidated_results['overall_metrics']
        logger.info(f"\n📊 OVERALL SUMMARY:")
        logger.info(f"  Total Horizons: {overall['total_horizons']}")
        logger.info(f"  Total Trades: {overall['total_trades']}")
        logger.info(f"  Weighted Sharpe Ratio: {overall['weighted_sharpe']:.3f}")
        
        # Best and worst horizons
        if overall['best_horizon']:
            logger.info(f"\n🏆 BEST PERFORMING HORIZON:")
            logger.info(f"  {overall['best_horizon']['name']} ({overall['best_horizon']['horizon']}m)")
            logger.info(f"  Sharpe Ratio: {overall['best_horizon']['sharpe_ratio']:.3f}")
        
        if overall['worst_horizon']:
            logger.info(f"\n⚠️  WORST PERFORMING HORIZON:")
            logger.info(f"  {overall['worst_horizon']['name']} ({overall['worst_horizon']['horizon']}m)")
            logger.info(f"  Sharpe Ratio: {overall['worst_horizon']['sharpe_ratio']:.3f}")
        
        # Horizon-by-horizon analysis
        logger.info(f"\n🎯 HORIZON-BY-HORIZON ANALYSIS:")
        for horizon, data in consolidated_results['horizons'].items():
            metrics = data['metrics']
            logger.info(f"  {data['name']} ({horizon}m, threshold: {data['threshold']} bps):")
            logger.info(f"    Trades: {metrics.get('total_trades', 0)}")
            logger.info(f"    Win Rate: {metrics.get('win_rate', 0):.1%}")
            logger.info(f"    Profit Factor: {metrics.get('profit_factor', 0):.2f}")
            logger.info(f"    Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.3f}")
            logger.info(f"    Max Drawdown: {metrics.get('max_drawdown', 0):.1%}")
            logger.info(f"    CAGR: {metrics.get('cagr', 0):.1%}")
        
        # Transaction costs
        logger.info(f"\n💰 TRANSACTION COSTS:")
        costs = consolidated_results['transaction_costs']
        logger.info(f"  Spread: {costs['spread']} bps")
        logger.info(f"  Slippage: {costs['slippage']} bps")
        logger.info(f"  Commission: {costs['commission']} bps")
        
        # File locations
        logger.info(f"\n📁 OUTPUT FILES:")
        logger.info(f"  Consolidated Metrics: {self.backtest_metrics_file}")
        logger.info(f"  Individual Horizon Files: {self.outputs_dir}")
        
        logger.info("=" * 60)
    
    def run(self):
        """Execute the complete backtesting pipeline"""
        try:
            logger.info("Starting comprehensive backtesting pipeline...")
            
            # Validate prerequisites
            self.validate_prerequisites()
            
            # Execute multi-horizon backtesting
            results = self.execute_multi_horizon_backtesting()
            
            # Consolidate results
            consolidated_results = self.consolidate_backtest_results()
            
            # Provide performance analysis
            self.provide_performance_analysis(consolidated_results)
            
            logger.info("✓ Backtesting pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Backtesting pipeline failed: {e}")
            raise

def main():
    """Main execution function"""
    executor = BacktestingExecutor()
    success = executor.run()
    
    if success:
        print("\n🎉 Backtesting pipeline completed successfully!")
        print("Check the outputs directory for detailed results.")
        sys.exit(0)
    else:
        print("\n❌ Backtesting pipeline failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
