#!/usr/bin/env python3
"""
Master Orchestration Script for Scoring and Backtesting Pipeline

This script orchestrates the complete scoring and backtesting workflow by executing
the scoring pipeline, multi-horizon backtesting, and results validation in sequence.
It provides comprehensive error handling, progress tracking, and results summary.

References:
- run_scoring.py
- run_backtesting.py
- validate_results.py
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime
import logging
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('scoring_backtesting_pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ScoringBacktestingPipeline:
    """Master orchestration class for scoring and backtesting pipeline"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.start_time = None
        self.pipeline_status = {
            'scoring': {'status': 'pending', 'start_time': None, 'end_time': None, 'duration': None},
            'backtesting': {'status': 'pending', 'start_time': None, 'end_time': None, 'duration': None},
            'validation': {'status': 'pending', 'start_time': None, 'end_time': None, 'duration': None}
        }
        self.results_summary = {}
        
    def validate_prerequisites(self):
        """Validate prerequisites for the entire pipeline"""
        logger.info("Validating pipeline prerequisites...")
        
        # Check if required scripts exist
        required_scripts = [
            'run_scoring.py',
            'run_backtesting.py', 
            'validate_results.py'
        ]
        
        for script in required_scripts:
            script_path = self.base_dir / script
            if not script_path.exists():
                raise FileNotFoundError(f"Required script not found: {script_path}")
        
        # Check if evaluation harness exists
        eval_harness_dir = self.base_dir / "eval_harness"
        if not eval_harness_dir.exists():
            raise FileNotFoundError(f"Evaluation harness directory not found: {eval_harness_dir}")
        
        # Check if predictions exist (from previous pipeline phase)
        predictions_file = eval_harness_dir / "outputs" / "predictions.parquet"
        if not predictions_file.exists():
            raise FileNotFoundError(
                f"Predictions file not found: {predictions_file}\n"
                "Please run the prediction pipeline first."
            )
        
        logger.info("✓ Prerequisites validated successfully")
        return True
    
    def execute_scoring_phase(self):
        """Execute the scoring phase"""
        logger.info("=" * 60)
        logger.info("EXECUTING SCORING PHASE")
        logger.info("=" * 60)
        
        self.pipeline_status['scoring']['status'] = 'running'
        self.pipeline_status['scoring']['start_time'] = datetime.now()
        
        try:
            # Run scoring script
            scoring_script = self.base_dir / "run_scoring.py"
            result = subprocess.run(
                [sys.executable, str(scoring_script)],
                capture_output=True,
                text=True,
                check=True
            )
            
            self.pipeline_status['scoring']['status'] = 'completed'
            self.pipeline_status['scoring']['end_time'] = datetime.now()
            self.pipeline_status['scoring']['duration'] = (
                self.pipeline_status['scoring']['end_time'] - 
                self.pipeline_status['scoring']['start_time']
            ).total_seconds()
            
            logger.info("✓ Scoring phase completed successfully")
            logger.info(f"Duration: {self.pipeline_status['scoring']['duration']:.1f} seconds")
            
            return True
            
        except subprocess.CalledProcessError as e:
            self.pipeline_status['scoring']['status'] = 'failed'
            self.pipeline_status['scoring']['end_time'] = datetime.now()
            self.pipeline_status['scoring']['duration'] = (
                self.pipeline_status['scoring']['end_time'] - 
                self.pipeline_status['scoring']['start_time']
            ).total_seconds()
            
            logger.error(f"Scoring phase failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
    
    def execute_backtesting_phase(self):
        """Execute the backtesting phase"""
        logger.info("=" * 60)
        logger.info("EXECUTING BACKTESTING PHASE")
        logger.info("=" * 60)
        
        self.pipeline_status['backtesting']['status'] = 'running'
        self.pipeline_status['backtesting']['start_time'] = datetime.now()
        
        try:
            # Run backtesting script
            backtesting_script = self.base_dir / "run_backtesting.py"
            result = subprocess.run(
                [sys.executable, str(backtesting_script)],
                capture_output=True,
                text=True,
                check=True
            )
            
            self.pipeline_status['backtesting']['status'] = 'completed'
            self.pipeline_status['backtesting']['end_time'] = datetime.now()
            self.pipeline_status['backtesting']['duration'] = (
                self.pipeline_status['backtesting']['end_time'] - 
                self.pipeline_status['backtesting']['start_time']
            ).total_seconds()
            
            logger.info("✓ Backtesting phase completed successfully")
            logger.info(f"Duration: {self.pipeline_status['backtesting']['duration']:.1f} seconds")
            
            return True
            
        except subprocess.CalledProcessError as e:
            self.pipeline_status['backtesting']['status'] = 'failed'
            self.pipeline_status['backtesting']['end_time'] = datetime.now()
            self.pipeline_status['backtesting']['duration'] = (
                self.pipeline_status['backtesting']['end_time'] - 
                self.pipeline_status['backtesting']['start_time']
            ).total_seconds()
            
            logger.error(f"Backtesting phase failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
    
    def execute_validation_phase(self):
        """Execute the validation phase"""
        logger.info("=" * 60)
        logger.info("EXECUTING VALIDATION PHASE")
        logger.info("=" * 60)
        
        self.pipeline_status['validation']['status'] = 'running'
        self.pipeline_status['validation']['start_time'] = datetime.now()
        
        try:
            # Run validation script
            validation_script = self.base_dir / "validate_results.py"
            result = subprocess.run(
                [sys.executable, str(validation_script)],
                capture_output=True,
                text=True,
                check=True
            )
            
            self.pipeline_status['validation']['status'] = 'completed'
            self.pipeline_status['validation']['end_time'] = datetime.now()
            self.pipeline_status['validation']['duration'] = (
                self.pipeline_status['validation']['end_time'] - 
                self.pipeline_status['validation']['start_time']
            ).total_seconds()
            
            logger.info("✓ Validation phase completed successfully")
            logger.info(f"Duration: {self.pipeline_status['validation']['duration']:.1f} seconds")
            
            return True
            
        except subprocess.CalledProcessError as e:
            self.pipeline_status['validation']['status'] = 'failed'
            self.pipeline_status['validation']['end_time'] = datetime.now()
            self.pipeline_status['validation']['duration'] = (
                self.pipeline_status['validation']['end_time'] - 
                self.pipeline_status['validation']['start_time']
            ).total_seconds()
            
            logger.error(f"Validation phase failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
    
    def collect_results_summary(self):
        """Collect and summarize results from all phases"""
        logger.info("Collecting results summary...")
        
        self.results_summary = {
            'timestamp': datetime.now().isoformat(),
            'pipeline_status': self.pipeline_status,
            'total_duration': None,
            'forecast_quality': {},
            'trading_performance': {},
            'validation_results': {},
            'key_insights': [],
            'file_locations': {}
        }
        
        # Calculate total duration
        if self.start_time:
            end_time = datetime.now()
            self.results_summary['total_duration'] = (end_time - self.start_time).total_seconds()
        
        # Load forecast quality results
        eval_harness_dir = self.base_dir / "eval_harness"
        outputs_dir = eval_harness_dir / "outputs"
        
        # Forecast quality metrics
        metrics_file = outputs_dir / "metrics.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                self.results_summary['forecast_quality'] = json.load(f)
        
        # Trading performance metrics
        backtest_metrics_file = outputs_dir / "backtest_metrics.json"
        if backtest_metrics_file.exists():
            with open(backtest_metrics_file, 'r') as f:
                self.results_summary['trading_performance'] = json.load(f)
        
        # Validation results
        validation_summary_file = outputs_dir / "validation_summary.json"
        if validation_summary_file.exists():
            with open(validation_summary_file, 'r') as f:
                self.results_summary['validation_results'] = json.load(f)
        
        # File locations - check if files exist for accurate reporting
        trades_file = outputs_dir / "trades.parquet"
        equity_file = outputs_dir / "equity_curve.parquet"
        
        # Check if per-horizon files exist instead
        per_horizon_trades = any((outputs_dir / f"trades_{horizon}m.parquet").exists() for horizon in ['5', '15', '30', '60'])
        per_horizon_equity = any((outputs_dir / f"equity_curve_{horizon}m.parquet").exists() for horizon in ['5', '15', '30', '60'])
        
        self.results_summary['file_locations'] = {
            'forecast_metrics': str(metrics_file),
            'trading_metrics': str(backtest_metrics_file),
            'validation_summary': str(validation_summary_file),
            'scoring_analysis': str(outputs_dir / "scoring_analysis.json"),
            'trades_data': str(trades_file) if not per_horizon_trades else str(outputs_dir / "trades_*m.parquet"),
            'equity_curve': str(equity_file) if not per_horizon_equity else str(outputs_dir / "equity_curve_*m.parquet")
        }
        
        # Generate key insights
        self.results_summary['key_insights'] = self.generate_key_insights()
        
        logger.info("✓ Results summary collected")
        return self.results_summary
    
    def generate_key_insights(self):
        """Generate key insights from the pipeline results"""
        insights = []
        
        # Pipeline completion insights
        completed_phases = [phase for phase, status in self.pipeline_status.items() 
                           if status['status'] == 'completed']
        insights.append(f"Successfully completed {len(completed_phases)}/3 pipeline phases")
        
        # Forecast quality insights
        forecast_quality = self.results_summary.get('forecast_quality', {})
        if forecast_quality.get('directional_accuracy'):
            da = forecast_quality['directional_accuracy']
            # Handle both original CLI format and normalized format
            if isinstance(da, dict):
                valid_values = [v for v in da.values() if isinstance(v, (int, float))]
                avg_da = sum(valid_values) / len(valid_values) if valid_values else 0
                insights.append(f"Average directional accuracy: {avg_da:.1%}")
        # Check for normalized format too  
        elif isinstance(forecast_quality, dict) and any(key.startswith('5m') or key.startswith('15m') or key.startswith('30m') or key.startswith('60m') for key in forecast_quality.keys()):
            # Raw CLI output format - extract directional accuracy 
            dacc_vals = []
            for key, data in forecast_quality.items():
                if isinstance(data, dict) and 'directional_accuracy' in data:
                    dacc_vals.append(data['directional_accuracy'])
            if dacc_vals:
                avg_da = sum(dacc_vals) / len(dacc_vals)
                insights.append(f"Average directional accuracy: {avg_da:.1%}")
        
        # Trading performance insights
        trading_performance = self.results_summary.get('trading_performance', {})
        if trading_performance.get('overall_metrics'):
            overall = trading_performance['overall_metrics']
            insights.append(f"Total trades: {overall.get('total_trades', 0)}")
            insights.append(f"Weighted Sharpe ratio: {overall.get('weighted_sharpe', 0):.3f}")
        
        # Validation insights
        validation_results = self.results_summary.get('validation_results', {})
        if validation_results.get('pipeline_status'):
            insights.append(f"Pipeline status: {validation_results['pipeline_status']}")
        
        return insights
    
    def report_pipeline_summary(self):
        """Report comprehensive pipeline summary"""
        logger.info("=" * 80)
        logger.info("SCORING AND BACKTESTING PIPELINE SUMMARY")
        logger.info("=" * 80)
        
        # Pipeline overview
        logger.info(f"\n📋 PIPELINE OVERVIEW:")
        logger.info(f"  Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"  End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"  Total Duration: {self.results_summary.get('total_duration', 0):.1f} seconds")
        
        # Phase status
        logger.info(f"\n🔄 PHASE STATUS:")
        for phase, status in self.pipeline_status.items():
            phase_status = status['status'].upper()
            duration = status.get('duration', 0)
            logger.info(f"  {phase.title()}: {phase_status} ({duration:.1f}s)")
        
        # Key insights
        logger.info(f"\n💡 KEY INSIGHTS:")
        for insight in self.results_summary.get('key_insights', []):
            logger.info(f"  • {insight}")
        
        # Forecast quality summary
        forecast_quality = self.results_summary.get('forecast_quality', {})
        if forecast_quality:
            logger.info(f"\n📊 FORECAST QUALITY SUMMARY:")
            da = forecast_quality.get('directional_accuracy', {})
            if da:
                for horizon, accuracy in da.items():
                    logger.info(f"  {horizon}: {accuracy:.1%} directional accuracy")
        
        # Trading performance summary
        trading_performance = self.results_summary.get('trading_performance', {})
        if trading_performance:
            logger.info(f"\n💰 TRADING PERFORMANCE SUMMARY:")
            overall = trading_performance.get('overall_metrics', {})
            if overall:
                logger.info(f"  Total Trades: {overall.get('total_trades', 0)}")
                logger.info(f"  Weighted Sharpe: {overall.get('weighted_sharpe', 0):.3f}")
                
                if overall.get('best_horizon'):
                    best = overall['best_horizon']
                    logger.info(f"  Best Horizon: {best['name']} (Sharpe: {best['sharpe_ratio']:.3f})")
        
        # File locations
        logger.info(f"\n📁 OUTPUT FILES:")
        file_locations = self.results_summary.get('file_locations', {})
        for file_type, file_path in file_locations.items():
            if Path(file_path).exists():
                logger.info(f"  {file_type.replace('_', ' ').title()}: {file_path}")
        
        # Next steps
        logger.info(f"\n🚀 NEXT STEPS:")
        logger.info("  • Review detailed analysis in output files")
        logger.info("  • Examine forecast quality metrics")
        logger.info("  • Analyze trading performance results")
        logger.info("  • Consider model improvements based on insights")
        
        logger.info("=" * 80)
    
    def save_pipeline_report(self):
        """Save comprehensive pipeline report"""
        report_file = self.base_dir / "pipeline_report.json"
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'pipeline_summary': self.results_summary,
            'phase_details': self.pipeline_status,
            'configuration': {
                'horizons': ['5m', '15m', '30m', '60m'],
                'thresholds': {'5m': 5, '15m': 7, '30m': 10, '60m': 12},
                'transaction_costs': {'spread': 2, 'slippage': 1, 'commission': 0}
            }
        }
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Pipeline report saved: {report_file}")
    
    def run(self):
        """Execute the complete scoring and backtesting pipeline"""
        try:
            self.start_time = datetime.now()
            logger.info("Starting comprehensive scoring and backtesting pipeline...")
            logger.info(f"Pipeline started at: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Validate prerequisites
            self.validate_prerequisites()
            
            # Execute scoring phase
            self.execute_scoring_phase()
            
            # Execute backtesting phase
            self.execute_backtesting_phase()
            
            # Execute validation phase
            self.execute_validation_phase()
            
            # Collect results summary
            self.collect_results_summary()
            
            # Report pipeline summary
            self.report_pipeline_summary()
            
            # Save pipeline report
            self.save_pipeline_report()
            
            logger.info("🎉 Scoring and backtesting pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            logger.error("Pipeline execution terminated due to error")
            
            # Report partial results if available
            if self.results_summary:
                logger.info("Reporting partial results...")
                self.report_pipeline_summary()
            
            raise

def main():
    """Main execution function"""
    pipeline = ScoringBacktestingPipeline()
    success = pipeline.run()
    
    if success:
        print("\n🎉 Complete scoring and backtesting pipeline finished successfully!")
        print("All phases completed. Check the outputs directory for detailed results.")
        sys.exit(0)
    else:
        print("\n❌ Pipeline execution failed!")
        print("Check the log files for detailed error information.")
        sys.exit(1)

if __name__ == "__main__":
    main()
