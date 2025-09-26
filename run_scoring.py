#!/usr/bin/env python3
"""
Comprehensive Scoring Execution Script

This script executes the forecast scoring pipeline using the evaluation harness CLI.
It computes comprehensive forecast quality metrics including directional accuracy,
error metrics, hit rates, and correlation analysis.

References:
- eval_harness/src/cli.py
- eval_harness/src/metrics.py
"""

import os
import sys
import json
import subprocess
import pandas as pd
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('scoring.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ScoringExecutor:
    """Executes comprehensive forecast scoring pipeline"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.eval_harness_dir = self.base_dir / "eval_harness"
        self.outputs_dir = self.eval_harness_dir / "outputs"
        self.predictions_file = self.outputs_dir / "predictions.parquet"
        self.metrics_file = self.outputs_dir / "metrics.json"
        
    def validate_prerequisites(self):
        """Validate that prerequisites are met for scoring"""
        logger.info("Validating prerequisites for scoring...")
        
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
        
        # Ensure outputs directory exists
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("✓ Prerequisites validated successfully")
        return True
    
    def execute_scoring_pipeline(self):
        """Execute the scoring pipeline using CLI"""
        logger.info("Executing forecast scoring pipeline...")
        
        # Change to evaluation harness directory
        original_cwd = os.getcwd()
        os.chdir(self.eval_harness_dir)
        
        try:
            # Run the scoring command - simplified to only supported options
            cmd = [sys.executable, "src/cli.py", "score"]
            
            logger.info(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info("✓ Scoring pipeline executed successfully")
            logger.info(f"STDOUT: {result.stdout}")
            
            if result.stderr:
                logger.warning(f"STDERR: {result.stderr}")
                
        except subprocess.CalledProcessError as e:
            logger.error(f"Scoring pipeline failed: {e}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            raise
        finally:
            os.chdir(original_cwd)
    
    def validate_scoring_results(self):
        """Validate that scoring results are properly computed"""
        logger.info("Validating scoring results...")
        
        if not self.metrics_file.exists():
            raise FileNotFoundError(f"Metrics file not created: {self.metrics_file}")
        
        # Load and validate metrics
        with open(self.metrics_file, 'r') as f:
            metrics = json.load(f)
        
        # Transform actual metrics format into aggregated views
        horizons = list(metrics.keys())
        
        if metrics:  # If metrics exist, transform the structure
            agg = {
                'directional_accuracy': {h: metrics[h]['directional_accuracy'] for h in horizons},
                'mae': {h: metrics[h]['mae'] for h in horizons},
                'rmse': {h: metrics[h]['rmse'] for h in horizons},
                'mape': {h: metrics[h].get('mape') for h in horizons},
                'success_rates': {h: metrics[h].get('format_success_rate') for h in horizons},
                'hit_rates': {h: {
                    '0_10bps': metrics[h].get('hit_rate_0_10bps'),
                    '10_30bps': metrics[h].get('hit_rate_10_30bps'),
                    '30bps_plus': metrics[h].get('hit_rate_30bps_plus')
                } for h in horizons},
                'correlations': {h: {
                    'spearman': metrics[h].get('spearman_corr'),
                    'pearson': metrics[h].get('pearson_corr')
                } for h in horizons}
            }
        else:
            agg = {}
        
        logger.info("✓ Scoring results validated successfully")
        return agg
    
    def analyze_forecast_quality(self, metrics):
        """Analyze forecast quality and provide insights"""
        logger.info("Analyzing forecast quality...")
        
        import numpy as np
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'summary': {},
            'horizon_analysis': {},
            'magnitude_analysis': {},
            'correlation_analysis': {},
            'insights': []
        }
        
        # Overall performance summary
        analysis['summary'] = {
            'directional_accuracy': metrics.get('directional_accuracy', {}),
            'mae': metrics.get('mae', {}),
            'rmse': metrics.get('rmse', {}),
            'mape': metrics.get('mape', {})
        }
        
        # Horizon-specific analysis
        horizons = ['5m', '15m', '30m', '60m']
        for horizon in horizons:
            if horizon in metrics.get('directional_accuracy', {}):
                analysis['horizon_analysis'][horizon] = {
                    'directional_accuracy': metrics['directional_accuracy'][horizon],
                    'mae': metrics['mae'].get(horizon, 'N/A'),
                    'rmse': metrics['rmse'].get(horizon, 'N/A'),
                    'mape': metrics['mape'].get(horizon, 'N/A')
                }
        
        # Hit rate analysis by magnitude
        hit_rates = metrics.get('hit_rates', {})
        if hit_rates:
            analysis['magnitude_analysis'] = hit_rates
        
        # Correlation analysis
        correlations = metrics.get('correlations', {})
        if correlations:
            analysis['correlation_analysis'] = correlations
        
        # Generate insights
        insights = []
        
        # Best performing horizon
        da_values = metrics.get('directional_accuracy', {})
        if da_values:
            valid_items = [(k, v) for k, v in da_values.items() if isinstance(v, (int, float))]
            if valid_items:
                best_horizon = max(valid_items, key=lambda x: x[1])
                insights.append(f"Best performing horizon: {best_horizon[0]} ({best_horizon[1]:.3f} accuracy)")
        
        # Error analysis with numeric-only averages
        mae_dict = metrics.get('mae', {})
        if mae_dict:
            vals = [v for v in mae_dict.values() if isinstance(v, (int, float)) and np.isfinite(v)]
            avg_mae = float(np.mean(vals)) if vals else float('nan')
            insights.append(f"Average MAE: {avg_mae:.4f}")
        
        # Hit rate insights
        if hit_rates:
            insights.append("Hit rate analysis available by magnitude buckets")
        
        analysis['insights'] = insights
        
        # Save analysis
        analysis_file = self.outputs_dir / "scoring_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        logger.info("✓ Forecast quality analysis completed")
        return analysis
    
    def report_key_insights(self, analysis):
        """Report key insights from scoring analysis"""
        logger.info("=" * 60)
        logger.info("FORECAST QUALITY ANALYSIS SUMMARY")
        logger.info("=" * 60)
        
        # Summary statistics
        logger.info("\n📊 OVERALL PERFORMANCE:")
        summary = analysis['summary']
        for metric, values in summary.items():
            if isinstance(values, dict):
                logger.info(f"  {metric.upper()}:")
                for horizon, value in values.items():
                    logger.info(f"    {horizon}: {value}")
            else:
                logger.info(f"  {metric.upper()}: {values}")
        
        # Horizon analysis
        logger.info("\n🎯 HORIZON PERFORMANCE:")
        for horizon, data in analysis['horizon_analysis'].items():
            logger.info(f"  {horizon}:")
            for metric, value in data.items():
                logger.info(f"    {metric}: {value}")
        
        # Key insights
        logger.info("\n💡 KEY INSIGHTS:")
        for insight in analysis['insights']:
            logger.info(f"  • {insight}")
        
        # File locations
        logger.info(f"\n📁 OUTPUT FILES:")
        logger.info(f"  Metrics: {self.metrics_file}")
        logger.info(f"  Analysis: {self.outputs_dir / 'scoring_analysis.json'}")
        
        logger.info("=" * 60)
    
    def run(self):
        """Execute the complete scoring pipeline"""
        try:
            logger.info("Starting comprehensive scoring pipeline...")
            
            # Validate prerequisites
            self.validate_prerequisites()
            
            # Execute scoring
            self.execute_scoring_pipeline()
            
            # Validate results
            metrics = self.validate_scoring_results()
            
            # Analyze forecast quality
            analysis = self.analyze_forecast_quality(metrics)
            
            # Report insights
            self.report_key_insights(analysis)
            
            logger.info("✓ Scoring pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Scoring pipeline failed: {e}")
            raise

def main():
    """Main execution function"""
    executor = ScoringExecutor()
    success = executor.run()
    
    if success:
        print("\n🎉 Scoring pipeline completed successfully!")
        print("Check the outputs directory for detailed results.")
        sys.exit(0)
    else:
        print("\n❌ Scoring pipeline failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
