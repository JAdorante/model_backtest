#!/usr/bin/env python3
"""
Comprehensive Results Validation and Analysis Script

This script validates all output files from the scoring and backtesting pipeline,
provides detailed analysis of forecast quality and trading performance results,
and cross-validates consistency between different metrics.

References:
- eval_harness/src/schema.py
"""

import os
import sys
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
import logging
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('validation.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ResultsValidator:
    """Validates and analyzes all scoring and backtesting results"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.eval_harness_dir = self.base_dir / "eval_harness"
        self.outputs_dir = self.eval_harness_dir / "outputs"
        
        # Expected output files
        self.expected_files = {
            'metrics': self.outputs_dir / "metrics.json",
            'backtest_metrics': self.outputs_dir / "backtest_metrics.json",
            'scoring_analysis': self.outputs_dir / "scoring_analysis.json",
            'trades': self.outputs_dir / "trades.parquet",
            'equity_curve': self.outputs_dir / "equity_curve.parquet"
        }
        
        # Horizon-specific files
        self.horizon_files = {}
        for horizon in ['5', '15', '30', '60']:
            self.horizon_files[horizon] = {
                'trades': self.outputs_dir / f"trades_{horizon}m.parquet",
                'equity': self.outputs_dir / f"equity_curve_{horizon}m.parquet",
                'metrics': self.outputs_dir / f"backtest_metrics_{horizon}m.json"
            }
    
    def validate_all_output_files(self):
        """Validate that all expected output files exist and are properly formatted"""
        logger.info("Validating all output files...")
        
        validation_results = {
            'timestamp': datetime.now().isoformat(),
            'file_validation': {},
            'data_validation': {},
            'errors': [],
            'warnings': []
        }
        
        # Check main output files - downgrade trades/equity errors to warnings if per-horizon files exist
        for file_type, file_path in self.expected_files.items():
            validation_results['file_validation'][file_type] = {
                'exists': file_path.exists(),
                'path': str(file_path),
                'size': file_path.stat().st_size if file_path.exists() else 0
            }
            
            if not file_path.exists():
                # For trades/equity files, check if per-horizon alternatives exist
                if file_type in ['trades', 'equity_curve']:
                    has_per_horizon = any(
                        (self.outputs_dir / f"trades_{horizon}m.parquet").exists() 
                        for horizon in ['5', '15', '30', '60']
                    ) if file_type == 'trades' else any(
                        (self.outputs_dir / f"equity_curve_{horizon}m.parquet").exists() 
                        for horizon in ['5', '15', '30', '60']
                    )
                    if has_per_horizon:
                        validation_results['warnings'].append(f"Missing generic {file_type} file but per-horizon alternatives exist")
                    else:
                        validation_results['errors'].append(f"Missing file: {file_type} at {file_path}")
                else:
                    validation_results['errors'].append(f"Missing file: {file_type} at {file_path}")
            elif file_path.stat().st_size == 0:
                validation_results['warnings'].append(f"Empty file: {file_type} at {file_path}")
        
        # Check horizon-specific files
        validation_results['horizon_files'] = {}
        for horizon, files in self.horizon_files.items():
            validation_results['horizon_files'][horizon] = {}
            for file_type, file_path in files.items():
                validation_results['horizon_files'][horizon][file_type] = {
                    'exists': file_path.exists(),
                    'path': str(file_path),
                    'size': file_path.stat().st_size if file_path.exists() else 0
                }
        
        # Validate file formats
        self.validate_file_formats(validation_results)
        
        logger.info("✓ File validation completed")
        return validation_results
    
    def validate_file_formats(self, validation_results):
        """Validate that files are in correct format and contain expected data"""
        logger.info("Validating file formats...")
        
        # Validate JSON files
        json_files = ['metrics', 'backtest_metrics', 'scoring_analysis']
        for file_type in json_files:
            file_path = self.expected_files[file_type]
            if file_path.exists():
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    validation_results['data_validation'][file_type] = {
                        'valid_json': True,
                        'keys': list(data.keys()) if isinstance(data, dict) else 'Not a dict'
                    }
                except json.JSONDecodeError as e:
                    validation_results['errors'].append(f"Invalid JSON in {file_type}: {e}")
                    validation_results['data_validation'][file_type] = {'valid_json': False}
        
        # Validate Parquet files
        parquet_files = ['trades', 'equity_curve']
        for file_type in parquet_files:
            file_path = self.expected_files[file_type]
            if file_path.exists():
                try:
                    df = pd.read_parquet(file_path)
                    validation_results['data_validation'][file_type] = {
                        'valid_parquet': True,
                        'rows': len(df),
                        'columns': list(df.columns)
                    }
                except Exception as e:
                    validation_results['errors'].append(f"Invalid Parquet in {file_type}: {e}")
                    validation_results['data_validation'][file_type] = {'valid_parquet': False}
        
        logger.info("✓ File format validation completed")
    
    def analyze_forecast_quality_results(self):
        """Analyze forecast quality results in detail"""
        logger.info("Analyzing forecast quality results...")
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'summary': {},
            'horizon_analysis': {},
            'magnitude_analysis': {},
            'correlation_analysis': {},
            'insights': []
        }
        
        # Load metrics
        metrics_file = self.expected_files['metrics']
        if not metrics_file.exists():
            logger.warning("Metrics file not found, skipping forecast quality analysis")
            return analysis
        
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        # Overall performance summary
        analysis['summary'] = {
            'directional_accuracy': metrics.get('directional_accuracy', {}),
            'mae': metrics.get('mae', {}),
            'rmse': metrics.get('rmse', {}),
            'mape': metrics.get('mape', {}),
            'success_rates': metrics.get('success_rates', {})
        }
        
        # Horizon-specific analysis
        horizons = ['5m', '15m', '30m', '60m']
        for horizon in horizons:
            if horizon in metrics.get('directional_accuracy', {}):
                analysis['horizon_analysis'][horizon] = {
                    'directional_accuracy': metrics['directional_accuracy'][horizon],
                    'mae': metrics['mae'].get(horizon, 'N/A'),
                    'rmse': metrics['rmse'].get(horizon, 'N/A'),
                    'mape': metrics['mape'].get(horizon, 'N/A'),
                    'success_rate': metrics.get('success_rates', {}).get(horizon, 'N/A')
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
        insights = self.generate_forecast_insights(analysis)
        analysis['insights'] = insights
        
        logger.info("✓ Forecast quality analysis completed")
        return analysis
    
    def generate_forecast_insights(self, analysis):
        """Generate insights from forecast quality analysis"""
        insights = []
        
        # Best performing horizon
        if 'directional_accuracy' in analysis['summary']:
            da = analysis['summary']['directional_accuracy']
            if da:
                best_horizon = max(da.items(), key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0)
                insights.append(f"Best directional accuracy: {best_horizon[0]} ({best_horizon[1]:.3f})")
        
        # Error analysis
        if 'mae' in analysis['summary']:
            mae = analysis['summary']['mae']
            if mae:
                avg_mae = sum(v for v in mae.values() if isinstance(v, (int, float))) / len(mae)
                insights.append(f"Average MAE: {avg_mae:.4f}")
        
        # Success rate analysis
        if 'success_rates' in analysis['summary']:
            sr = analysis['summary']['success_rates']
            if sr:
                avg_sr = sum(v for v in sr.values() if isinstance(v, (int, float))) / len(sr)
                insights.append(f"Average success rate: {avg_sr:.1%}")
        
        # Hit rate insights
        if analysis['magnitude_analysis']:
            insights.append("Hit rate analysis available by magnitude buckets")
        
        # Correlation insights
        if analysis['correlation_analysis']:
            insights.append("Correlation analysis available")
        
        return insights
    
    def analyze_trading_performance_results(self):
        """Analyze trading performance results in detail"""
        logger.info("Analyzing trading performance results...")
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'overall_summary': {},
            'horizon_performance': {},
            'risk_metrics': {},
            'trading_efficiency': {},
            'insights': []
        }
        
        # Load backtest metrics
        backtest_file = self.expected_files['backtest_metrics']
        if not backtest_file.exists():
            logger.warning("Backtest metrics file not found, skipping trading performance analysis")
            return analysis
        
        with open(backtest_file, 'r') as f:
            backtest_data = json.load(f)
        
        # Overall summary
        analysis['overall_summary'] = backtest_data.get('overall_metrics', {})
        
        # Horizon performance
        analysis['horizon_performance'] = backtest_data.get('horizons', {})
        
        # Risk metrics analysis
        risk_metrics = {}
        for horizon, data in analysis['horizon_performance'].items():
            metrics = data.get('metrics', {})
            risk_metrics[horizon] = {
                'sharpe_ratio': metrics.get('sharpe_ratio', 0),
                'max_drawdown': metrics.get('max_drawdown', 0),
                'volatility': metrics.get('volatility', 0),
                'cagr': metrics.get('cagr', 0)
            }
        analysis['risk_metrics'] = risk_metrics
        
        # Trading efficiency
        trading_efficiency = {}
        for horizon, data in analysis['horizon_performance'].items():
            metrics = data.get('metrics', {})
            trading_efficiency[horizon] = {
                'win_rate': metrics.get('win_rate', 0),
                'profit_factor': metrics.get('profit_factor', 0),
                'total_trades': metrics.get('total_trades', 0),
                'avg_win': metrics.get('avg_win', 0),
                'avg_loss': metrics.get('avg_loss', 0)
            }
        analysis['trading_efficiency'] = trading_efficiency
        
        # Generate insights
        insights = self.generate_trading_insights(analysis)
        analysis['insights'] = insights
        
        logger.info("✓ Trading performance analysis completed")
        return analysis
    
    def generate_trading_insights(self, analysis):
        """Generate insights from trading performance analysis"""
        insights = []
        
        # Best performing horizon
        overall = analysis['overall_summary']
        if overall.get('best_horizon'):
            best = overall['best_horizon']
            insights.append(f"Best trading horizon: {best['name']} (Sharpe: {best['sharpe_ratio']:.3f})")
        
        # Risk analysis
        risk_metrics = analysis['risk_metrics']
        if risk_metrics:
            avg_sharpe = np.mean([m['sharpe_ratio'] for m in risk_metrics.values()])
            max_dd = max([m['max_drawdown'] for m in risk_metrics.values()])
            insights.append(f"Average Sharpe ratio: {avg_sharpe:.3f}")
            insights.append(f"Maximum drawdown: {max_dd:.1%}")
        
        # Trading efficiency
        trading_efficiency = analysis['trading_efficiency']
        if trading_efficiency:
            total_trades = sum([m['total_trades'] for m in trading_efficiency.values()])
            avg_win_rate = np.mean([m['win_rate'] for m in trading_efficiency.values()])
            insights.append(f"Total trades across all horizons: {total_trades}")
            insights.append(f"Average win rate: {avg_win_rate:.1%}")
        
        return insights
    
    def cross_validate_results(self, forecast_analysis, trading_analysis):
        """Cross-validate consistency between forecast and trading results"""
        logger.info("Cross-validating results...")
        
        validation = {
            'timestamp': datetime.now().isoformat(),
            'consistency_checks': {},
            'warnings': [],
            'recommendations': []
        }
        
        # Check horizon consistency
        forecast_horizons = set(forecast_analysis.get('horizon_analysis', {}).keys())
        trading_horizons = set(trading_analysis.get('horizon_performance', {}).keys())
        
        validation['consistency_checks']['horizon_consistency'] = {
            'forecast_horizons': list(forecast_horizons),
            'trading_horizons': list(trading_horizons),
            'consistent': forecast_horizons == trading_horizons
        }
        
        if forecast_horizons != trading_horizons:
            validation['warnings'].append("Horizon mismatch between forecast and trading results")
        
        # Check performance correlation
        if forecast_horizons and trading_horizons:
            common_horizons = forecast_horizons.intersection(trading_horizons)
            performance_correlation = {}
            
            for horizon in common_horizons:
                forecast_da = forecast_analysis['horizon_analysis'][horizon].get('directional_accuracy', 0)
                trading_sharpe = trading_analysis['horizon_performance'][horizon].get('metrics', {}).get('sharpe_ratio', 0)
                
                performance_correlation[horizon] = {
                    'directional_accuracy': forecast_da,
                    'sharpe_ratio': trading_sharpe,
                    'correlation_expected': True  # Higher DA should correlate with higher Sharpe
                }
            
            validation['consistency_checks']['performance_correlation'] = performance_correlation
        
        # Generate recommendations
        recommendations = self.generate_recommendations(forecast_analysis, trading_analysis)
        validation['recommendations'] = recommendations
        
        logger.info("✓ Cross-validation completed")
        return validation
    
    def generate_recommendations(self, forecast_analysis, trading_analysis):
        """Generate recommendations based on analysis"""
        recommendations = []
        
        # Performance recommendations
        overall_trading = trading_analysis.get('overall_summary', {})
        if overall_trading.get('weighted_sharpe', 0) < 1.0:
            recommendations.append("Consider improving model accuracy - Sharpe ratio below 1.0")
        
        if overall_trading.get('total_trades', 0) < 100:
            recommendations.append("Low trade count - consider lowering thresholds or improving signal quality")
        
        # Risk recommendations
        risk_metrics = trading_analysis.get('risk_metrics', {})
        if risk_metrics:
            max_dd = max([m['max_drawdown'] for m in risk_metrics.values()])
            if max_dd > 0.2:
                recommendations.append("High maximum drawdown - consider risk management improvements")
        
        # Forecast quality recommendations
        forecast_summary = forecast_analysis.get('summary', {})
        da = forecast_summary.get('directional_accuracy', {})
        if da:
            avg_da = sum(v for v in da.values() if isinstance(v, (int, float))) / len(da)
            if avg_da < 0.55:
                recommendations.append("Low directional accuracy - consider model improvements")
        
        return recommendations
    
    def generate_performance_summary(self, file_validation, forecast_analysis, trading_analysis, cross_validation):
        """Generate comprehensive performance summary"""
        logger.info("Generating performance summary...")
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'pipeline_status': 'COMPLETED' if not file_validation['errors'] else 'PARTIAL',
            'key_metrics': {},
            'strengths': [],
            'weaknesses': [],
            'recommendations': cross_validation.get('recommendations', []),
            'next_steps': []
        }
        
        # Key metrics
        if forecast_analysis.get('summary'):
            da = forecast_analysis['summary'].get('directional_accuracy', {})
            if da:
                avg_da = sum(v for v in da.values() if isinstance(v, (int, float))) / len(da)
                summary['key_metrics']['avg_directional_accuracy'] = avg_da
        
        if trading_analysis.get('overall_summary'):
            overall = trading_analysis['overall_summary']
            summary['key_metrics']['weighted_sharpe_ratio'] = overall.get('weighted_sharpe', 0)
            summary['key_metrics']['total_trades'] = overall.get('total_trades', 0)
        
        # Strengths and weaknesses
        if summary['key_metrics'].get('avg_directional_accuracy', 0) > 0.6:
            summary['strengths'].append("Strong directional accuracy")
        elif summary['key_metrics'].get('avg_directional_accuracy', 0) < 0.55:
            summary['weaknesses'].append("Low directional accuracy")
        
        if summary['key_metrics'].get('weighted_sharpe_ratio', 0) > 1.5:
            summary['strengths'].append("Excellent risk-adjusted returns")
        elif summary['key_metrics'].get('weighted_sharpe_ratio', 0) < 1.0:
            summary['weaknesses'].append("Poor risk-adjusted returns")
        
        # Next steps
        summary['next_steps'] = [
            "Review detailed analysis in output files",
            "Consider model improvements based on recommendations",
            "Validate results with additional data if needed",
            "Implement risk management improvements if required"
        ]
        
        # Save summary
        summary_file = self.outputs_dir / "validation_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("✓ Performance summary generated")
        return summary
    
    def run(self):
        """Execute the complete validation and analysis pipeline"""
        try:
            logger.info("Starting comprehensive results validation...")
            
            # Validate all output files
            file_validation = self.validate_all_output_files()
            
            # Analyze forecast quality results
            forecast_analysis = self.analyze_forecast_quality_results()
            
            # Analyze trading performance results
            trading_analysis = self.analyze_trading_performance_results()
            
            # Cross-validate results
            cross_validation = self.cross_validate_results(forecast_analysis, trading_analysis)
            
            # Generate performance summary
            summary = self.generate_performance_summary(file_validation, forecast_analysis, trading_analysis, cross_validation)
            
            # Report results
            self.report_validation_results(file_validation, forecast_analysis, trading_analysis, cross_validation, summary)
            
            logger.info("✓ Results validation completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Results validation failed: {e}")
            raise
    
    def report_validation_results(self, file_validation, forecast_analysis, trading_analysis, cross_validation, summary):
        """Report comprehensive validation results"""
        logger.info("=" * 80)
        logger.info("COMPREHENSIVE RESULTS VALIDATION REPORT")
        logger.info("=" * 80)
        
        # Pipeline status
        logger.info(f"\n📋 PIPELINE STATUS: {summary['pipeline_status']}")
        
        # Key metrics
        logger.info(f"\n📊 KEY METRICS:")
        for metric, value in summary['key_metrics'].items():
            logger.info(f"  {metric.replace('_', ' ').title()}: {value}")
        
        # Strengths
        if summary['strengths']:
            logger.info(f"\n✅ STRENGTHS:")
            for strength in summary['strengths']:
                logger.info(f"  • {strength}")
        
        # Weaknesses
        if summary['weaknesses']:
            logger.info(f"\n⚠️  WEAKNESSES:")
            for weakness in summary['weaknesses']:
                logger.info(f"  • {weakness}")
        
        # Recommendations
        if summary['recommendations']:
            logger.info(f"\n💡 RECOMMENDATIONS:")
            for rec in summary['recommendations']:
                logger.info(f"  • {rec}")
        
        # File validation summary
        logger.info(f"\n📁 FILE VALIDATION:")
        errors = len(file_validation['errors'])
        warnings = len(file_validation['warnings'])
        logger.info(f"  Errors: {errors}")
        logger.info(f"  Warnings: {warnings}")
        
        if errors > 0:
            logger.info("  Error details:")
            for error in file_validation['errors']:
                logger.info(f"    - {error}")
        
        # Next steps
        logger.info(f"\n🚀 NEXT STEPS:")
        for step in summary['next_steps']:
            logger.info(f"  • {step}")
        
        logger.info("=" * 80)

def main():
    """Main execution function"""
    validator = ResultsValidator()
    success = validator.run()
    
    if success:
        print("\n🎉 Results validation completed successfully!")
        print("Check the outputs directory for detailed analysis.")
        sys.exit(0)
    else:
        print("\n❌ Results validation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
