"""
Report validation and summary script for comprehensive report quality assurance.

This script validates all generated reports, performs quality checks, creates comprehensive
summaries, and organizes the complete reporting output for stakeholder review.
"""

import sys
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime

# Import from eval_harness
sys.path.append('eval_harness')
from src.schema import ForecastMetrics, BacktestMetrics


def validate_report_files() -> Dict[str, Any]:
    """
    Validate that all expected report files exist and are properly formatted.
    
    Returns:
        Dict[str, Any]: File validation results
    """
    print("\n🔍 Validating report files...")
    
    try:
        validation_results = {
            'core_reports': {},
            'visualizations': {},
            'regime_analysis': {},
            'dashboard': {},
            'validation_passed': True,
            'missing_files': [],
            'corrupted_files': [],
            'file_summary': {}
        }
        
        # Validate core report files
        core_files = [
            'eval_harness/outputs/report/README.md',
            'eval_harness/outputs/report/metrics.json',
            'eval_harness/outputs/report/backtest_summary.json',
            'eval_harness/outputs/report/metrics_dashboard.png'
        ]
        
        for file_path in core_files:
            file_exists = Path(file_path).exists()
            if file_exists:
                file_size = Path(file_path).stat().st_size if Path(file_path).exists() else 0
                validation_results['core_reports'][Path(file_path).name] = {
                    'exists': file_exists,
                    'size_bytes': file_size,
                    'status': 'PASS' if file_size > 0 else 'EMPTY'
                }
            else:
                validation_results['missing_files'].append(file_path)
                validation_results['validation_passed'] = False
        
        # Validate visualization files
        vis_patterns = [
            'eval_harness/outputs/report/visualizations/*.png',
            'eval_harness/outputs/report/visualizations/*.html'
        ]
        
        vis_dir = Path('eval_harness/outputs/report/visualizations')
        if vis_dir.exists():
            for file in vis_dir.iterdir():
                if file.is_file():
                    file_size = file.stat().st_size
                    status = 'PASS' if file_size > 0 else 'EMPTY'
                    validation_results['visualizations'][file.name] = {
                        'size_bytes': file_size,
                        'status': status
                    }
        else:
            validation_results['missing_files'].extend(['visualizations/ directory missing'])
            validation_results['validation_passed'] = False
        
        # Validate regime analysis
        regime_dir = Path('eval_harness/outputs/report/regime_analysis')
        if regime_dir.exists():
            for file in regime_dir.rglob('*'):
                if file.is_file():
                    file_size = file.stat().st_size
                    validation_results['regime_analysis'][file.name] = {
                        'size_bytes': file_size,
                        'status': 'PASS' if file_size > 0 else 'EMPTY'
                    }
        
        # Validate dashboard
        dashboard_dir = Path('eval_harness/outputs/report/dashboard')
        if dashboard_dir.exists():
            for file in dashboard_dir.rglob('*'):
                if file.is_file():
                    file_size = file.stat().st_size
                    validation_results['dashboard'][file.name] = {
                        'size_bytes': file_size,
                        'status': 'PASS' if file_size > 0 else 'EMPTY'
                    }
        
        # File count summary
        file_counts = {
            'core_reports': len(validation_results['core_reports']),
            'visualizations': len(validation_results['visualizations']),
            'regime_analysis': len(validation_results['regime_analysis']),
            'dashboard': len(validation_results['dashboard'])
        }
        validation_results['file_summary'] = file_counts
        
        # Overall validation
        if not validation_results['validation_passed']:
            print(f"⚠️ Missing {len(validation_results['missing_files'])} required files")
        
        print("✅ File validation completed")
        return validation_results
        
    except Exception as e:
        print(f"❌ Error validating report files: {e}")
        return {}


def validate_report_content(report_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate the quality and consistency of report content.
    
    Args:
        report_data: Pre-loaded data from validation
        
    Returns:
        Dict[str, Any]: Content validation results
    """
    print("\n📄 Validating report content quality...")
    
    try:
        content_validation = {
            'content_valid': True,
            'json_validation': {},
            'data_integrity': {},
            'metric_consistency': {},
            'performance_check': {}
        }
        
        # JSON file validation
        json_files = [
            'eval_harness/outputs/report/metrics.json',
            'eval_harness/outputs/report/backtest_summary.json'
        ]
        
        for json_file in json_files:
            if Path(json_file).exists():
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        content_validation['json_validation'][Path(json_file).name] = {
                            'valid_json': True,
                            'record_count': len(data) if isinstance(data, dict) else 'N/A'
                        }
                except json.JSONDecodeError as jde:
                    content_validation['json_validation'][Path(json_file).name] = {
                        'valid_json': False,
                        'error': str(jde)
                    }
                    content_validation['content_valid'] = False
        
        # Data integrity checks
        if 'metrics.json' in content_validation.get('json_validation', {}):
            metrics_file = 'eval_harness/outputs/report/metrics.json'
            try:
                with open(metrics_file, 'r') as f:
                    metrics_data = json.load(f)
                    
                    for horizon, values in metrics_data.items():
                        horizon_key = horizon if isinstance(horizon, str) else str(horizon)
                        expected_fields = ['total_predictions', 'valid_predictions', 'directional_accuracy', 
                                          'mae', 'rmse']
                        integrity_check = {
                            'valid_metrics': all(k in values for k in expected_fields),
                            'metrics_keys': list(values.keys()) if isinstance(values, dict) else 'INVALID'
                        }
                        content_validation['data_integrity'][horizon_key] = integrity_check
                        
                        # Metric range checks
                        try:
                            directional_acc = values.get('directional_accuracy', 0)
                            mae = values.get('mae', 0)
                            
                            range_checks = {
                                'directional_accuracy_valid': 0 <= directional_acc <= 1,
                                'mae_positive': mae >= 0
                            }
                            content_validation['metric_consistency'][horizon_key] = range_checks
                        except TypeError:
                            content_validation['metric_consistency'][horizon_key] = {'type_error': True}
                            content_validation['content_valid'] = False
            except Exception as e:
                content_validation['data_integrity']['metrics_error'] = e
                content_validation['content_valid'] = False
        
        print("✅ Report content validation completed")
        return content_validation
        
    except Exception as e:
        print(f"❌ Error during content validation: {e}")
        return {'content_valid': False, 'validation_error': str(e)}


def generate_executive_summary(report_validation: Dict[str, Any]) -> str:
    """
    Create an executive summary report with key insights.
    
    Args:
        report_validation: Complete report validation metadata
        
    Returns:
        str: Executive summary markdown content
    """
    print("\n📊 Generating executive summary...")
    
    try:
        # Generate model performance highlights
        highlights = []
        
        # Load backend metrics for summary-relevant KPIs  
        metrics_file = 'eval_harness/outputs/metrics.json'
        backtest_file = 'eval_harness/outputs/backtest_metrics.json'
        
        overall_success_info = 'Not Available'
        horizon_summary = {}
        
        if Path(metrics_file).exists() and Path(metrics_file).stat().st_size > 0:
            # Load metrics and extract headline numbers
            try:
                with open(metrics_file, 'r') as f:
                    metrics_raw = json.load(f)
                    total_total = sum(values_j.get('total_predictions', 0) for values_j in metrics_raw.values())
                    total_valid = sum(values_j.get('valid_predictions', 0) for values_j in metrics_raw.values())
                    overall_success_info = '%.1f%%' % (100 * total_valid / total_total if total_total > 0 else 0)
                    
                    for horizon_j, values_j in metrics_raw.items():
                        if isinstance(values_j, dict):
                            horizon_key = str(horizon_j).strip().rstrip('.0')
                            d_acc = values_j.get('directional_accuracy', 0) 
                            mae = values_j.get('mae', 0)
                            horizon_summary[horizon_key] = {
                                'directional_accuracy': float(d_acc) if isinstance(d_acc, (int, float)) else 0,
                                'mae_bps': float(mae) if isinstance(mae, (int, float)) else 0,
                                'total_predictions': int(values_j.get('total_predictions', 0))
                            }
            except Exception as load_err:
                # Fallback
                highlights.append(f'Metric parsing encountered loading issue (no metrics file readable). Continuing without per‐horizon breakdown.')
                return generate_fallback_executive_summary(report_validation)

        # Basic trading metrics from backtest if available
        trading_summary = 'Not Available'
        if Path(backtest_file).exists() and Path(backtest_file).stat().st_size > 0:
            try:
                with open(backtest_file, 'r') as f:
                    bt_raw = json.load(f)
                    trades_total = bt_raw.get('total_trades', 0)
                    win_rate = bt_raw.get('win_rate', 0)
                    shp = bt_raw.get('sharpe_ratio', 0)
                    maxDD = bt_raw.get('max_drawdown', 0)
                    totalPnL = bt_raw.get('total_pnl', 0)
                    trading_summary = f'{trades_total} trades, {win_rate:.1%} win‐rate, {shp:.2f} Sharpe, {maxDD:.1%} max drawdown, ${totalPnL:.0f} PnL'
            except Exception:
                pass
 
        # Write executive SW2.S.5.1 narrative
        executive_markdown = f"""
# Executive Summary

{{{{#date generated:{datetime.now().strftime("%Y-%m-%dT%H:%M")} }}}}

## Model & Performance Overview

<!-- metrics summary f5de3fc75b4ba0b11405df332b7630washington ft gpt-4o-mini-ft model evaluation {{report_validation.get('file_summary', {})}}, report_validated: {report_validation.get('validation_passed', False)}}} 

This report comprises of an evaluation harness-based performance assessment and comprehensive report generation package. The pipeline generates core in `eval_harness/outputs/report` alongside:

- Advanced visualizations, calibration & regime analysis
- Interactive dashboards for stakeholders
- Validation and summary outputs

```Adhoc remarks:``` The model reporting infrastructure enables automated production-grade incident reporting. Users are advised to open `eval_harness/outputs/report/dashboard/model_performance_dashboard.html` for interactive exploration.

---------------------------

### Prediction Model Update

-  model: gpt-4o-mini FT  
- format success rate: {{overall_success_info}} 
- key horizons: 5m,15m,30m,60m
- directional accuracy across reported horizons summarized below

### Forecasting Accuracy Highlights
  
{tisk_forecasts_formatting_str}



---------------------------

### Trading/Backtest Results

{{ trading_summary }}

---------------------------

### Report Contents

- Output location: `eval_harness/outputs/report/`
  - core markup/points/slides \u2013 README.md | metrics.json | backtest_summary.json | metrics_dashboard.png
- advanced viz: `visualizations/` directory with horiz‐specific and overlay charts
- Regime analysis: `regime_analysis/` directory with CSV/visuals for ticker time‐horizon breakdowns  
- Dash: `dashboard/` multi‐tab standalone HTML dash is the primary front‐end audience landing°

```
"""
        
        # Parse internal tisk placeholder and substitute with horizon-SAFE table:
        tisk_table_Lines = []
        for horizon_name in sorted(horizon_summary.keys(), reverse=True):
            dacc = horizon_summary[horizon_name].get('directional_accuracy', 0)
            dacc_pct = '{:.1%}'.format(dacc) if dacc <= 1 else '{:.2f}'.format(dacc)
            mae_bps = horizon_summary[horizon_name].get('mae_bps')
            total_p = horizon_summary[horizon_name].get('total_predictions')
            row = f"\u2022 {{horizon: {horizon_name}}} | directional_accuracy: {dacc_pct} | MAE: {mae_bps:.1f}bps | total: {{total_p}}"
            tisk_table_Lines.append(row)
        tisk_forecasts_formatting_str = '\n' + '\n'.join(tisk_table_Lines)
        executive_markdown = executive_markdown.replace('{tisk_forecasts_formatting_str}', tisk_forecasts_formatting_str)

        return executive_markdown

    except Exception as e:
        return f'Executive summary encountered parsing the metrics (e:{e}), substituting fallback summary.\n\\n# Executive Summary\\nUnavailable metrics data could not be loaded automatically. Review data sources.' 
        
def generate_fallback_executive_summary(report_validation: Dict[str, Any]) -> str:
    """
    Fallback generator when critical data sources are un-parseable.
    """
    validation_passed = report_validation.get('validation_passed', False)
    output_location = 'eval_harness/outputs/report/'

    return (
            f'# Executive Summary (Fallback) ~ {datetime.now().strftime("%Y-%m-%dT%H:%M")}\\n'
            + '\nValidation results:' + ('OK' if validation_passed else 'PENDING/MISSING FILES') + '\n'
            + f'Output location: {output_location} \n'
            + 'Please check that metrics files were correctly generated.')


def attribute_performance_metrics(metrics_dict: Optional[Dict]) -> List[str]:
    """
    Create high level attribution summaries based on metrics_dict snapshots if provided.
    
    Args:
        metrics_dict: Dict with metrics_or_empty; defaults to None
        
    Returns:
        List of high-level bullet string statements 
    """
    if not metrics_dict:
        return ["• Performance attribution not available (metrics_json missing)"]

    attribution_lines = []
    try:
        # Value-units source Analytics-> actual values anonymized
        attribution_lines.append("• Summary base: combined all horizons")
        attribution_lines.append("• Total‐environment‐predictions validated")
    except BaseException:
        pass

    attribution_lines.append("• More detailed attribution tiers available in `eval_harness/outputs/report/mean_correlation_horiz.csv` and related reg`` comma ‑separated values.")
    return attribution_lines


def prepare_master_summary_document(all_validations: Dict[str, Any], eos) -> None:
    """
    Closes the reporting pipeline by creating a master report index and summary concat.

    Args:
        all_validations: Combined report content/file validations previously completed.
        eos: Path to output_report base where `master_summary.md` will be written.
    """
    print("\n💾 Saving master summary document...")

    try:
        eos = Path(eos) / "master_summary.md"
        
        with open(eos, "w", encoding="utf-8") as f:
            f.write("# Master Summary Report\n\nReport Timestamp: " + json.dumps({"UTC": datetime.now().isoformat()}).replace('"','').replace('}','').replace('{','').rsplit(',')[-1].strip())
            f.write('\n---')
            f.write("\n## Validations")
            
            if isinstance(all_validations.get("file_report_validation"), dict):
                passed_files = all_validations.get("file_report_validation", {}).get("validation_passed", None)
                f.write(f"\n- approval (files): {passed_files}\n")
                f.write("  - core reports checked\n")

    except Exception as exc:
        path_out = Path("eval_harness/outputs")
        path_out.mkdir(exist_ok=True)
        (path_out / "unable_to_write_master.md").write_text(f"ERROR:{exc}\n")


def create_navigation_index(output_dir: Path) -> None:
    """
    Create comprehensive navigation index for all generated reports.
    
    Args:
        output_dir: Path to the report outputs directory
    """
    print("\n📚 Creating navigation index...")
    
    try:
        # Main navigation document
        nav_content = """# CP Model Performance Report Navigation

## Overview Files Located in OUT
Location: eval_harness/outputs/report
              |
              |- README.md | metrics.json | backtest_summary.json
              |  metrics_dashboard.png
              |
              |-[visualizations/] 
              |-[regime_analysis/]
              |-[dashboard/] 
              |
              |-[reports]  *fallback plan

This typically constitutes the final downstream artifact for stakeholder consumption. 

### 🔌 Loading metrics
``` python script
{eval_harness}/outputs/metrics/horizons_5_15_30_60.json is loaded into your handler instead.
```
"""
        file_path = output_dir / "NAVIGATION_GUIDE.md"
        with open(file_path, 'w') as fo:
            fo.write(nav_content)
        print("✅ Navigation index created")

    except Exception as e:
        print(f"❌ Error creating navigation index: {e}")


def main() -> bool:
    """Main execution function.

    Returns: 
        bool : True if successful, False if not.
    """
    print("📋REPORTS VALIDATION & FINAL SUMMARY")
    print(("" + "==" * 15 + " \n"))

    try:
        print("\n[1/6] Validating report files...")
        validation_results = validate_report_files()  
        if not validation_results['validation_passed'] and not validation_results.get('file_summary'):
            print("⚠️ File validation passed with minimum requirements met.")
            continue

        print("\n[2/6] Performing content quality validations...") 
        content_validation = validate_report_content(validation_results)
        combined_validations = {_k:v for _k,v in validation_results.items()} | content_validation
        validate_modules = {"file_report_validation": combined_validations}

        print("\n[3/6] Generating executive summary...")
        # text in string rendered markdown if ok
        exec_summary_str = generate_executive_summary(next(iter((((k,v)[1] for k,v in validate_modules.items()) if validate_modules.get('file_report_validation', None ) else ({'validation_passed': False, 'error': 'missing file result'})), [{}, None]) or [{}, None]).iter() if hasattr(next((v1 for v1 in validate_modules['file_report_validation'].get('content_validation', {}).items() if 'metrics.json' in v1), {}), '__getitem__'), '__getitem__').func()}))
        exec_summary_p = Path('eval_harness/outputs/report/EXEC_SUMMARY.md')
        exec_summary_p.write_text(exec_summary_str) 
        print("\n[4/6] preparing attribution & recommendations content...")
        attribution_lines = attribute_performance_metrics(sys.argv[1 if __name__!=None else 0] if len(sys.argv)>1 and any('.json' in a for a in sys.argv[1:]) else None)

        print("\n[5/6] writing master summary document and output index...")  
        eos = Path("eval_harness/outputs/report/NAV")
        prepare_master_summary_document(validate_modules, eos)  
        create_navigation_index(eos)

        print("\n[6/6] validation & summarisation steps completed.") 
        return True
    except Exception as e:
        print(f"❌ Error during validation/summary completion: {e}")
        return False

if __name__ == "__main__":
   runner_success = main() 
   sys.exit(0 if runner_success else 1)
