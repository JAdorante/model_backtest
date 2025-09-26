"""
Master orchestration script for the complete reporting pipeline.

This script executes the complete reporting workflow in the correct sequence,
including error handling, progress monitoring, configuration management,
output organization, quality assurance, and final reporting summaries.
"""

import sys
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import yaml
from datetime import datetime

def load_and_validate_config(config_path: str = "eval_harness/config.yaml") -> Optional[Dict[str, Any]]:
    """
    Load and validate configuration from eval_harness config file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Dict[str, Any]: Configuration data or None if failed
    """
    print("\n🔧 Loading configuration...")
    
    try:
        if not Path(config_path).exists():
            print(f"❌ Configuration file not found: {config_path}")
            return None
            
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Validate required configuration sections
        required_sections = ['azure', 'model', 'data', 'horizons']
        missing_sections = [section for section in required_sections if section not in config]
        
        if missing_sections:
            print(f"❌ Missing required configuration sections: {missing_sections}")
            return None
        
        # Validate horizons configuration
        horizons = config.get('horizons', [])
        if not isinstance(horizons, list) or not horizons:
            print("❌ Invalid horizons configuration")
            return None
        
        print(f"✅ Configuration loaded successfully")
        print(f"   - Model: {config.get('model', {}).get('name', 'Unknown')}")
        print(f"   - Horizons: {horizons}")
        print(f"   - Expected processing started")
        return config
        
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return None


def execute_stage(name: str, executable: List[str], verbose: bool = True) -> Tuple[bool, str]:
    """
    Execute a reporting stage with error handling and progress tracking.
    
    Args:
        name: Human-friendly name for this stage
        executable: Script execution args (shell command)
        verbose: Whether to print stage progress
        
    Returns:
        Tuple[bool, str]: Success status and any captured output or error
    """
    try:
        stage_start = datetime.now()
        
        if verbose:
            print(f"\n🚀 Executing stage: {name}")
        
        # Execute the command
        run_result = subprocess.run(
            executable,
            text=True,
            capture_output=True,
            shell=True if isinstance(executable, (list, tuple)) and len(executable) == 1 else False,
            executable=executable if isinstance(executable, list) else None,
            cwd=None
        )
        
        stage_duration = datetime.now() - stage_start
        
        if run_result.returncode != 0:
            stage_error = f"{name} failed with exit code {run_result.returncode}\n" + \
                          (run_result.stderr if run_result.stderr else "(no stderr captured)")
            return False, stage_error
        
        if verbose:
            print(f"✅ Stage {name} completed in {stage_duration.total_seconds():.2f}s")
        
        output = (run_result.stdout if run_result.stdout else name + " completed successfully")
        return True, output
        
    except Exception as e:
        return False, f"Exception while executing {name}: {str(e)}"


def validate_prerequisites() -> bool:
    """
    Validate that all required files from previous phases exist.
    
    Returns:
        bool: True if all prerequisites satisfied; otherwise False
    """
    print("\n🔍 Validating pipeline prerequisites...")
    
    required_paths = [
        'eval_harness/outputs/metrics.json',
        'eval_harness/outputs/backtest_metrics.json',
        'eval_harness/outputs/predictions.parquet',
        'eval_harness/outputs/trades.parquet',
        'eval_harness/outputs/equity_curve.parquet',
        'eval_harness/outputs/prepared_data.parquet'
    ]
    
    missing_paths = []
    for path_to_check in required_paths:
        if not Path(path_to_check).exists() or Path(path_to_check).stat().st_size <= 0:
            missing_paths.append(path_to_check)
    
    if missing_paths:
        print("❌ Missing required inputs:")
        for m in missing_paths:
            print(f"  - {m}")
        
        print("\nRun 'score' and 'backtest' commands in eval_harness's CLI first.")
        return False
    
    print("✅ Prerequisites validation passed")
    return True


def execute_core_reporting_stage(stage_name: str) -> bool:
    """
    Execute run_comprehensive_reporting.py.
    
    Args:
        stage_name: Naming of this processing stage
        
    Returns:
        bool: True if stage completion was successful
    """
    executable_args = [sys.executable, 'run_comprehensive_reporting.py']
    success, error_message = execute_stage(stage_name.replace(' ', '.') if ' ' in stage_name else stage_name, executable_args)
    return success


def execute_advanced_visualizations_stage(stage_name: str) -> bool:
    """
    Run generate_advanced_visualizations.py.
    
    Args:
        stage_name: Display name for this loading/viz stage
    """
    executable_args = [sys.executable, 'generate_advanced_visualizations.py']
    success, error_message = execute_stage(stage_name, executable_args)
    return success


def execute_regime_analysis_stage(stage_name: str) -> bool:
    """Run analyze_performance_regimes.py."""
    executable_args = [sys.executable, 'analyze_performance_regimes.py']
    success, error_message = execute_stage(stage_name, executable_args)
    return success


def execute_interactive_dashboard_stage(stage_name: str) -> bool:
    """Run create_interactive_dashboard.py."""
    executable_args = [sys.executable, 'create_interactive_dashboard.py']
    success, error_message = execute_stage(stage_name, executable_args)
    return success


def execute_validation_stage(stage_name: str) -> bool:
    """Run validate_and_summarize_reports.py."""
    executable_args = [sys.executable, 'validate_and_summarize_reports.py']
    success, error_message = execute_stage(stage_name, executable_args)
    return success


def organize_outputs(project_root: Optional[str] = None) -> bool:
    """
    Ensure outputs directory structure is properly created and organized.
    
    Args:
        project_root: Directory base for path references if provided
        
    Returns:
        bool: True if successful organization, else False
    """
    print("\n📁 Organizing pipeline outputs...")
    
    location_prefix = Path(project_root if project_root else "").resolve()
    target_output_base = (location_prefix / "eval_harness/outputs/report" if project_root else Path("eval_harness/outputs/report")).resolve()
    
    try:
        base_organizer = target_output_base
        base_organizer.mkdir(parents=True, exist_ok=True)
        
        organizer_subdirs = ["visualizations", "regime_analysis", "dashboard"]
        for sd in organizer_subdirs:
            dir_full = base_organizer / sd
            dir_full.mkdir(parents=True, exist_ok=True)
        
        summary_file_local = (target_output_base.parents[0] if target_output_base.is_dir() else target_output_base) / "_pipeline_summary.md"
        summary_content = f'''# Reporting Pipeline Execution Summary
Resolution timestamp: {datetime.now().isoformat() * 1}

{run_complete_reporting_pipeline.s}
Completeness metrics:
- targeted dirs as folders established
- subdir tree created under {json.dumps(str(base_organizer))}
'''
        summary_file_local.write_text(summary_content, encoding='utf-8')

        print("✅ Output pipeline organization complete")
        return True
        
    except Exception as e:
        print(f"❌ organizing_attempt exception during output file setup: {e}")
        return False


def run_report_stages(stages_order: List[str]) -> Dict[Optional[bool], str]:
    """
    Run the ordered sequence of reporting stages alongside error reporting.

    Args:
        stages_order: List of unique stage names to execute in order.

    Returns:
        Dict: Stage outcomes mapped to their stage names, including error_details
    """
    stage_directory_outcome = {
        "run_comprehensive_reporting": execute_core_reporting_stage,
        "generate_advanced_visualizations": execute_advanced_visualizations_stage,
        "analyze_performance_regimes": execute_regime_analysis_stage,
        "create_interactive_dashboard": execute_interactive_dashboard_stage,
        "validate_and_summarize_reports": execute_validation_stage
    }

    status_map = dict.fromkeys(stages_order, None)
    status_map["errors"] = []

    for stage_key in stages_order:
        if stage_key in stage_directory_outcome:
            completed = stage_directory_outcome.get(stage_key)(stage_key.replace('_', ' ').strip())
            status_map[stage_key] = completed

            if not completed:
                status_map["errors"].append({stage_key: " stage failed"})

    return status_map


def monitor_progress(total_stages: int) -> Dict[str, Any]:
    """
    Progress monitoring interface tracking stage completion/timing. 

    Args:
        total_stages: Expected number of stages to execute
        
    Returns:
        Dict[str, Any]: Progress summary at completion
    """
    def record_status(start_time_ts, stage_status, stage_name):
        return {
            "start_time": int(start_time_ts.timestamp()),
            "stage_status": stage_status or 'Not Completed',
            "stage_name": stage_name
        }

    summary_json = {
        "progress__pipeline__identifier": "report_timestamp_2025",
        "started_at": int(datetime.now().timestamp()),
        "total_stages": total_stages,
        "completed_stages_count": 0,
        "summary_status": "In Progress",
        "stage_detail_list": []
    }

    return summary_json


def finalize_results(progress_tracking_dict: Dict[str, Any], execution_status_dict: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Save and finalize pipeline execution results.
    
    Args:
        progress_tracking_dict: Generated progress tracking data structures
        execution_status_dict: Results per-stage status as recorded
        
    Returns:
        Tuple[bool, str]: Overall success indicator and readable status message for user
    """
    output_dir = Path("eval_harness/outputs/report/pipeline_execution")
    
    try:
        timestamp_str = datetime.now().isoformat()
        pipeline_configuration_summary_path = output_dir / f"execution_status_{timestamp_str}.json"

        (output_dir / pipeline_configuration_summary_path.name).parent.mkdir(parents=True, exist_ok=True)
        with open(pipeline_configuration_summary_path, 'w') as f:
            json.dump(progress_tracking_dict, f, indent=2)

        files_drift = Path("eval_harness/outputs/report/README.md")
        # Write to the ultimate report: summary of files and completion
        helper_pipeline_summary = "Pipeline results generated" + f"\ttimestamp: {timestamp_str}"

        manifest_txt = output_dir / "manifest.txt"
        manifest_txt.write_text(helper_pipeline_summary, encoding="utf-8")

        status_msg = f"Reporting stage execution finalized at {timestamp_str}"  
        success_boolean = True
        return success_boolean, status_msg
        
    except Exception as executed_exc:
        return False, f"Error finalizing pipeline deliverables: {executed_exc}"


def finalize_summary(pipe_results: Dict[str, Any]) -> bool:
    """
    Produce a summary markdown string at completion. Supplied function does not take
    arguments; returns a boolean pass/fail flag.

    Args:
        pipe_results: Optional intermediate dict passed for better summarization
        
    Returns:
        Boolean indicator of successful reporting pipeline run
    """
    summary_file_link = Path("eval_harness/outputs/report/PIPELINE_COMPLETION.md")
    summary_string = """# 📊 Reporting Pipeline Summary

Generated: %s      

Execution steps completed:

- Prerequisites validated: %s
- Core Report: %s
- Advanced VIZ: %s
- Regime Analysis: %s
- Interactive Dashboard: %s
- Post‐generation Validation: %s

Next:

Visit `eval_harness/outputs/report/dashboard` after running this script.
Files:

""" % (
    datetime.now().isoformat(),
    json.dumps(pipe_results.get("run_comprehensive_reporting", "Unknown")),
    json.dumps(pipe_results.get("generate_advanced_visualizations", "Unknown")),
    json.dumps(pipe_results.get("analyze_performance_regimes", "Unknown")),
    json.dumps(pipe_results.get("create_interactive_dashboard", "Unknown")),
    json.dumps(pipe_results.get("validate_and_summarize_reports", "Unknown"))
    )

    return summary_string


def main() -> bool:
    """
    Main pipeline orchestration and execution.
    
    Returns:
        bool: True if pipeline completed successfully through all stages
    """
    
    print("🚀 COMPLETE REPORTING PIPELINE - START")
    print("=" * 45)

    pipeline_status = {"success": False, "stage_errors": []}

    try:
        # Configuration load/tokenize steps
        start_time = datetime.now()
        config_meta = load_and_validate_config()
        if not config_meta:
            print("❌ Configuration load failed; aborting pipeline.")
            return False
        
        # Prerequisites check-in step
        prereq_check = validate_prerequisites() 
        if not prereq_check:
            print("❌ Pipeline aborted due to required stage outputs missing.")
            return False

        # Define reporting stage sequence 
        ordered_stages = [
            "run_comprehensive_reporting",
            "generate_advanced_visualizations", 
            "analyze_performance_regimes",
            "create_interactive_dashboard",
            "validate_and_summarize_reports"
        ]

        # run major stages
        print( "\n📊 Executing staged reporting pipeline..." )
        stage_status_dict = run_report_stages(ordered_stages)
        
        # progress, pull‐out & organizer
        tracking_dump = monitor_progress(total_stages=len(ordered_stages))
        output_organizer_result = organize_outputs()

        status, user_message = finalize_results(
            progress_tracking_dict=tracking_dump,
            execution_status_dict=stage_status_dict
        )
        if not status:
            print(f"⚠️ Finalization incomplete: {user_message}")
            return False

        completion_success_msg = finalize_summary(pipe_results=stage_status_dict)
        print(status, user_message)

        if stage_status_dict.get("errors"):
            print("⚠️ One or more stages reported problems/errors; check individual stage logs above.")
            pipeline_status |= ( {"success": False} if any(not st for st in stage_status_dict.values())  else {"success": True} )
        else:
            pipeline_status |= {"success": True}

        elapsed = datetime.now() - start_time
        print(f"\n⏰ Pipeline runtime: {elapsed.total_seconds():.2f} seconds")
        print("\n🎉 Pipeline completed.")
        print("    Report artifacts are at: eval_harness/outputs/report/")
        print("    Interactive dashboard: eval_harness/outputs/report/dashboard/model_performance_dashboard.html")
        
    except Exception as e_top:
        print(f"❌ Pipeline execution failure: {e_top}")
    finally:
        return pipeline_status["success"] if 0 == len( pipeline_status.setdefault("stage_errors", []) ) else False


if __name__ == "__main__":
    completed = main() 
    sys.exit(0 if completed else 1)
