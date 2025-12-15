#!/usr/bin/env python3
"""
Master evaluation script for all baselines.

Runs unified evaluation across LaneID, Arman, DeepMG, TR2RM, and optionally Ahmed.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from evaluate_against_gt import evaluate_dataset


import json

# Baseline centerline path templates
BASELINE_PATHS = {
    'LaneID': 'evaluation/output/laneid/{dataset}/centerlines.geojson',
    'Arman': None, # Dynamic lookup
    'DeepMG': None,  # Special handling (raster-based)
    'Ahmed2012': None,  # Special handling (graph files)
}


def find_best_output(method: str, dataset: str) -> Path:
    """Find the best output from tuning results."""
    method_key = method.lower()
    tuning_dir = project_root / 'evaluation' / 'output' / method_key / 'tuning'
    best_json = tuning_dir / f'best_params_{dataset}.json'
    
    if best_json.exists():
        try:
            with open(best_json, 'r') as f:
                params = json.load(f)
                run_dir = Path(params.get('run_dir', ''))
                
                if method == 'Arman':
                    return run_dir / 'centerlines.geojson'
                elif method == 'DeepMG':
                     # Check for pred_thinned.png or pred.png
                     p = run_dir / 'pred_thinned.png'
                     if p.exists(): return p
                     p = run_dir / 'pred.png'
                     if p.exists(): return p
        except Exception as e:
            print(f"Error reading best params for {method}: {e}")
            pass
            
    # Fallback/Check for untuned static output if exists (legacy)
    if method == 'Arman':
        # Check original location
        static = project_root / f'methods/baselines/arman/output/vectors/{dataset}/centerlines.geojson'
        if static.exists(): return static
        
    return None


def get_available_baselines(dataset: str) -> list:
    """Check which baselines have outputs for the dataset."""
    available = []
    
    for method in BASELINE_PATHS.keys():
        if method == 'LaneID':
            path = project_root / BASELINE_PATHS[method].format(dataset=dataset)
            if path.exists():
                available.append(method)
        elif method in ['Arman', 'DeepMG']:
            path = find_best_output(method, dataset)
            if path and path.exists():
                available.append(method)
        elif method == 'Ahmed2012':
             # Check for graph files (Ahmed usually not tuned, just run)
             graph_path = project_root / f'evaluation/output/ahmed/{dataset}/graph_vertices.txt'
             if graph_path.exists():
                 available.append(method)
            
    return available


def run_evaluation(dataset: str, method: str, tolerance: float) -> dict:
    """
    Run evaluation for a single baseline on a single dataset.
    
    Returns dict with metrics or None if failed.
    """
    try:
        metrics = None
        
        if method == 'DeepMG':
            # Find tuned output
            path = find_best_output(method, dataset)
            if not path:
                print(f"  ⊗ DeepMG: No outputs found, skipping")
                return None
            
            # evaluate_dataset returns List[Dict]
            rows = evaluate_dataset(
                dataset=dataset,
                tol_m=tolerance,
                deepmg_pred_path=str(path),
                methods=[method]
            )
            metrics = rows[0] if rows else None
            
        elif method == 'Ahmed2012':
             # Evaluator handles these specially (graph files from standard location)
             rows = evaluate_dataset(
                dataset=dataset,
                tol_m=tolerance,
                methods=[method]
            )
             metrics = rows[0] if rows else None
            
        elif method == 'Arman':
             # Find tuned output
             path = find_best_output(method, dataset)
             if not path:
                 print(f"  ⚠ Arman output not found")
                 return None
             rows = evaluate_dataset(
                dataset=dataset,
                tol_m=tolerance,
                arman_geojson_path=str(path),
                methods=[method]
            )
             metrics = rows[0] if rows else None
             
        else:
            # Load from centerlines GeoJSON (LaneID etc)
            path_template = BASELINE_PATHS[method]
            if not path_template:
                 print(f"  ⚠ No path template for {method}")
                 return None
                 
            centerlines_path = project_root / path_template.format(dataset=dataset)
            
            if not centerlines_path.exists():
                print(f"  ⚠ {method} centerlines not found: {centerlines_path}")
                return None
            
            rows = evaluate_dataset(
                dataset=dataset,
                tol_m=tolerance,
                laneid_geojson_path=str(centerlines_path),
                methods=[method]
            )
            metrics = rows[0] if rows else None
        
        return metrics
    
    except Exception as e:
        print(f"  ✗ Error evaluating {method} on {dataset}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate all baselines across datasets")
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['intersection', 'curved', 'merge', 'all'],
                       help='Dataset(s) to evaluate')
    parser.add_argument('--method', type=str, default='all',
                       help='Baseline(s) to evaluate (comma-separated or "all")')
    parser.add_argument('--tolerance', type=float, nargs='+', default=[10.0],
                       help='Tolerance(s) in meters (space-separated)')
    parser.add_argument('--output', type=str, 
                       default='evaluation/output/combined/unified_evaluation.csv',
                       help='Output CSV path')
    
    args = parser.parse_args()
    
    # Parse datasets and methods
    datasets = ['intersection', 'curved', 'merge'] if args.dataset == 'all' else [args.dataset]
    
    if args.method == 'all':
        methods_to_eval = list(BASELINE_PATHS.keys())
    else:
        methods_to_eval = [m.strip() for m in args.method.split(',')]
    
    # Results storage
    all_results = []
    
    print(f"\n{'='*70}")
    print(f"{'UNIFIED BASELINE EVALUATION':^70}")
    print(f"{'='*70}")
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Methods: {', '.join(methods_to_eval)}")
    print(f"Tolerances: {args.tolerance}")
    print(f"{'='*70}\n")
    
    # Run evaluations
    for dataset in datasets:
        print(f"\n{'─'*70}")
        print(f"Dataset: {dataset.upper()}")
        print(f"{'─'*70}")
        
        # Check available methods
        available_methods = get_available_baselines(dataset)
        print(f"Available methods: {', '.join(available_methods)}")
        
        for method in methods_to_eval:
            if method not in available_methods:
                print(f"  ⊗ {method}: No outputs found, skipping")
                continue
            
            for tol in args.tolerance:
                print(f"\n  Evaluating {method} @ {tol}m tolerance...")
                
                metrics = run_evaluation(dataset, method, tol)
                
                if metrics:
                    all_results.append({
                        'dataset': dataset,
                        'method': method,
                        'tolerance_m': tol,
                        'correctness': metrics.get('correctness', 0),
                        'coverage': metrics.get('coverage', 0),
                        'f1': metrics.get('f1', 0),
                        'pred_len_m': metrics.get('pred_len_m', 0),
                        'gt_len_m': metrics.get('gt_len_m', 0),
                        'apls': metrics.get('apls', None),
                    })
                    print(f"    ✓ F1={metrics.get('f1', 0):.4f}, " +
                          f"Correctness={metrics.get('correctness', 0):.4f}, " +
                          f"Coverage={metrics.get('coverage', 0):.4f}")
    
    # Save results
    if all_results:
        output_path = project_root / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', newline='') as f:
            fieldnames = ['dataset', 'method', 'tolerance_m', 'correctness', 
                         'coverage', 'f1', 'pred_len_m', 'gt_len_m', 'apls']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        print(f"\n{'='*70}")
        print(f"✓ Results saved to: {output_path}")
        print(f"  Total evaluations: {len(all_results)}")
        print(f"{'='*70}\n")
        
        # Summary table
        print("\n" + "="*70)
        print(f"{'SUMMARY (F1 Scores)':^70}")
        print("="*70)
        print(f"{'Dataset':<15} {'Method':<15} {'Tolerance':<12} {'F1':<10}")
        print("-"*70)
        for r in all_results:
            print(f"{r['dataset']:<15} {r['method']:<15} {r['tolerance_m']:<12.1f} {r['f1']:<10.4f}")
        print("="*70 + "\n")
    
    else:
        print("\n✗ No results generated. Check baseline outputs and paths.")
        sys.exit(1)


if __name__ == "__main__":
    main()
