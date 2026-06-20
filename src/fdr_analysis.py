
# fdr_analysis.py — FDR Analysis for Null Models
# This module performs Benjamini-Hochberg FDR correction
# on p-values from all null models to identify significant
# spatial interactions.
#
# It includes:
#   - BH-FDR correction
#   - Significance testing (FDR < 0.05)
#   - Effect size calculation (fold change, Cohen's d)
#   - Summary tables for significant pairs
#   - Visualization-ready outputs
#   - Handles both 'null' and 'results' keys


import numpy as np
import pandas as pd
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

from .utils import bh_fdr



# DETECT NULL STRUCTURE (AUTO)

def detect_null_structure(null_results):
    """
    Auto-detect the structure of null results.
    
    Returns
    -------
    str : 'null' or 'results' or 'null1' or 'null2' or 'null1_within_type'
    """
    if not null_results:
        return None
    
    first_pair = list(null_results.keys())[0]
    keys = list(null_results[first_pair].keys())
    
    # Check for known keys
    if 'null' in keys:
        return 'null'
    elif 'results' in keys:
        return 'results'
    elif 'null1' in keys:
        return 'null1'
    elif 'null2' in keys:
        return 'null2'
    elif 'null1_within_type' in keys:
        return 'null1_within_type'
    elif 'null_within' in keys:
        return 'null_within'
    else:
        # Try to guess from available keys
        for key in keys:
            if key.startswith('null'):
                return key
        return None



# EXTRACT DATA FROM NULL RESULTS 

def extract_null_data(null_results, key_name=None):
    """
    Extract p-values, means, and stds from null results.
    AUTO-DETECTS structure if key_name is None.
    
    Parameters
    ----------
    null_results : dict
        Results from a null model (e.g., null2_results)
    key_name : str, optional
        Key name for null statistics. If None, auto-detect.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with extracted data
    """
    # Auto-detect key if not provided
    if key_name is None:
        key_name = detect_null_structure(null_results)
        if key_name is None:
            print("  [ERROR] Could not detect null structure!")
            return pd.DataFrame()
        print(f"  Auto-detected key: '{key_name}'")
    
    rows = []
    for pair_name, data in null_results.items():
        if key_name not in data:
            # Try alternative keys
            alt_keys = ['null', 'results', 'null1', 'null2', 'null1_within_type', 'null_within']
            found = False
            for alt in alt_keys:
                if alt in data:
                    key_name = alt
                    found = True
                    break
            if not found:
                continue
        
        null_data = data[key_name]
        
        # Handle different data structures within the key
        if isinstance(null_data, dict):
            mean_val = null_data.get('mean', null_data.get('null_mean', 0))
            std_val = null_data.get('std', null_data.get('null_std', 0))
            p_val = null_data.get('p_value', null_data.get('null_p', 1.0))
            n_valid = null_data.get('n_valid_iter', null_data.get('n_valid_iterations', 200))
        else:
            continue
        
        rows.append({
            'Interaction_Pair': pair_name,
            'Real_CDS': data['real']['mean'] if isinstance(data['real'], dict) else data['real'],
            'Null_Mean': mean_val,
            'Null_Std': std_val,
            'Raw_P_Value': p_val,
            'N_Valid_Iterations': n_valid
        })
    
    return pd.DataFrame(rows)



# CALCULATE EFFECT SIZE

def calculate_effect_size(df, cds_col='Real_CDS', null_mean_col='Null_Mean', null_std_col='Null_Std'):
    """
    Calculate effect size (Cohen's d) and fold change.
    """
    df = df.copy()
    
    # Fold Change: Real / Null
    df['Fold_Change'] = df[cds_col] / (df[null_mean_col] + 1e-12)
    
    # Effect Size (Cohen's d): (Real - Null) / Std
    df['Effect_Size'] = (df[cds_col] - df[null_mean_col]) / (df[null_std_col] + 1e-12)
    
    return df


# APPLY FDR CORRECTION

def apply_fdr_correction(df, p_col='Raw_P_Value', fdr_threshold=0.05):
    """
    Apply Benjamini-Hochberg FDR correction.
    """
    df = df.copy()
    
    # Apply BH-FDR
    df['FDR_BH'] = bh_fdr(df[p_col].values)
    
    # Significance flag
    df['Is_Significant'] = df['FDR_BH'] < fdr_threshold
    
    # Significance stars
    df['Significance'] = df['FDR_BH'].apply(
        lambda x: '***' if x < 0.001 else ('**' if x < 0.01 else ('*' if x < 0.05 else 'ns'))
    )
    
    return df


# COMPLETE FDR ANALYSIS FOR A NULL MODEL 
def analyze_null_model(
    null_results,
    key_name=None,  # ← Now optional!
    model_name='Null',
    fdr_threshold=0.05,
    save_dir='results/tables'
):
    """
    Complete FDR analysis for a single null model.
    AUTO-DETECTS structure if key_name is None.
    
    Parameters
    ----------
    null_results : dict
        Results from a null model
    key_name : str, optional
        Key name for null statistics. If None, auto-detect.
    model_name : str
        Name of the null model (for saving)
    fdr_threshold : float
        FDR threshold for significance
    save_dir : str
        Directory to save results
    
    Returns
    -------
    pd.DataFrame
        FDR-corrected results DataFrame
    """
    print(f"\n{'='*60}")
    print(f"FDR ANALYSIS: {model_name}")
    print(f"{'='*60}")
    
    # Extract data with auto-detection
    df = extract_null_data(null_results, key_name)
    print(f"Total pairs: {len(df)}")
    
    if len(df) == 0:
        print("  [WARNING] No data found!")
        return pd.DataFrame()
    
    # Calculate effect size
    df = calculate_effect_size(df)
    
    # Apply FDR correction
    df = apply_fdr_correction(df, fdr_threshold=fdr_threshold)
    
    # Sort by significance and effect size
    df = df.sort_values(['Is_Significant', 'Effect_Size'], ascending=[False, False])
    
    # Summary
    sig_count = df['Is_Significant'].sum()
    print(f"\nSignificant pairs (FDR < {fdr_threshold}): {sig_count}/{len(df)} ({sig_count/len(df)*100:.1f}%)")
    
    if sig_count > 0:
        print(f"\nSignificant interactions:")
        sig_df = df[df['Is_Significant']]
        for _, row in sig_df.iterrows():
            print(f"  • {row['Interaction_Pair']}: CDS={row['Real_CDS']:.6f}, FDR={row['FDR_BH']:.4f} {row['Significance']}")
    
    # Save results
    os.makedirs(save_dir, exist_ok=True)
    safe_name = model_name.lower().replace(" ", "_").replace("/", "_")
    csv_path = f'{save_dir}/{safe_name}_fdr_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Results saved to: {csv_path}")
    
    # Save significant pairs only
    if sig_count > 0:
        sig_path = f'{save_dir}/{safe_name}_significant_pairs.csv'
        df[df['Is_Significant']].to_csv(sig_path, index=False)
        print(f"[OK] Significant pairs saved to: {sig_path}")
    
    # Save paper-ready table
    paper_table = df[['Interaction_Pair', 'Real_CDS', 'FDR_BH', 'Significance']].copy()
    paper_table.columns = ['Interaction Pair', 'CDS', 'FDR', 'Sig.']
    paper_table = paper_table.round({'CDS': 6, 'FDR': 4})
    paper_table.to_csv(f'{save_dir}/{safe_name}_paper_table.csv', index=False)
    print(f"[OK] Paper-ready table saved to: {save_dir}/{safe_name}_paper_table.csv")
    
    return df



# COMPLETE FDR ANALYSIS FOR ALL NULL MODELS 

def analyze_all_null_models(
    null_results_dict,
    key_names=None,
    model_names=None,
    fdr_threshold=0.05,
    save_dir='results/tables'
):
    """
    Run FDR analysis for all null models.
    AUTO-DETECTS structure for each model.
    """
    print("="*80)
    print("FDR ANALYSIS FOR ALL NULL MODELS")
    print("="*80)
    print(f"Total models: {len(null_results_dict)}")
    print(f"FDR threshold: {fdr_threshold}")
    
    # Default display names
    if model_names is None:
        model_names = {}
    
    all_fdr_results = {}
    
    for model_key, null_results in null_results_dict.items():
        # Get display name
        model_name = model_names.get(model_key, model_key)
        
        # Get key name from dict or None for auto-detect
        key_name = key_names.get(model_key) if key_names else None
        
        fdr_df = analyze_null_model(
            null_results=null_results,
            key_name=key_name,  # None = auto-detect
            model_name=model_name,
            fdr_threshold=fdr_threshold,
            save_dir=save_dir
        )
        
        all_fdr_results[model_key] = fdr_df
    
    # Summary of all models
    print("\n" + "="*80)
    print("SUMMARY: SIGNIFICANT PAIRS ACROSS ALL NULL MODELS")
    print("="*80)
    
    summary_rows = []
    for model_key, fdr_df in all_fdr_results.items():
        if len(fdr_df) > 0:
            sig_count = fdr_df['Is_Significant'].sum()
            total = len(fdr_df)
            summary_rows.append({
                'Null_Model': model_key,
                'Total_Pairs': total,
                'Significant': sig_count,
                'Percentage': f"{sig_count/total*100:.1f}%"
            })
    
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    
    # Save summary
    summary_df.to_csv(f'{save_dir}/fdr_summary_all_models.csv', index=False)
    print(f"\n[OK] Summary saved to: {save_dir}/fdr_summary_all_models.csv")
    
    return all_fdr_results


# COMPARE FDR RESULTS ACROSS MODELS

def compare_fdr_results(fdr_results_dict):
    """
    Compare FDR results across different null models.
    """
    comparison_rows = []
    
    for model_key, fdr_df in fdr_results_dict.items():
        if len(fdr_df) == 0:
            continue
        
        for _, row in fdr_df.iterrows():
            comparison_rows.append({
                'Null_Model': model_key,
                'Interaction_Pair': row['Interaction_Pair'],
                'Real_CDS': row['Real_CDS'],
                'FDR_BH': row['FDR_BH'],
                'Significant': row['Is_Significant'],
                'Effect_Size': row.get('Effect_Size', np.nan)
            })
    
    comparison_df = pd.DataFrame(comparison_rows)
    
    # Pivot for easier viewing
    pivot_df = comparison_df.pivot(
        index='Interaction_Pair',
        columns='Null_Model',
        values='FDR_BH'
    ).reset_index()
    
    return pivot_df


# IF RUN AS SCRIPT

if __name__ == "__main__":
    print("="*80)
    print("FDR ANALYSIS MODULE TEST")
    print("="*80)
    
    print("\n[INFO] This module requires null model results.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] FDR analysis module ready.")