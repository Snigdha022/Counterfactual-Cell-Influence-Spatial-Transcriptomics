
# within_type_cds.py — Within-Type CDS (Core Constrained)
# This module implements Within-Type CDS computation where
# sender cells are replaced with OTHER cells of the SAME type
# from the same core (tissue section).
#
# This serves as a null model to test whether the observed
# CDS is due to specific sender identity vs. cell type presence.


import numpy as np
import torch
import pandas as pd
import time
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import os

from .utils import (
    distance_bins,
    _softmax_weights,
    _batch_softmax_weights,
    _aggregate,
    _predict,
    get_counterfactual_neighbors_fast
)



# WITHIN-TYPE COUNTERFACTUAL (CORE CONSTRAINED)

def get_within_type_counterfactual_core_constrained(
    receiver_idx: int,
    sender_celltype: str,
    adata,
    indices,
    distances,
    celltype_col: str = 'cell_type_coarse',
    sample_col: str = 'core'
):
    """
    Generate within-type counterfactual with core constraint.
    
    Replaces sender cells with OTHER cells of the SAME sender type
    from the SAME core only. Distances are preserved (slot-preserving).
    
    Parameters
    ----------
    receiver_idx : int
        Index of the receiver cell
    sender_celltype : str
        Cell type to replace
    adata : AnnData
        AnnData object
    indices : np.ndarray
        KNN neighbor indices
    distances : np.ndarray
        KNN neighbor distances
    celltype_col : str
        Column name for cell types
    sample_col : str
        Column name for core IDs
    
    Returns
    -------
    tuple : (cf_neighbors, n_replaced)
        Counterfactual neighbor indices and number replaced
    """
    rng = np.random.default_rng()
    
    orig_neighbors = indices[receiver_idx].copy()
    orig_distances = distances[receiver_idx].copy()
    
    celltypes = adata.obs[celltype_col].values
    sample_ids = adata.obs[sample_col].values
    receiver_sample = sample_ids[receiver_idx]
    
    # Find sender positions in neighborhood
    neigh_types = celltypes[orig_neighbors]
    sender_positions = np.where(neigh_types == sender_celltype)[0]
    
    if sender_positions.size == 0:
        return orig_neighbors, 0
    
    # Donor pool: SAME CORE + SAME TYPE, excluding receiver
    donor_mask = (
        (celltypes == sender_celltype) &
        (sample_ids == receiver_sample) &
        (np.arange(len(celltypes)) != receiver_idx)
    )
    donor_pool = np.where(donor_mask)[0]
    
    # If no donors available, return original
    if donor_pool.size == 0:
        return orig_neighbors, 0
    
    # Create counterfactual neighbors
    cf_neighbors = orig_neighbors.copy()
    n_replaced = 0
    
    # Randomly replace each sender slot with a donor from SAME CORE
    for pos in sender_positions:
        donor = rng.choice(donor_pool)
        cf_neighbors[pos] = donor
        n_replaced += 1
    
    return cf_neighbors, n_replaced



# COMPUTE WITHIN-TYPE CDS PER RECEIVER

def compute_within_type_cds_per_receiver(
    sender_celltype: str,
    receiver_celltype: str,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    sample_col: str = 'core',
    temperature: float = 1.0,
    clip_value: float = None,
    celltype_col: str = 'cell_type_coarse',
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compute Within-Type CDS for each receiver cell.
    
    For each receiver cell:
        1. Identify sender cells in its neighborhood
        2. Replace sender cells with SAME-TYPE cells from same core
        3. Compute CDS = |pred(with_same_type) - pred(orig)|
    
    Parameters
    ----------
    sender_celltype : str
        Cell type of the sender
    receiver_celltype : str
        Cell type of the receiver
    model : NeighborInfluenceModel
        Trained NIM model
    adata : AnnData
        AnnData object (test subset)
    indices : np.ndarray
        KNN neighbor indices
    distances : np.ndarray
        KNN neighbor distances
    X_gpu : torch.Tensor
        Cell states on GPU
    device : str
        Device to use
    celltype_to_idx : dict
        Cell type to index mapping
    sample_col : str
        Column name for core IDs
    temperature : float
        Temperature for softmax weighting
    clip_value : float, optional
        Value to clip aggregated states
    celltype_col : str
        Column name for cell types
    verbose : bool
        Print progress messages
    
    Returns
    -------
    pd.DataFrame
        DataFrame with per-receiver Within-Type CDS values
    """
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    # Find receiver indices
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    receiver_type_idx = celltype_to_idx[receiver_celltype]
    
    if verbose:
        print(f"\ncompute_within_type_cds: {sender_celltype} → {receiver_celltype}")
        print(f"Total receivers: {len(receiver_indices)}")
    
    results = []
    model.eval()
    model.to(device)
    
    with torch.no_grad():
        iterator = tqdm(receiver_indices, desc="Processing", disable=not verbose)
        for receiver_idx in iterator:
            orig_neighbors = indices[receiver_idx]
            orig_distances = distances[receiver_idx]
            
            # Check if sender exists in neighborhood
            neigh_types = cell_types[orig_neighbors]
            if (neigh_types == sender_celltype).sum() == 0:
                continue
            
            # Get within-type counterfactual (SAME CORE only)
            cf_neighbors, n_replaced = get_within_type_counterfactual_core_constrained(
                receiver_idx, sender_celltype, adata, indices, distances,
                celltype_col, sample_col
            )
            
            if n_replaced == 0:
                continue
            
            # Original prediction
            vec_orig = _aggregate(
                orig_neighbors, orig_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_orig = _predict(model, vec_orig, receiver_type_idx, device)
            
            # Within-type counterfactual prediction
            vec_cf = _aggregate(
                cf_neighbors, orig_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_cf = _predict(model, vec_cf, receiver_type_idx, device)
            
            # Calculate CDS
            diff = pred_cf - pred_orig
            cds_magnitude = float(torch.mean(torch.abs(diff)).item())
            cds_signed = float(torch.mean(diff).item())
            
            results.append({
                'receiver_idx': int(receiver_idx),
                'core': str(sample_ids[receiver_idx]),
                'cds_i': cds_magnitude,
                'cds_i_signed': cds_signed,
                'n_replaced': n_replaced
            })
    
    if not results:
        return pd.DataFrame()
    
    return pd.DataFrame(results)



# PER-CORE SUMMARY FOR WITHIN-TYPE CDS

def get_within_type_per_core_summary(cds_df: pd.DataFrame, sample_col: str = 'core') -> pd.DataFrame:
    """
    Generate per-core summary for Within-Type CDS results.
    
    Parameters
    ----------
    cds_df : pd.DataFrame
        DataFrame from compute_within_type_cds_per_receiver
    sample_col : str
        Column name for core IDs
    
    Returns
    -------
    pd.DataFrame
        Per-core summary with mean CDS, std, receiver counts
    """
    per_sample = []
    for core in cds_df['core'].unique():
        core_data = cds_df[cds_df['core'] == core]
        per_sample.append({
            sample_col: core,
            'n_receivers': len(core_data),
            'mean_CDS': core_data['cds_i'].mean(),
            'std_CDS': core_data['cds_i'].std(),
            'mean_CDS_signed': core_data['cds_i_signed'].mean()
        })
    
    return pd.DataFrame(per_sample)



# MAIN WITHIN-TYPE CDS PIPELINE

def run_within_type_cds_pipeline(
    model,
    adata,
    test_cores,
    celltype_to_idx,
    test_pairs,
    scaler,
    X_gpu,
    device,
    k: int = 20,
    temperature: float = 1.0,
    clip_value: float = None,
    sample_col: str = 'core',
    celltype_col: str = 'cell_type_coarse',
    min_receivers: int = 20
) -> dict:
    """
    Run the complete Within-Type CDS pipeline for all cell type pairs.
    
    Parameters
    ----------
    model : NeighborInfluenceModel
        Trained NIM model
    adata : AnnData
        Full AnnData object
    test_cores : list
        Test core IDs
    celltype_to_idx : dict
        Cell type to index mapping
    test_pairs : list of tuples
        List of (sender, receiver) pairs
    scaler : StandardScaler
        Fitted StandardScaler
    X_gpu : torch.Tensor
        Cell states on GPU
    device : str
        Device to use
    k : int
        Number of neighbors
    temperature : float
        Temperature for softmax weighting
    clip_value : float, optional
        Value to clip aggregated states
    sample_col : str
        Column name for core IDs
    celltype_col : str
        Column name for cell types
    min_receivers : int
        Minimum receivers per core
    
    Returns
    -------
    dict
        Dictionary with all results:
        - all_results: Summary per pair
        - all_cds_dfs: Raw CDS data per receiver
        - all_per_sample: Per-core summaries
        - summary_df: Master summary table
    """
    print("="*80)
    print("WITHIN-TYPE CDS PIPELINE (CORE CONSTRAINED)")
    print("="*80)
    print(f"Using cell type column: {celltype_col}")
    print(f"Using sample column: {sample_col}")
    print(f"Total pairs to analyze: {len(test_pairs)}")
    print("Core Constraint: Same core only")
    
    # Prepare test data
    adata_test = adata[adata.obs[sample_col].isin(test_cores)].copy()
    adata_test.obs_names_make_unique()
    print(f"\nTest adata: {adata_test.n_obs} cells")
    
    # Prepare data
    X_state_test_scaled = scaler.transform(
        adata_test.obsm['X_state_pca'].astype(np.float32)
    )
    X_gpu = torch.tensor(X_state_test_scaled, dtype=torch.float32, device=device)
    print(f"X_gpu: {X_gpu.shape} on {device}")
    
    # KNN for test data
    coords_test = adata_test.obs[['x_centroid', 'y_centroid']].values
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(coords_test)
    dist_all, idx_all = nbrs.kneighbors(coords_test)
    indices_test = idx_all[:, 1:]
    distances_test = dist_all[:, 1:]
    print(f"KNN: {indices_test.shape}")
    
    # Move model to device
    model.eval()
    model.to(device)
    
    # Results stores
    all_results = {}
    all_cds_dfs = {}
    all_per_sample = {}
    
    start_time = time.time()
    
    for pair_idx, (sender, receiver) in enumerate(test_pairs, 1):
        pair_name = f"{sender}→{receiver}"
        
        print(f"\n{'='*70}")
        print(f"PAIR {pair_idx}/{len(test_pairs)}: {pair_name}")
        print(f"{'='*70}")
        
        # Compute Within-Type CDS
        results_df = compute_within_type_cds_per_receiver(
            sender_celltype=sender,
            receiver_celltype=receiver,
            model=model,
            adata=adata_test,
            indices=indices_test,
            distances=distances_test,
            X_gpu=X_gpu,
            device=device,
            celltype_to_idx=celltype_to_idx,
            sample_col=sample_col,
            temperature=temperature,
            clip_value=clip_value,
            celltype_col=celltype_col,
            verbose=True
        )
        
        if len(results_df) == 0:
            print(f"  [WARNING] No valid receivers for {pair_name}")
            continue
        
        # Filter by min receivers per core
        core_counts = results_df[sample_col].value_counts()
        valid_cores = core_counts[core_counts >= min_receivers].index
        results_df_filtered = results_df[results_df[sample_col].isin(valid_cores)].copy()
        
        if len(results_df_filtered) == 0:
            print(f"  [WARNING] No cores passed MIN_RECEIVERS={min_receivers}")
            continue
        
        # Per-core summary
        per_sample_df = get_within_type_per_core_summary(results_df_filtered, sample_col)
        
        # Store results
        all_results[pair_name] = {
            'mean_cds': float(results_df_filtered['cds_i'].mean()),
            'std_cds': float(results_df_filtered['cds_i'].std()),
            'mean_signed': float(results_df_filtered['cds_i_signed'].mean()),
            'n_cells': len(results_df_filtered),
            'n_cores': results_df_filtered[sample_col].nunique()
        }
        all_cds_dfs[pair_name] = results_df_filtered
        all_per_sample[pair_name] = per_sample_df
        
        # Print summary
        print(f"\n  [OK] Results for {pair_name}:")
        print(f"     Mean CDS: {results_df_filtered['cds_i'].mean():.6f}")
        print(f"     Std CDS: {results_df_filtered['cds_i'].std():.6f}")
        print(f"     Cells: {len(results_df_filtered)}")
        print(f"     Cores: {results_df_filtered[sample_col].nunique()}")
        
        print("\n  Per-core (WITH CORE CONSTRAINT):")
        print(per_sample_df.to_string(index=False))
        
        if device == 'cuda':
            torch.cuda.empty_cache()
    
    # Master summary
    print(f"\n{'='*80}")
    print("WITHIN-TYPE CDS — MASTER SUMMARY")
    print(f"{'='*80}")
    
    summary_rows = []
    for pair_name, stats in all_results.items():
        summary_rows.append({
            'Pair': pair_name,
            'Mean_CDS': round(stats['mean_cds'], 6),
            'Std_CDS': round(stats['std_cds'], 6),
            'Signed_Mean': round(stats['mean_signed'], 6),
            'N_Cells': stats['n_cells'],
            'N_Cores': stats['n_cores']
        })
    
    summary_df = pd.DataFrame(summary_rows)
    print("\n" + summary_df.to_string(index=False))
    
    total_time = time.time() - start_time
    print(f"\nTotal time: {total_time / 60:.2f} minutes")
    print("[OK] Within-Type CDS pipeline complete!")
    
    return {
        'all_results': all_results,
        'all_cds_dfs': all_cds_dfs,
        'all_per_sample': all_per_sample,
        'summary_df': summary_df
    }



# SAVE WITHIN-TYPE CDS RESULTS

def save_within_type_results(
    pipeline_results: dict,
    save_dir: str = 'results/tables'
):
    """
    Save Within-Type CDS results to CSV files.
    
    Parameters
    ----------
    pipeline_results : dict
        Results from run_within_type_cds_pipeline
    save_dir : str
        Directory to save results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save summary
    pipeline_results['summary_df'].to_csv(
        f'{save_dir}/within_type_cds_summary.csv', index=False
    )
    print(f"[OK] Summary saved to: {save_dir}/within_type_cds_summary.csv")
    
    # Save per-pair CDS data
    for pair_name, cds_df in pipeline_results['all_cds_dfs'].items():
        safe_name = pair_name.replace('→', '_to_').replace(' ', '_')
        cds_df.to_csv(f'{save_dir}/within_type_cds_{safe_name}.csv', index=False)
    
    print(f"[OK] Per-pair CDS data saved to: {save_dir}/")
    
    # Save per-core summaries
    for pair_name, per_sample_df in pipeline_results['all_per_sample'].items():
        safe_name = pair_name.replace('→', '_to_').replace(' ', '_')
        per_sample_df.to_csv(
            f'{save_dir}/within_type_core_{safe_name}.csv', index=False
        )



# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Quick test to verify Within-Type CDS pipeline.
    """
    print("="*80)
    print("WITHIN-TYPE CDS PIPELINE TEST")
    print("="*80)
    
    print("\n[INFO] This script requires a trained model and preprocessed data.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] Within-Type CDS module ready.")