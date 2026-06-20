# cds_pipeline.py — CDS Pipeline with Bootstrap
# This module implements the Counterfactual Directionality
# Score (CDS) pipeline for quantifying spatial interactions.
#
# It includes:
#   - CDS computation per receiver cell
#   - Bootstrap confidence intervals per core
#   - Cell Type Specific (CTS) analysis
#   - Per-core summary generation
#   - Program Delta analysis (for biological interpretation)

import numpy as np
import torch
import pandas as pd
import time
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import os

from .utils import (
    distance_bins,
    _softmax_weights,
    _batch_softmax_weights,
    _aggregate,
    _predict,
    get_counterfactual_neighbors_fast,
    bootstrap_ci_by_core
)



# CDS PER RECEIVER

def compute_cds_per_receiver(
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
    verbose: bool = True,
    celltype_col: str = 'cell_type_coarse'
) -> pd.DataFrame:
    """
    Compute CDS for each receiver cell of a given cell type.
    
    For each receiver cell, this function:
        1. Identifies sender cells in its neighborhood
        2. Computes original prediction (with sender)
        3. Replaces sender cells with non-sender cells (counterfactual)
        4. Computes counterfactual prediction
        5. CDS = mean(|pred_cf - pred_orig|)
    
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
        Column name for sample/core IDs
    temperature : float
        Temperature for softmax weighting
    clip_value : float, optional
        Value to clip aggregated states
    verbose : bool
        Print progress messages
    celltype_col : str
        Column name for cell types
    
    Returns
    -------
    pd.DataFrame
        DataFrame with per-receiver CDS values and metadata
    """
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    recv_type_idx_all = np.array(
        [celltype_to_idx[t] for t in cell_types], dtype=np.int64
    )
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    n_recv = len(receiver_indices)
    
    if verbose:
        print(f"\ncompute_cds_per_receiver: {sender_celltype} → {receiver_celltype}")
        print(f"Total receiver cells: {n_recv}")
        print(f"Using cell type column: {celltype_col}")
    
    rows = []
    rng = np.random.default_rng(42)
    model.eval()
    model.to(device)
    t_start = time.time()
    
    with torch.no_grad():
        for idx_i, receiver_idx in enumerate(receiver_indices, start=1):
            if verbose and idx_i % 100 == 0:
                elapsed = time.time() - t_start
                it_s = idx_i / elapsed if elapsed > 0 else 0
                eta = (n_recv - idx_i) / it_s if it_s > 0 else 0
                bar = '█' * int(30 * idx_i / n_recv) + '░' * (30 - int(30 * idx_i / n_recv))
                print(f"  [{bar}] {idx_i}/{n_recv} | {it_s:.1f} it/s | ETA {eta:.0f}s", end="\r")
            
            orig_neighbors = indices[receiver_idx]
            orig_distances = distances[receiver_idx]
            n_sender = int((cell_types[orig_neighbors] == str(sender_celltype)).sum())
            
            if n_sender == 0:
                continue
            
            # Original prediction
            vec_orig = _aggregate(
                orig_neighbors, orig_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_orig = _predict(
                model, vec_orig,
                int(recv_type_idx_all[receiver_idx]), device
            )
            
            # Counterfactual
            new_neighbors, new_distances, n_replaced = get_counterfactual_neighbors_fast(
                receiver_idx, sender_celltype,
                cell_types, sample_ids, indices, distances, rng=rng
            )
            
            if n_replaced == 0:
                continue
            
            vec_cf = _aggregate(
                new_neighbors, new_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_cf = _predict(
                model, vec_cf,
                int(recv_type_idx_all[receiver_idx]), device
            )
            
            diff = pred_cf - pred_orig
            rows.append({
                'receiver_idx': int(receiver_idx),
                'core': str(sample_ids[receiver_idx]),
                'cds_i': float(torch.mean(torch.abs(diff)).item()),
                'cds_i_signed': float(torch.mean(diff).item()),
                'n_sender_neighbors': int(n_sender),
                'n_replaced': int(n_replaced),
            })
    
    if verbose:
        print(f"\n  [OK] Done: {len(rows)} valid receivers in {time.time() - t_start:.1f}s")
    
    return pd.DataFrame(rows)



# PER-CORE SUMMARY

def get_per_core_summary(cds_df: pd.DataFrame, sample_col: str = 'core') -> pd.DataFrame:
    """
    Generate per-core summary statistics from CDS DataFrame.
    
    Parameters
    ----------
    cds_df : pd.DataFrame
        DataFrame from compute_cds_per_receiver
    sample_col : str
        Column name for core IDs
    
    Returns
    -------
    pd.DataFrame
        Per-core summary with mean CDS, std, receiver counts
    """
    per_sample_rows = []
    for core in sorted(cds_df[sample_col].unique()):
        sub = cds_df[cds_df[sample_col] == core]
        per_sample_rows.append({
            sample_col: core,
            'n_receivers': len(sub),
            'mean_CDS': round(sub['cds_i'].mean(), 6),
            'std_CDS': round(sub['cds_i'].std(), 6),
            'mean_CDS_signed': round(sub['cds_i_signed'].mean(), 6),
            'mean_n_sender_neigh': round(sub['n_sender_neighbors'].mean(), 2),
            'mean_n_replaced': round(sub['n_replaced'].mean(), 2),
        })
    
    return pd.DataFrame(per_sample_rows)



# CTS ANALYSIS 

def compute_cts_per_receiver(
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
    celltype_col: str = 'cell_type_coarse'
) -> pd.DataFrame:
    """
    Compute Cell Type Specific (CTS) effect.
    
    This measures how much each program/gene changes when
    sender cells are replaced with counterfactuals.
    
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
    
    Returns
    -------
    pd.DataFrame
        DataFrame with per-program changes per receiver
    """
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    recv_type_idx_all = np.array(
        [celltype_to_idx[t] for t in cell_types], dtype=np.int64
    )
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    n_recv = len(receiver_indices)
    
    print(f"\ncompute_cts_per_receiver: {sender_celltype} → {receiver_celltype}")
    print(f"Total receiver cells: {n_recv}")
    print(f"Using cell type column: {celltype_col}")
    
    rows = []
    rng = np.random.default_rng(42)
    model.eval()
    model.to(device)
    
    with torch.no_grad():
        for receiver_idx in receiver_indices:
            orig_neighbors = indices[receiver_idx]
            orig_distances = distances[receiver_idx]
            
            if (cell_types[orig_neighbors] == str(sender_celltype)).sum() == 0:
                continue
            
            vec_orig = _aggregate(
                orig_neighbors, orig_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_orig = _predict(
                model, vec_orig,
                int(recv_type_idx_all[receiver_idx]), device
            )
            
            new_neighbors, new_distances, n_replaced = get_counterfactual_neighbors_fast(
                receiver_idx, sender_celltype,
                cell_types, sample_ids, indices, distances, rng=rng
            )
            
            if n_replaced == 0:
                continue
            
            vec_cf = _aggregate(
                new_neighbors, new_distances,
                X_gpu, device, temperature, clip_value
            )
            pred_cf = _predict(
                model, vec_cf,
                int(recv_type_idx_all[receiver_idx]), device
            )
            
            diff = pred_cf - pred_orig
            
            row = {
                'receiver_idx': int(receiver_idx),
                'core': str(sample_ids[receiver_idx]),
                'n_replaced': int(n_replaced),
            }
            
            # Store per-program changes
            for prog_idx in range(diff.shape[0]):
                row[f'program_{prog_idx}_change'] = float(diff[prog_idx].item())
                row[f'program_{prog_idx}_abs'] = float(torch.abs(diff[prog_idx]).item())
            
            rows.append(row)
    
    return pd.DataFrame(rows)



# PROGRAM DELTA ANALYSIS (For Biological Interpretation)

def get_gene_level_predictions(
    pair_key,
    model,
    adata_test,
    all_cds_dfs,
    X_gpu,
    device,
    celltype_to_idx,
    pca,
    scaler,
    indices_test,
    distances_test,
    sample_col='core',
    celltype_col='cell_type_coarse'
):
    """
    Returns pred_orig and pred_cf in gene space for a specific pair.
    
    Parameters
    ----------
    pair_key : str
        Sender→Receiver pair key
    model : NeighborInfluenceModel
        Trained NIM model
    adata_test : AnnData
        Test subset AnnData
    all_cds_dfs : dict
        CDS results
    X_gpu : torch.Tensor
        Cell states on GPU
    device : str
        Device to use
    celltype_to_idx : dict
        Cell type mapping
    pca : PCA object
        Fitted PCA
    scaler : StandardScaler
        Fitted StandardScaler
    indices_test : np.ndarray
        KNN indices for test data
    distances_test : np.ndarray
        KNN distances for test data
    sample_col : str
        Column name for core IDs
    celltype_col : str
        Column name for cell types
    
    Returns
    -------
    tuple : (pred_orig_gene, pred_cf_gene)
        Original and counterfactual predictions in gene space
    """
    from .utils import _aggregate, get_counterfactual_neighbors_fast
    
    df = all_cds_dfs[pair_key]
    recv_indices = df['receiver_idx'].values
    
    # Get receiver cell types
    recv_types = adata_test.obs[celltype_col].values[recv_indices]
    recv_type_indices = torch.tensor([celltype_to_idx[t] for t in recv_types], device=device)
    
    # Get sender type from pair_key
    sender_type = pair_key.split('→')[0]
    cell_types = adata_test.obs[celltype_col].values
    sample_ids = adata_test.obs[sample_col].values
    
    model.eval()
    all_pred_orig = []
    all_pred_cf = []
    
    batch_size = 500
    rng = np.random.default_rng(42)
    
    with torch.no_grad():
        for i in range(0, len(recv_indices), batch_size):
            start = i
            end = min(i + batch_size, len(recv_indices))
            
            b_idx = recv_indices[start:end]
            b_recv_types = recv_type_indices[start:end]
            
            b_vec_orig = []
            b_vec_cf = []
            
            for local_i, global_idx in enumerate(b_idx):
                vo = _aggregate(indices_test[global_idx], distances_test[global_idx], X_gpu, device)
                b_vec_orig.append(vo)
                
                cn, cd, _ = get_counterfactual_neighbors_fast(
                    global_idx, sender_type, cell_types, sample_ids,
                    indices_test, distances_test, rng
                )
                vc = _aggregate(cn, cd, X_gpu, device)
                b_vec_cf.append(vc)
            
            vec_orig_t = torch.stack(b_vec_orig)
            vec_cf_t = torch.stack(b_vec_cf)
            
            p_orig_pca = model.forward_batch(vec_orig_t, b_recv_types).cpu().numpy()
            p_cf_pca = model.forward_batch(vec_cf_t, b_recv_types).cpu().numpy()
            
            p_orig_gene = pca.inverse_transform(scaler.inverse_transform(p_orig_pca))
            p_cf_gene = pca.inverse_transform(scaler.inverse_transform(p_cf_pca))
            
            all_pred_orig.append(p_orig_gene)
            all_pred_cf.append(p_cf_gene)
    
    return np.vstack(all_pred_orig), np.vstack(all_pred_cf)


def compute_program_delta(pred_orig_gene, pred_cf_gene, gene_names, program_genesets):
    """
    Compute program-level delta scores.
    
    Parameters
    ----------
    pred_orig_gene : np.ndarray
        Original predictions in gene space
    pred_cf_gene : np.ndarray
        Counterfactual predictions in gene space
    gene_names : list
        List of gene names
    program_genesets : dict
        Dictionary of program name -> list of genes
    
    Returns
    -------
    tuple : (delta_gene_per_cell, summary_df)
        Per-cell gene-level deltas and program summary
    """
    # Calculate gene-level delta for each cell
    delta_gene_per_cell = pred_cf_gene - pred_orig_gene
    
    # Convert gene_names to an index map
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_names)}
    
    program_results = []
    for program_name, genes_in_program in program_genesets.items():
        # Get indices of genes in the current program
        present_gene_indices = [gene_to_idx[g] for g in genes_in_program if g in gene_to_idx]
        
        if not present_gene_indices:
            program_results.append({
                'program': program_name,
                'n_genes_in_program': 0,
                'delta_mean': 0.0,
                'abs_delta_mean': 0.0,
                'frac_pos': 0.0
            })
            continue
        
        # Extract delta values for genes in this program
        program_deltas = delta_gene_per_cell[:, present_gene_indices]
        
        # Calculate mean delta per program per cell
        mean_program_delta_per_cell = np.mean(program_deltas, axis=1)
        
        # Summary statistics
        overall_delta_mean = np.mean(mean_program_delta_per_cell)
        overall_abs_delta_mean = np.mean(np.abs(mean_program_delta_per_cell))
        fraction_positive = np.sum(mean_program_delta_per_cell > 0) / len(mean_program_delta_per_cell)
        
        program_results.append({
            'program': program_name,
            'n_genes_in_program': len(present_gene_indices),
            'delta_mean': overall_delta_mean,
            'abs_delta_mean': overall_abs_delta_mean,
            'frac_pos': fraction_positive
        })
    
    summary_df = pd.DataFrame(program_results)
    summary_df = summary_df.sort_values(by='abs_delta_mean', ascending=False).reset_index(drop=True)
    
    return delta_gene_per_cell, summary_df



# MAIN CDS PIPELINE

def run_cds_pipeline(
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
    n_bootstrap: int = 1000,
    min_receivers: int = 20,
    compute_cts: bool = False
) -> dict:
    """
    Run the complete CDS pipeline for all cell type pairs.
    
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
    n_bootstrap : int
        Number of bootstrap iterations
    min_receivers : int
        Minimum receivers per core
    compute_cts : bool
        Whether to compute CTS analysis
    
    Returns
    -------
    dict
        Dictionary with all results:
        - all_results: Bootstrap results per pair
        - all_cds_dfs: Raw CDS data per receiver
        - all_per_sample: Per-core summaries
        - all_cts_dfs: CTS results (if computed)
        - summary_df: Master summary table
    """
    print("="*80)
    print("CDS PIPELINE (WITHOUT NULLS)")
    print("="*80)
    print(f"Using cell type column: {celltype_col}")
    print(f"Using sample column: {sample_col}")
    print(f"Total pairs to analyze: {len(test_pairs)}")
    
    # Prepare test data
    adata_test = adata[adata.obs[sample_col].isin(test_cores)].copy()
    adata_test.obs_names_make_unique()
    print(f"\nTest adata: {adata_test.n_obs} cells")
    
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
    all_cts_dfs = {}
    
    pipeline_start = time.time()
    
    for pair_num, (sender, receiver) in enumerate(test_pairs, 1):
        pair_key = f"{sender}→{receiver}"
        print(f"\n{'='*70}")
        print(f"PAIR {pair_num}/{len(test_pairs)}: {pair_key}")
        print(f"{'='*70}")
        
        # Compute CDS
        cds_df = compute_cds_per_receiver(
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
            verbose=True,
            celltype_col=celltype_col
        )
        
        if len(cds_df) == 0:
            print(f"  [WARNING] No valid receivers, skipping.")
            continue
        
        # Filter by min receivers per core
        core_counts = cds_df[sample_col].value_counts()
        valid_cores = core_counts[core_counts >= min_receivers].index
        cds_df_filtered = cds_df[cds_df[sample_col].isin(valid_cores)].copy()
        
        if len(cds_df_filtered) == 0:
            print(f"  [WARNING] No cores passed MIN_RECEIVERS={min_receivers}, skipping.")
            continue
        
        # Real mean CDS
        real_mean_CDS = float(cds_df_filtered['cds_i'].mean())
        print(f"\n  Real mean CDS: {real_mean_CDS:.6f}")
        print(f"     Receivers: {len(cds_df_filtered)}")
        print(f"     Cores: {cds_df_filtered[sample_col].nunique()}")
        
        # Per-core summary
        per_sample_df = get_per_core_summary(cds_df_filtered, sample_col)
        print(f"\n  Per-core:\n{per_sample_df.to_string(index=False)}")
        
        # Bootstrap CI
        boot_mag = bootstrap_ci_by_core(
            cds_df_filtered,
            sample_col=sample_col,
            n_bootstrap=n_bootstrap,
            seed=42,
            value_col='cds_i'
        )
        boot_sgn = bootstrap_ci_by_core(
            cds_df_filtered,
            sample_col=sample_col,
            n_bootstrap=n_bootstrap,
            seed=42,
            value_col='cds_i_signed'
        )
        
        # CTS analysis (optional)
        if compute_cts:
            print(f"\n  Computing CTS (per-program changes)...")
            cts_df = compute_cts_per_receiver(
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
                celltype_col=celltype_col
            )
            if len(cts_df) > 0:
                print(f"     CTS computed for {len(cts_df)} receivers")
                all_cts_dfs[pair_key] = cts_df
        
        # Store results
        all_results[pair_key] = {'magnitude': boot_mag, 'signed': boot_sgn}
        all_cds_dfs[pair_key] = cds_df_filtered
        all_per_sample[pair_key] = per_sample_df
        
        # Pair summary
        print(f"\n  {'-'*60}")
        print(f"  [OK] PAIR COMPLETE: {pair_key}")
        print(f"     Raw mean:    {real_mean_CDS:.6f}")
        print(f"     Boot mean:   {boot_mag['boot_mean']:.6f}")
        print(f"     95% CI:      [{boot_mag['ci_95'][0]:.6f}, {boot_mag['ci_95'][1]:.6f}]")
        print(f"     Boot std:    {boot_mag['boot_std']:.6f}")
        
        if device == 'cuda':
            torch.cuda.empty_cache()
    
    # Master summary
    print(f"\n{'='*70}")
    print("MASTER SUMMARY — ALL PAIRS")
    print(f"{'='*70}")
    
    summary_rows = []
    for pair_key, res in all_results.items():
        mag = res['magnitude']
        cds_df = all_cds_dfs[pair_key]
        summary_rows.append({
            'Pair': pair_key,
            'Receivers': len(cds_df),
            'Cores': cds_df[sample_col].nunique(),
            'Raw Mean': round(cds_df['cds_i'].mean(), 6),
            'Boot Mean': round(mag['boot_mean'], 6),
            'Boot Std': round(mag['boot_std'], 6),
            'CI 95% Low': round(mag['ci_95'][0], 6),
            'CI 95% High': round(mag['ci_95'][1], 6),
            'Signed Mean': round(cds_df['cds_i_signed'].mean(), 6),
        })
    
    summary_df = pd.DataFrame(summary_rows)
    print("\n" + summary_df.to_string(index=False))
    
    total_time = time.time() - pipeline_start
    print(f"\nTotal time: {total_time / 60:.2f} minutes")
    print("[OK] Pipeline complete!")
    
    return {
        'all_results': all_results,
        'all_cds_dfs': all_cds_dfs,
        'all_per_sample': all_per_sample,
        'all_cts_dfs': all_cts_dfs,
        'summary_df': summary_df
    }



# SAVE CDS RESULTS

def save_cds_results(
    pipeline_results: dict,
    save_dir: str = 'results/tables'
):
    """
    Save CDS pipeline results to CSV files.
    
    Parameters
    ----------
    pipeline_results : dict
        Results from run_cds_pipeline
    save_dir : str
        Directory to save results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save summary
    pipeline_results['summary_df'].to_csv(
        f'{save_dir}/cds_master_summary.csv', index=False
    )
    print(f"[OK] Master summary saved to: {save_dir}/cds_master_summary.csv")
    
    # Save per-pair CDS data
    for pair_key, cds_df in pipeline_results['all_cds_dfs'].items():
        safe_name = pair_key.replace('→', '_to_').replace(' ', '_')
        cds_df.to_csv(f'{save_dir}/cds_{safe_name}.csv', index=False)
    
    print(f"[OK] Per-pair CDS data saved to: {save_dir}/")



# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Quick test to verify CDS pipeline.
    """
    print("="*80)
    print("CDS PIPELINE TEST")
    print("="*80)
    
    print("\n[INFO] This script requires a trained model and preprocessed data.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] CDS pipeline module ready.")