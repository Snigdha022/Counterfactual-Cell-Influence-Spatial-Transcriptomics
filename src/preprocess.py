
# preprocess.py — Data Loading and Preprocessing for BRCR
# This module handles the complete preprocessing pipeline for
# the BRCR (Breast Cancer) dataset, including:
#   - Data loading
#   - Control probe filtering
#   - Cell type mapping
#   - Cell state computation
#   - PCA dimensionality reduction

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os


# CELL TYPE MAPPING (BRCR — 8 cell types)

def get_cell_type_mappings():
    """
    Returns meta, coarse, and detailed mappings for BRCR dataset.
    
    For BRCR, all three levels are identical as there are exactly
    8 distinct cell types with no hierarchical grouping.
    
    Returns
    -------
    tuple : (meta_map, coarse_map, detailed_map)
        Three dictionaries mapping cell_type to annotation levels.
    """
    meta_map = {
        'Invasive tumor': 'Invasive tumor',
        'Stromal': 'Stromal',
        'Endothelial': 'Endothelial',
        'Lymphocytes': 'Lymphocytes',
        'Macrophage': 'Macrophage',
        'Plasma cells': 'Plasma cells',
        'MAST cells': 'MAST cells',
        'Myoepithelial': 'Myoepithelial',
    }
    
    # All levels are identical for BRCR
    coarse_map = meta_map.copy()
    detailed_map = meta_map.copy()
    
    return meta_map, coarse_map, detailed_map


# FILTER CONTROL PROBES

def filter_control_probes(adata):
    """
    Remove control probes from the AnnData object.
    
    Control probes (e.g., NegControlProbe_, NegControlCodeword_) 
    are technical artifacts and should be excluded from analysis.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object
    
    Returns
    -------
    AnnData
        Filtered AnnData object containing only biological genes.
    """
    all_genes = adata.var_names.tolist()
    control_patterns = ['NegControlProbe_', 'NegControlCodeword_', 'Control_']
    
    genes_to_keep = [
        gene for gene in all_genes
        if not any(gene.startswith(pattern) for pattern in control_patterns)
    ]
    
    print(f"Original genes: {len(all_genes)}")
    print(f"Genes to keep: {len(genes_to_keep)}")
    print(f"Control probes removed: {len(all_genes) - len(genes_to_keep)}")
    
    if len(genes_to_keep) < len(all_genes):
        adata = adata[:, genes_to_keep].copy()
        print(f"[OK] Filtered AnnData: {adata.n_obs} cells x {adata.n_vars} genes")
    else:
        print("[OK] No control probes found. Keeping all genes.")
    
    return adata



# MAP CELL TYPES

def map_cell_types(adata):
    """
    Add cell type annotations (meta, coarse, detailed) to adata.obs.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object with 'cell_type' column in obs
    
    Returns
    -------
    tuple : (adata, meta_map)
        Updated AnnData object and meta mapping dictionary.
    """
    meta_map, coarse_map, detailed_map = get_cell_type_mappings()
    
    if 'cell_type' not in adata.obs.columns:
        raise KeyError("adata.obs must contain 'cell_type' column!")
    
    adata.obs['cell_type_detailed'] = adata.obs['cell_type'].map(detailed_map)
    adata.obs['cell_type_coarse'] = adata.obs['cell_type'].map(coarse_map)
    adata.obs['cell_type_meta'] = adata.obs['cell_type'].map(meta_map)
    
    # Fill unmapped cells with 'Unknown'
    for col in ['cell_type_detailed', 'cell_type_coarse', 'cell_type_meta']:
        unmapped_count = adata.obs[col].isna().sum()
        if unmapped_count > 0:
            print(f"Found {unmapped_count} unmapped cells in {col}. Filling with 'Unknown'.")
            adata.obs[col] = adata.obs[col].fillna('Unknown')
    
    print("\nCell type distributions:")
    print(adata.obs['cell_type'].value_counts())
    
    return adata, meta_map


# COMPUTE CELL STATE

def compute_cell_state(adata, cell_type_col='cell_type_coarse', clip_value=5.0):
    """
    Compute cell state as deviation from cell-type mean expression.
    
    cell_state = expression - mean(expression | cell_type)
    
    This isolates cell-to-cell variability within each cell type,
    removing cell-type-specific baseline expression.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object
    cell_type_col : str
        Column name in adata.obs containing cell type annotations
    clip_value : float
        Maximum absolute value for clipping extreme values
    
    Returns
    -------
    np.ndarray
        Cell state matrix of shape (n_cells, n_genes)
    """
    # Extract expression matrix
    if sp.issparse(adata.X):
        X = adata.X.toarray()
    else:
        X = np.asarray(adata.X)
    X = X.astype(np.float32, copy=False)
    
    # Get cell type labels
    if cell_type_col not in adata.obs.columns:
        raise KeyError(f"adata.obs must contain '{cell_type_col}'")
    ct = adata.obs[cell_type_col].astype(str).values
    unique_types = np.unique(ct)
    
    # Compute per-cell-type mean expression
    type_means = {}
    for t in unique_types:
        idx = np.where(ct == t)[0]
        type_means[t] = X[idx].mean(axis=0) if len(idx) > 0 else np.zeros(X.shape[1], dtype=np.float32)
    
    # Subtract cell-type mean to get cell state
    X_state = np.empty_like(X, dtype=np.float32)
    for i, t in enumerate(ct):
        X_state[i] = X[i] - type_means[t]
    
    # Clip extreme values to reduce noise
    X_state = np.clip(X_state, -clip_value, clip_value)
    
    print(f"[OK] Cell-state computed: {X_state.shape}")
    print(f"     Based on {len(unique_types)} cell type groups")
    
    return X_state


# APPLY PCA

def apply_pca(X_state, n_components=120, random_state=42):
    """
    Apply PCA to reduce cell state dimensionality.
    
    Parameters
    ----------
    X_state : np.ndarray
        Cell state matrix of shape (n_cells, n_genes)
    n_components : int
        Number of PCA components to retain
    random_state : int
        Random seed for reproducibility
    
    Returns
    -------
    tuple : (X_state_pca, pca)
        Reduced cell state matrix and fitted PCA object.
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    X_state_pca = pca.fit_transform(X_state)
    X_state_pca = X_state_pca.astype(np.float32)
    
    print(f"[OK] PCA applied:")
    print(f"     Original shape: {X_state.shape}")
    print(f"     Reduced shape: {X_state_pca.shape}")
    print(f"     Explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    return X_state_pca, pca



# PER-CORE DISTRIBUTION

def compute_per_core_distribution(adata):
    """
    Compute per-core cell type distribution.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object with 'core' and 'cell_type' columns
    
    Returns
    -------
    pd.DataFrame
        DataFrame with per-core cell type counts.
    """
    cores = sorted(adata.obs['core'].unique())
    cell_types = sorted(adata.obs['cell_type'].unique())
    
    results = []
    for core in cores:
        core_data = adata.obs[adata.obs['core'] == core]
        row = {'core': core}
        for ct in cell_types:
            count = sum(core_data['cell_type'] == ct)
            row[ct] = count
        row['total_cells'] = len(core_data)
        results.append(row)
    
    core_df = pd.DataFrame(results)
    for col in core_df.columns:
        if col != 'core':
            core_df[col] = core_df[col].fillna(0).astype(int)
    
    return core_df.sort_values('core').reset_index(drop=True)



# MAIN FUNCTION: LOAD AND PREPROCESS

def load_and_preprocess(data_path, n_pca=120, save_path=None):
    """
    Complete preprocessing pipeline for BRCR dataset.
    
    Parameters
    ----------
    data_path : str
        Path to the input .h5ad file
    n_pca : int, optional
        Number of PCA components (default: 120)
    save_path : str, optional
        Path to save the processed AnnData
    
    Returns
    -------
    tuple : (adata, pca, scaler, celltype_to_idx)
        - adata: Processed AnnData object
        - pca: Fitted PCA transformer
        - scaler: StandardScaler (to be fitted later)
        - celltype_to_idx: Cell type to index mapping
    """
    print("="*80)
    print("PREPROCESSING PIPELINE: BRCR Dataset")
    print("="*80)
    
    # Step 1: Load data
    print(f"\n[1/6] Loading data from: {data_path}")
    adata = sc.read_h5ad(data_path)
    print(f"      Loaded: {adata.n_obs} cells x {adata.n_vars} genes")
    
    # Step 2: Filter control probes
    print("\n[2/6] Filtering control probes...")
    print("-"*60)
    adata = filter_control_probes(adata)
    
    # Step 3: Map cell types
    print("\n[3/6] Mapping cell types...")
    print("-"*60)
    adata, meta_map = map_cell_types(adata)
    
    # Step 4: Compute cell state
    print("\n[4/6] Computing cell state...")
    print("-"*60)
    X_state_full = compute_cell_state(adata, cell_type_col='cell_type_coarse', clip_value=5.0)
    
    # Step 5: Apply PCA
    print("\n[5/6] Applying PCA...")
    print("-"*60)
    X_state_pca, pca = apply_pca(X_state_full, n_components=n_pca)
    
    # Step 6: Store in AnnData
    print("\n[6/6] Storing processed data...")
    print("-"*60)
    adata.obsm["X_state_pca"] = X_state_pca
    
    if X_state_full.shape[1] == adata.n_vars:
        adata.layers["X_state_full"] = X_state_full
    else:
        adata.obsm["X_state_full"] = X_state_full
    
    # Store PCA parameters
    adata.uns['pca'] = {
        'components': pca.components_,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'explained_variance': pca.explained_variance_,
        'mean': pca.mean_,
        'n_components': n_pca
    }
    
    # Store cell type info
    adata.uns['cell_type_info'] = {
        'cell_types': list(meta_map.keys())
    }
    
    # Save if path provided
    if save_path:
        adata.write_h5ad(save_path)
        print(f"\n[OK] Processed AnnData saved to: {save_path}")
    
    # Per-core distribution
    print("\n" + "-"*60)
    print("Per-core distribution:")
    print("-"*60)
    core_df = compute_per_core_distribution(adata)
    print(f"Total cores: {len(core_df)}")
    print(f"Total cells: {core_df['total_cells'].sum():,}")
    
    # Create celltype_to_idx mapping
    le = LabelEncoder()
    le.fit(adata.obs['cell_type_coarse'].values)
    celltype_to_idx = {cls: int(i) for i, cls in enumerate(le.classes_)}
    
    print(f"\n[OK] Cell type mapping: {len(celltype_to_idx)} types")
    for ct, idx in celltype_to_idx.items():
        print(f"     {ct}: {idx}")
    
    # Create scaler (to be fitted later in training)
    scaler = StandardScaler()
    
    print("\n" + "="*80)
    print("PREPROCESSING COMPLETE")
    print("="*80)
    print(f"  adata.obsm['X_state_pca']: {adata.obsm['X_state_pca'].shape}")
    print(f"  adata.layers['X_state_full']: {adata.layers['X_state_full'].shape}")
    print(f"  celltype_to_idx: {len(celltype_to_idx)} types")
    
    return adata, pca, scaler, celltype_to_idx



# SPLIT CORES (Train/Val/Test)

def get_core_split():
    """
    Get BRCR core split configuration.
    
    Returns
    -------
    tuple : (train_cores, val_cores, test_cores)
        Lists of core IDs for training, validation, and testing.
    """
    train_cores = [85, 97, 96, 90, 91, 83, 84, 86, 92, 82, 88, 89]
    val_cores = [87, 94, 98]
    test_cores = [95, 99, 93]
    
    return train_cores, val_cores, test_cores


def split_data(adata, train_cores, val_cores, test_cores, sample_col='core'):
    """
    Split AnnData by cores.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object
    train_cores : list
        Core IDs for training
    val_cores : list
        Core IDs for validation
    test_cores : list
        Core IDs for testing
    sample_col : str
        Column name in adata.obs containing core IDs
    
    Returns
    -------
    tuple : (train_idx, val_idx, test_idx)
        Indices for each split.
    """
    train_mask = adata.obs[sample_col].isin(train_cores)
    val_mask = adata.obs[sample_col].isin(val_cores)
    test_mask = adata.obs[sample_col].isin(test_cores)
    
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]
    
    print(f"\nCells per split:")
    print(f"  Training: {len(train_idx):,}")
    print(f"  Validation: {len(val_idx):,}")
    print(f"  Testing: {len(test_idx):,}")
    
    return train_idx, val_idx, test_idx



# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Standalone execution for local testing.
    
    To run this script:
        python preprocess.py
    
    Note: The data file must be present at the expected location.
    """
    # Determine project root based on current file location
    current_dir = os.path.dirname(os.path.abspath(__file__))  # src/ directory
    project_root = os.path.dirname(current_dir)               # project root
    
    # Build data paths using the project structure
    data_path = os.path.join(project_root, "data", "raw", "MICCAI_BRCR.h5ad")
    save_path = os.path.join(project_root, "data", "processed", "BRCR_processed.h5ad")
    
    print("="*80)
    print("DATA PATH VERIFICATION")
    print("="*80)
    print(f"Project root: {project_root}")
    print(f"Data path: {data_path}")
    
    # Verify data file exists
    if not os.path.exists(data_path):
        print("\n[ERROR] Data file not found!")
        print(f"Please place 'MICCAI_BRCR.h5ad' at:")
        print(f"  {data_path}")
        print("\nAlternatively, if running on Colab, update the path to:")
        print("  data_path = '/content/drive/MyDrive/brcr/MICCAI_BRCR.h5ad'")
        print("\n[SKIP] Preprocessing aborted.")
    else:
        print("\n[OK] Data file found. Starting preprocessing...")
        adata, pca, scaler, celltype_to_idx = load_and_preprocess(
            data_path=data_path,
            n_pca=120,
            save_path=save_path
        )
        
        train_cores, val_cores, test_cores = get_core_split()
        print("\n" + "="*80)
        print("CORE SPLIT CONFIGURATION")
        print("="*80)
        print(f"  Training cores: {train_cores}")
        print(f"  Validation cores: {val_cores}")
        print(f"  Testing cores: {test_cores}")
        print("="*80)
        print("Preprocessing completed successfully.")