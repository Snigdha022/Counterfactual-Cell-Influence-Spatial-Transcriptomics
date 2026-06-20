# run_all.py — Complete BRCR Pipeline (MAIN SCRIPT)

# This script orchestrates the entire BRCR pipeline:
#   1. Preprocessing
#   2. Model Training
#   3. Evaluation (TRUE NI, Shuffled NI, MLP)
#   4. CDS Pipeline (Type-Swap)
#   5. Within-Type CDS
#   6. Null Models (1, 2, 3 — Type-Swap + Within-Type)
#   7. FDR Analysis
#   8. Visualizations (Figures 1, 2, 6, Panel A, Panel C+D)
#   9. LR Concordance Analysis
#
# All results are saved to the `results/` folder.


# Prevent Tkinter multiprocessing conflict

import os
os.environ['TK_SILENCE_DEPRECATION'] = '1'

import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend

import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)


import sys
import pickle
import torch
import numpy as np
import pandas as pd
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocess import load_and_preprocess, get_core_split
from src.model import create_model
from src.train import prepare_training_data, train_model, save_model
from src.evaluate import (
    evaluate_true_ni,
    evaluate_shuffled_ni,
    train_mlp_baseline,
    evaluate_mlp_baseline,
    save_evaluation_results
)
from src.cds_pipeline import run_cds_pipeline, save_cds_results
from src.within_type_cds import run_within_type_cds_pipeline, save_within_type_results
from src.null_models import run_all_null_models
from src.fdr_analysis import analyze_all_null_models
from src.visualizations import (
    plot_figure1_mse_comparison,
    plot_figure2_cds_heatmap,
    plot_figure6_null_validation,
    plot_panel_a_program_delta,
    plot_panel_cd_per_core_cds
)
from src.lr_analysis import run_lr_analysis



# CONFIGURATION

DATA_PATH = "data/raw/MICCAI_BRCR.h5ad"
SAVE_PATH = "data/processed/BRCR_processed.h5ad"
RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

# BRCR test pairs
TEST_PAIRS = [
    ("Invasive tumor", "Macrophage"),
    ("Macrophage", "Invasive tumor"),
    ("Invasive tumor", "Stromal"),
    ("Stromal", "Invasive tumor"),
    ("Invasive tumor", "Endothelial"),
    ("Endothelial", "Invasive tumor"),
    ("Lymphocytes", "Invasive tumor"),
    ("Invasive tumor", "Lymphocytes"),
    ("Plasma cells", "Invasive tumor"),
    ("MAST cells", "Invasive tumor"),
]

# Model parameters
K = 20
TEMPERATURE = 1.0
N_PCA = 120
B_BOOTSTRAP = 1000
B_NULL = 200
N_JOBS = 24
MIN_RECEIVERS = 20
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'



# CREATE DIRECTORIES

def create_directories():
    """Create all necessary directories."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[OK] Directories created: {RESULTS_DIR}/")



# PROGRAM GENESETS (BRCR-specific)

PROGRAM_GENESETS = {
    # Immune programs
    "Macrophage_Activation": [
        "IL1B", "TNFAIP3", "IRF8", "HMOX1", "C1QA", "C1QC",
        "FCGR1A", "FCGR3A", "CD68", "AIF1", "CXCL10", "TMEM173"
    ],
    "Macrophage_TAM": [
        "CD163", "ARG1", "MS4A7", "PLAC8", "IL1RN",
        "LGALS3", "LGALS1", "CXCL12", "POSTN", "VCAN"
    ],
    "CD8_Cytotoxic": [
        "CD8A", "CD8B", "GZMA", "GZMK", "NKG7",
        "GNLY", "KLRD1", "TRAC", "TRBC2"
    ],
    "Tcell_Exhaustion": [
        "PDCD1", "CTLA4", "LAG3", "TIGIT", "TOX", "CXCR6", "ICOS"
    ],
    "IFN_Response": [
        "STAT1", "IRF1", "IRF8", "IFI27", "ISG15",
        "LY6E", "CXCL10", "TNFAIP3"
    ],
    # Cancer hallmark programs
    "TGFb_Signaling": [
        "SMAD5", "BAMBI", "PMEPA1", "SERPINE1", "POSTN",
        "COL1A1", "COL6A1", "COL6A3", "SPARC", "VCAN"
    ],
    "EMT": [
        "VIM", "S100A4", "POSTN", "COL6A1", "COL6A2",
        "COL6A3", "ITGB1", "ITGB6", "MMP2", "MMP3", "LOXL4"
    ],
    "Angiogenesis": [
        "VEGFA", "ANGPT2", "KDR", "FLT1", "TEK",
        "PECAM1", "VWF", "CXCL12"
    ],
    "Proliferation": [
        "MKI67", "AURKA", "AURKB", "CCNB1", "TOP2A", "PLK1", "MCM2"
    ],
    "Apoptosis": [
        "CASP3", "CASP7", "BAX", "BCL2", "BCL2L1", "BID", "CYCS"
    ],
    # Breast cancer-specific programs
    "Estrogen_Response": [
        "ESR1", "PGR", "GREB1", "TFF1", "BCL2", "CCND1", "MYC"
    ],
    "Luminal_Markers": [
        "KRT8", "KRT18", "KRT19", "ERBB2", "FOXA1", "GATA3", "XBP1"
    ],
    "Basal_Markers": [
        "KRT5", "KRT6A", "KRT14", "KRT17", "TP63", "CD44", "EGFR"
    ],
    "HER2_Amplification": [
        "ERBB2", "GRB7", "PGAP3", "MIEN1", "STARD3", "CDK12"
    ],
    "Epithelial_Markers": [
        "EPCAM", "CDH1", "KRT7", "KRT8", "KRT18", "KRT19"
    ],
    "Extracellular_Matrix": [
        "COL1A1", "COL1A2", "COL3A1", "COL5A1", "FN1",
        "SPARC", "POSTN", "VCAN", "DCN"
    ],
}



# MAIN PIPELINE

def main():
    """Run complete BRCR pipeline."""
   
    start_time = time.time()
   
    print("="*80)
    print("BRCR NEIGHBOR INFLUENCE MODEL — COMPLETE PIPELINE")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Results directory: {RESULTS_DIR}")
    print("="*80)
   
    # Create directories
    create_directories()
   
   
    # STEP 1: PREPROCESSING
   
    print("\n" + "="*80)
    print("STEP 1: PREPROCESSING")
    print("="*80)
   
    adata, pca, scaler, celltype_to_idx = load_and_preprocess(
        data_path=DATA_PATH,
        n_pca=N_PCA,
        save_path=SAVE_PATH
    )
   
    train_cores, val_cores, test_cores = get_core_split()
    print(f"\nCore Split:")
    print(f"  Train: {train_cores}")
    print(f"  Val: {val_cores}")
    print(f"  Test: {test_cores}")
   
   
    # STEP 2: TRAIN NIM MODEL
   
    print("\n" + "="*80)
    print("STEP 2: TRAIN NIM MODEL")
    print("="*80)
   
    train_data = prepare_training_data(
        adata=adata,
        train_cores=train_cores,
        val_cores=val_cores,
        test_cores=test_cores,
        k=K
    )
   
    model, best_val, train_losses, val_losses = train_model(
        state_X=train_data['X_state'],
        neigh_agg=train_data['neigh_agg'],
        recv_type_idx=train_data['recv_type_idx'],
        train_idx=train_data['train_idx'],
        val_idx=train_data['val_idx'],
        device=DEVICE
    )
   
    # Save model
    model_path = os.path.join(MODELS_DIR, 'NIM_trained_model.pt')
    save_model(
        model=model,
        scaler=train_data['scaler'],
        label_encoder=train_data['label_encoder'],
        train_cores=train_cores,
        val_cores=val_cores,
        test_cores=test_cores,
        train_idx=train_data['train_idx'],
        val_idx=train_data['val_idx'],
        test_idx=train_data['test_idx'],
        k=K,
        save_path=model_path
    )
   
   
   
    # STEP 3: EVALUATION (TRUE NI, SHUFFLED NI, MLP)
   
    print("\n" + "="*80)
    print("STEP 3: EVALUATION")
    print("="*80)
   
    # Prepare test data for evaluation
    adata_test = adata[adata.obs['core'].isin(test_cores)].copy()
   
   
    X_state_test_scaled = train_data['scaler'].transform(
        adata_test.obsm['X_state_pca'].astype(np.float32)
    )
    X_gpu = torch.tensor(X_state_test_scaled, dtype=torch.float32, device=DEVICE)
   
    # KNN for test data
    from sklearn.neighbors import NearestNeighbors
    coords_test = adata_test.obs[['x_centroid', 'y_centroid']].values
    nbrs = NearestNeighbors(n_neighbors=K + 1, algorithm='ball_tree').fit(coords_test)
    dist_all, idx_all = nbrs.kneighbors(coords_test)
    indices_test = idx_all[:, 1:]
    distances_test = dist_all[:, 1:]
   
    # TRUE NI
    true_ni_results = evaluate_true_ni(
        model=model,
        adata=adata,
        indices_test=indices_test,
        distances_test=distances_test,
        X_gpu=X_gpu,
        device=DEVICE,
        scaler=train_data['scaler'],
        label_encoder=train_data['label_encoder'],
        test_cores=test_cores,
        k=K,
        temperature=TEMPERATURE
    )
    save_evaluation_results(true_ni_results, os.path.join(TABLES_DIR, 'true_ni_results.csv'))
   
    # Shuffled NI
    shuffled_ni_results = evaluate_shuffled_ni(
        model=model,
        adata=adata,
        indices_test=indices_test,
        distances_test=distances_test,
        X_gpu=X_gpu,
        device=DEVICE,
        scaler=train_data['scaler'],  
        label_encoder=train_data['label_encoder'],
        test_cores=test_cores,
        k=K,
        temperature=TEMPERATURE
    )
    save_evaluation_results(shuffled_ni_results, os.path.join(TABLES_DIR, 'shuffled_ni_results.csv'))
   
    # MLP
    mlp_model, mlp_val_loss = train_mlp_baseline(
        state_X=train_data['X_state'],
        recv_type_idx=train_data['recv_type_idx'],
        train_idx=train_data['train_idx'],
        val_idx=train_data['val_idx'],
        device=DEVICE
    )
   
    mlp_results = evaluate_mlp_baseline(
        model=mlp_model,
        adata=adata,
        scaler=train_data['scaler'],  
        label_encoder=train_data['label_encoder'],
        test_cores=test_cores,
        device=DEVICE
    )
    save_evaluation_results(mlp_results, os.path.join(TABLES_DIR, 'mlp_results.csv'))
   
    # Figure 1
    plot_figure1_mse_comparison(
        true_ni_results=true_ni_results,
        shuffled_ni_results=shuffled_ni_results,
        mlp_results=mlp_results,
        test_cores=test_cores,
        save_dir=FIGURES_DIR
    )
   
 
    # STEP 4: CDS PIPELINE (Type-Swap)
   
    print("\n" + "="*80)
    print("STEP 4: CDS PIPELINE (Type-Swap)")
    print("="*80)
   
    cds_results = run_cds_pipeline(
        model=model,
        adata=adata,
        test_cores=test_cores,
        celltype_to_idx=celltype_to_idx,
        test_pairs=TEST_PAIRS,
        scaler=train_data['scaler'],  
        X_gpu=X_gpu,
        device=DEVICE,
        k=K,
        temperature=TEMPERATURE,
        clip_value=None,
        sample_col='core',
        celltype_col='cell_type_coarse',
        n_bootstrap=B_BOOTSTRAP,
        min_receivers=MIN_RECEIVERS,
        compute_cts=True
    )
   
    save_cds_results(cds_results, TABLES_DIR)
   
   
    # STEP 5: WITHIN-TYPE CDS
   
    print("\n" + "="*80)
    print("STEP 5: WITHIN-TYPE CDS")
    print("="*80)
   
    within_type_results = run_within_type_cds_pipeline(
        model=model,
        adata=adata,
        test_cores=test_cores,
        celltype_to_idx=celltype_to_idx,
        test_pairs=TEST_PAIRS,
        scaler=train_data['scaler'],  
        X_gpu=X_gpu,
        device=DEVICE,
        k=K,
        temperature=TEMPERATURE,
        clip_value=None,
        sample_col='core',
        celltype_col='cell_type_coarse',
        min_receivers=MIN_RECEIVERS
    )
   
    save_within_type_results(within_type_results, TABLES_DIR)
   
   
    # STEP 6: NULL MODELS
   
    print("\n" + "="*80)
    print("STEP 6: NULL MODELS")
    print("="*80)
   
    null_results = run_all_null_models(
        model=model,
        adata=adata,
        test_cores=test_cores,
        celltype_to_idx=celltype_to_idx,
        test_pairs=TEST_PAIRS,
        scaler=train_data['scaler'],  
        X_gpu=X_gpu,
        device=DEVICE,
        all_cds_dfs=cds_results['all_cds_dfs'],
        all_within_type_dfs=within_type_results['all_cds_dfs'],
        k=K,
        temperature=TEMPERATURE,
        clip_value=None,
        sample_col='core',
        celltype_col='cell_type_coarse',
        B=B_NULL,
        n_jobs=N_JOBS,
        min_receivers=MIN_RECEIVERS,
        save_dir=TABLES_DIR
    )
   
   
    # STEP 7: FDR ANALYSIS
   
    print("\n" + "="*80)
    print("STEP 7: FDR ANALYSIS")
    print("="*80)
   
    fdr_results = analyze_all_null_models(
        null_results_dict=null_results,
        save_dir=TABLES_DIR
    )
   
   
    # STEP 8: VISUALIZATIONS
   
    print("\n" + "="*80)
    print("STEP 8: VISUALIZATIONS")
    print("="*80)
   
    # Figure 2: CDS Heatmap (uses Null 2 Type-Swap)
    plot_figure2_cds_heatmap(
        null2_results=null_results.get('null2_typeswap', {}),
        fdr_results=fdr_results.get('null2_typeswap'),
        save_dir=FIGURES_DIR
    )
   
    # Figure 6: Null Validation
    plot_figure6_null_validation(
        null_results=null_results,
        all_cds_dfs=cds_results['all_cds_dfs'],
        all_within_type_dfs=within_type_results['all_cds_dfs'],
        pair='Invasive tumor→Macrophage',
        save_dir=FIGURES_DIR
    )
   
    # Panel A: Program Delta Heatmap
    plot_panel_a_program_delta(
        all_cds_dfs=cds_results['all_cds_dfs'],
        adata_test=adata[adata.obs['core'].isin(test_cores)].copy(),
        model=model,
        X_gpu=X_gpu,
        device=DEVICE,
        celltype_to_idx=celltype_to_idx,
        pca=pca,
        scaler=train_data['scaler'],  
        indices_test=indices_test,
        distances_test=distances_test,
        program_genesets=PROGRAM_GENESETS,
        sample_col='core',
        celltype_col='cell_type_coarse',
        conc_df=None,  # Will use fallback
        save_dir=FIGURES_DIR
    )
   
    # Panel C+D: Per-Core CDS
    plot_panel_cd_per_core_cds(
        all_per_sample=cds_results['all_per_sample'],
        all_within_type_per_sample=within_type_results['all_per_sample'],
        all_results=cds_results['all_results'],
        edge_key=None,  # Auto-select highest CDS
        save_dir=FIGURES_DIR
    )
   
 
    # STEP 9: LR CONCORDANCE ANALYSIS
   
    print("\n" + "="*80)
    print("STEP 9: LR CONCORDANCE ANALYSIS")
    print("="*80)
   
    lr_results = run_lr_analysis(
        adata=adata,
        all_cds_dfs=cds_results['all_cds_dfs'],
        test_cores=test_cores,
        celltype_col='cell_type_coarse',
        sample_col='core',
        expr_threshold=0.05,
        save_dir=TABLES_DIR,
        fig_save_dir=FIGURES_DIR
    )
   
   
    # DONE
   
    total_time = time.time() - start_time
    print("\n" + "="*80)
    print("✅ BRCR PIPELINE COMPLETE!")
    print("="*80)
    print(f"Total time: {total_time / 60:.2f} minutes")
    print("\nAll results saved to:")
    print(f"  - Figures: {FIGURES_DIR}/")
    print(f"  - Tables: {TABLES_DIR}/")
    print(f"  - Models: {MODELS_DIR}/")
    print("="*80)


if __name__ == "__main__":
    main()