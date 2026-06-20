# lr_analysis.py — Ligand-Receptor Concordance Analysis
# This module performs LR concordance analysis to validate
# the CDS results against known ligand-receptor interactions.
#
# It includes:
#   - CellChatDB loading and filtering
#   - Custom breast cancer LR pairs
#   - Cell-type mean expression computation
#   - LR scoring per sender→receiver pair
#   - Concordance table generation
#   - Spearman rank correlation
#   - Multi-panel visualization (6 plots)
#   - Scatter plot (CDS vs n_active_LR)


import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr, linregress
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import liana as li
except ImportError:
    print("⚠️ liana not installed. Please run: pip install liana")
    li = None


# LOAD CELLCHATDB

def load_cellchatdb():
    """
    Load CellChatDB ligand-receptor database.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with ligand and receptor columns
    """
    if li is None:
        raise ImportError("liana package is required. Install with: pip install liana")
    
    lr_db_raw = li.rs.select_resource('cellchatdb')
    lr_db_raw = lr_db_raw[['ligand', 'receptor']].drop_duplicates().reset_index(drop=True)
    
    print(f"[OK] CellChatDB loaded: {len(lr_db_raw)} ligand-receptor pairs")
    return lr_db_raw


# GET CUSTOM LR PAIRS (Breast Cancer Specific)

def get_custom_lr_pairs():
    """
    Get manually curated breast cancer-specific LR pairs.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with custom ligand-receptor pairs
    """
    custom_lr = pd.DataFrame({
        'ligand': [
            # Growth factors (8)
            'EGF', 'TGFB1', 'TGFB2', 'TGFB3', 'VEGFA', 'HGF', 'FGF2', 'FGF7',
            # Chemokines (8)
            'CXCL12', 'CXCL13', 'CCL2', 'CCL5', 'CCL17', 'CCL22', 'CXCL10', 'CXCL9',
            # Immune checkpoint (7)
            'CD274', 'PDCD1LG2', 'CD80', 'CD86', 'CTLA4', 'LAG3', 'TIGIT',
            # Cytokines (8)
            'IL6', 'IL10', 'IL1B', 'TNF', 'IFNG', 'IL2', 'IL4', 'IL13',
            # Others (7)
            'CD47', 'MIF', 'SPP1', 'FN1', 'COL1A1', 'THBS1', 'TNC'
        ],
        'receptor': [
            # Growth factor receptors (8)
            'EGFR', 'TGFBR1', 'TGFBR2', 'TGFBR3', 'KDR', 'FLT1', 'MET', 'FGFR1',
            # Chemokine receptors (8)
            'CXCR4', 'CXCR5', 'CCR2', 'CCR5', 'CCR4', 'CCR8', 'CXCR3', 'CXCR6',
            # Immune checkpoint receptors (7)
            'PDCD1', 'CD274', 'CTLA4', 'CD80', 'CD86', 'LAG3', 'TIGIT',
            # Cytokine receptors (8)
            'IL6R', 'IL10RA', 'IL1R1', 'TNFR1', 'IFNGR1', 'IL2RA', 'IL4R', 'IL13RA1',
            # Others (7)
            'SIRPA', 'CD74', 'CD44', 'ITGAV', 'ITGB1', 'ITGB3', 'ITGB6'
        ]
    })
    
    custom_lr = custom_lr.dropna().drop_duplicates().reset_index(drop=True)
    print(f"[OK] Custom LR pairs: {len(custom_lr)}")
    return custom_lr



# FILTER LR PAIRS TO PANEL GENES

def filter_lr_pairs(lr_db_raw, panel_genes, custom_lr=None):
    """
    Filter LR pairs to genes present in the panel.
    
    Parameters
    ----------
    lr_db_raw : pd.DataFrame
        Raw LR database
    panel_genes : set
        Set of genes in the panel
    custom_lr : pd.DataFrame, optional
        Custom LR pairs to add
    
    Returns
    -------
    pd.DataFrame
        Filtered LR pairs
    """
    # CellChatDB pairs
    lr_cellchat = lr_db_raw[
        lr_db_raw['ligand'].isin(panel_genes) &
        lr_db_raw['receptor'].isin(panel_genes)
    ].copy().reset_index(drop=True)
    
    print(f"  CellChatDB matched: {len(lr_cellchat)} LR pairs")
    
    # Custom pairs
    if custom_lr is not None:
        custom_filtered = custom_lr[
            custom_lr['ligand'].isin(panel_genes) &
            custom_lr['receptor'].isin(panel_genes)
        ].copy().reset_index(drop=True)
        print(f"  Custom LR pairs matched: {len(custom_filtered)}")
        
        # Combine
        lr_filtered = pd.concat([lr_cellchat, custom_filtered]).drop_duplicates().reset_index(drop=True)
    else:
        lr_filtered = lr_cellchat
    
    print(f"  Combined total: {len(lr_filtered)} LR pairs")
    print(f"  Panel coverage: {len(lr_filtered)/len(lr_db_raw)*100:.1f}%")
    
    return lr_filtered



# COMPUTE CELL-TYPE MEAN EXPRESSION

def compute_celltype_mean_expression(adata_test, celltype_col='cell_type_coarse'):
    """
    Compute mean expression per cell type.
    
    Parameters
    ----------
    adata_test : AnnData
        Test subset AnnData
    celltype_col : str
        Column name for cell types
    
    Returns
    -------
    pd.DataFrame
        Mean expression matrix (genes × cell-types)
    """
    if sp.issparse(adata_test.X):
        X_expr = adata_test.X.toarray()
    else:
        X_expr = np.asarray(adata_test.X, dtype=np.float32)
    
    ct_labels = adata_test.obs[celltype_col].astype(str).values
    cell_types_present = np.unique(ct_labels)
    
    mean_expr = {}
    for ct in cell_types_present:
        mask = ct_labels == ct
        mean_expr[ct] = X_expr[mask].mean(axis=0)
    
    mean_expr_df = pd.DataFrame(mean_expr, index=adata_test.var_names)
    
    print(f"[OK] Mean expression matrix: {mean_expr_df.shape} (genes × cell-types)")
    print(f"  Cell types: {list(mean_expr_df.columns)}")
    
    return mean_expr_df



# SCORE LR PAIRS FOR EACH SENDER→RECEIVER PAIR

def score_lr_pairs(
    all_cds_dfs,
    lr_filtered,
    mean_expr_df,
    expr_threshold=0.05
):
    """
    Score LR pairs for each sender→receiver pair.
    
    Parameters
    ----------
    all_cds_dfs : dict
        CDS results (for pair keys)
    lr_filtered : pd.DataFrame
        Filtered LR pairs
    mean_expr_df : pd.DataFrame
        Mean expression matrix
    expr_threshold : float
        Minimum expression to call a gene active
    
    Returns
    -------
    dict
        LR summary per pair
    """
    pair_lr_summary = {}
    
    print("\n" + "="*60)
    print("LR SCORING")
    print("="*60)
    
    for pair_key in all_cds_dfs.keys():
        sender, receiver = pair_key.split('→')
        
        if sender not in mean_expr_df.columns or receiver not in mean_expr_df.columns:
            print(f"⚠️  {pair_key}: not found in test data, skipping.")
            pair_lr_summary[pair_key] = {
                'n_active_lr': 0,
                'mean_lr_score': 0.0,
                'top_lr_score': 0.0,
                'top_pairs': pd.DataFrame()
            }
            continue
        
        scores = []
        for _, row in lr_filtered.iterrows():
            L = row['ligand']
            R = row['receptor']
            
            if L not in mean_expr_df.index or R not in mean_expr_df.index:
                continue
            
            L_expr = float(mean_expr_df.loc[L, sender])
            R_expr = float(mean_expr_df.loc[R, receiver])
            
            if L_expr > expr_threshold and R_expr > expr_threshold:
                lr_score = float(np.sqrt(L_expr * R_expr))
                scores.append({'ligand': L, 'receptor': R, 'lr_score': lr_score})
        
        scores_df = pd.DataFrame(scores)
        if len(scores_df) > 0:
            scores_df = scores_df.sort_values('lr_score', ascending=False).reset_index(drop=True)
        
        pair_lr_summary[pair_key] = {
            'n_active_lr': len(scores_df),
            'mean_lr_score': float(scores_df['lr_score'].mean()) if len(scores_df) > 0 else 0.0,
            'top_lr_score': float(scores_df['lr_score'].max()) if len(scores_df) > 0 else 0.0,
            'top_pairs': scores_df.head(10),
        }
        
        print(f"{pair_key:40s}  active_LR={len(scores_df):3d}  "
              f"mean_score={pair_lr_summary[pair_key]['mean_lr_score']:.4f}")
    
    print(f"\n[OK] LR scoring done for {len(pair_lr_summary)} pairs")
    return pair_lr_summary



# BUILD CONCORDANCE TABLE

def build_concordance_table(all_cds_dfs, pair_lr_summary):
    """
    Build concordance table combining CDS and LR scores.
    
    Parameters
    ----------
    all_cds_dfs : dict
        CDS results
    pair_lr_summary : dict
        LR summary per pair
    
    Returns
    -------
    pd.DataFrame
        Concordance table
    """
    concordance_rows = []
    
    for pair_key in all_cds_dfs.keys():
        sender, receiver = pair_key.split('→')
        cds_val = all_cds_dfs[pair_key]['cds_i'].mean()
        lr_info = pair_lr_summary.get(pair_key, {})
        
        concordance_rows.append({
            'pair': pair_key,
            'sender': sender,
            'receiver': receiver,
            'CDS': round(cds_val, 6),
            'n_active_LR': lr_info.get('n_active_lr', 0),
            'mean_LR_score': round(lr_info.get('mean_lr_score', 0.0), 6),
            'top_LR_score': round(lr_info.get('top_lr_score', 0.0), 6),
        })
    
    conc_df = pd.DataFrame(concordance_rows).sort_values('CDS', ascending=False).reset_index(drop=True)
    
    print("\n" + "="*78)
    print("CONCORDANCE TABLE — CDS vs LR Score")
    print("="*78)
    print(conc_df.to_string(index=False))
    
    return conc_df



# SPEARMAN CORRELATION

def compute_spearman_correlation(conc_df):
    """
    Compute Spearman rank correlation between CDS and LR scores.
    
    Parameters
    ----------
    conc_df : pd.DataFrame
        Concordance table
    
    Returns
    -------
    dict
        Correlation results
    """
    valid = conc_df[conc_df['n_active_LR'] > 0].copy()
    print(f"\nPairs with active LR pairs: {len(valid)} / {len(conc_df)}")
    
    if len(valid) < 2:
        print("[WARNING] Not enough pairs for correlation")
        return {
            'valid': valid,
            'r_mean': np.nan, 'p_mean': np.nan,
            'r_top': np.nan, 'p_top': np.nan,
            'r_n': np.nan, 'p_n': np.nan
        }
    
    r_mean, p_mean = spearmanr(valid['CDS'], valid['mean_LR_score'])
    r_top, p_top = spearmanr(valid['CDS'], valid['top_LR_score'])
    r_n, p_n = spearmanr(valid['CDS'], valid['n_active_LR'])
    
    print(f"\n{'='*55}")
    print("SPEARMAN RANK CONCORDANCE")
    print(f"{'='*55}")
    print(f"  CDS vs mean LR score : r = {r_mean:+.3f}   p = {p_mean:.4f}")
    print(f"  CDS vs top  LR score : r = {r_top:+.3f}   p = {p_top:.4f}")
    print(f"  CDS vs n active LR   : r = {r_n:+.3f}   p = {p_n:.4f}")
    
    if r_mean > 0.6:
        verdict = "✅ STRONG concordance — model captures known biology"
    elif r_mean > 0.3:
        verdict = "⚠️  MODERATE concordance"
    elif r_mean > 0:
        verdict = "〽️  WEAK positive concordance"
    else:
        verdict = "❌ No concordance — investigate further"
    print(f"\n  Verdict: {verdict}")
    
    return {
        'valid': valid,
        'r_mean': r_mean, 'p_mean': p_mean,
        'r_top': r_top, 'p_top': p_top,
        'r_n': r_n, 'p_n': p_n,
        'verdict': verdict
    }



# PLOT MULTI-PANEL LR CONCORDANCE (6 PANELS)

def plot_multi_panel_lr_concordance(
    conc_df,
    pair_lr_summary,
    save_dir='results/figures'
):
    """
    Plot multi-panel LR concordance figure (6 panels).
    
    This matches your original IPYNB visualization with 6 subplots:
    - Panel 1: CDS vs mean LR score
    - Panel 2: CDS vs n_active_LR
    - Panel 3: CDS ranking bar chart
    - Panels 4-6: Top LR pairs for top 3 CDS pairs
    """
    from .visualizations import set_publication_style
    set_publication_style()
    
    valid = conc_df[conc_df['n_active_LR'] > 0].copy()
    
    if len(valid) < 2:
        print("[WARNING] Not enough pairs for multi-panel plot")
        return
    
    # Correlation results
    r_mean, p_mean = spearmanr(valid['CDS'], valid['mean_LR_score'])
    r_n, p_n = spearmanr(valid['CDS'], valid['n_active_LR'])
    
    # Create figure with 2x3 grid
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)
    
    # Panel 1: CDS vs mean LR score
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.scatter(valid['mean_LR_score'], valid['CDS'],
                s=90, color='steelblue', zorder=5,
                edgecolors='white', linewidth=0.5)
    for _, row in valid.iterrows():
        ax0.annotate(row['pair'], (row['mean_LR_score'], row['CDS']),
                     fontsize=6.5, xytext=(4, 3), textcoords='offset points')
    ax0.set_xlabel('Mean LR Score (CellChatDB + Custom)', fontsize=10)
    ax0.set_ylabel('CDS — cell state space (model)', fontsize=10)
    ax0.set_title(f'CDS vs Mean LR Score\nSpearman r={r_mean:+.2f}, p={p_mean:.3f}', fontsize=10)
    
    # Panel 2: CDS vs n_active_LR
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.scatter(valid['n_active_LR'], valid['CDS'],
                s=90, color='coral', zorder=5,
                edgecolors='white', linewidth=0.5)
    for _, row in valid.iterrows():
        ax1.annotate(row['pair'], (row['n_active_LR'], row['CDS']),
                     fontsize=6.5, xytext=(4, 3), textcoords='offset points')
    ax1.set_xlabel('Number of Active LR Pairs', fontsize=10)
    ax1.set_ylabel('CDS — cell state space (model)', fontsize=10)
    ax1.set_title(f'CDS vs # Active LR Pairs\nSpearman r={r_n:+.2f}, p={p_n:.3f}', fontsize=10)
    
    # Panel 3: CDS ranking bar chart
    ax2 = fig.add_subplot(gs[0, 2])
    sorted_df = conc_df.sort_values('CDS', ascending=True)
    colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in sorted_df['CDS']]
    ax2.barh(sorted_df['pair'], sorted_df['CDS'], color=colors)
    ax2.set_xlabel('CDS Boot Mean', fontsize=10)
    ax2.set_title('CDS Ranking (all pairs) - BRCR', fontsize=10)
    ax2.axvline(0, color='black', linewidth=0.8)
    
    # Panels 4-6: Top LR pairs for top 3 highest-CDS pairs
    top3_pairs = conc_df.nlargest(3, 'CDS')['pair'].tolist()
    for sub_i, pk in enumerate(top3_pairs):
        ax = fig.add_subplot(gs[1, sub_i])
        top_lr = pair_lr_summary[pk]['top_pairs']
        if len(top_lr) > 0:
            labels = (top_lr['ligand'] + ' → ' + top_lr['receptor']).tolist()
            vals = top_lr['lr_score'].tolist()
            ax.barh(labels[::-1], vals[::-1], color='mediumpurple')
            ax.set_xlabel('LR Score (gene expr space)', fontsize=9)
            ax.set_title(f'Top LR Pairs\n{pk}', fontsize=9)
        else:
            ax.text(0.5, 0.5, 'No active LR pairs',
                    ha='center', va='center',
                    transform=ax.transAxes, fontsize=10, color='grey')
            ax.set_title(pk, fontsize=9)
    
    fig.suptitle('LR Concordance Validation — CDS vs CellChatDB + Custom (BRCR)',
                 fontsize=12, fontweight='bold', y=1.02)
    
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/LR_concordance_custom_BRCR"
    plt.savefig(f"{base_name}.png", dpi=150, bbox_inches='tight')
    plt.savefig(f"{base_name}.pdf", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Multi-panel LR concordance plot saved to: {base_name}.pdf/.png")



# PLOT LR CONCORDANCE SCATTER (CDS vs n_active_LR)

def plot_lr_concordance_scatter(
    conc_df,
    save_dir='results/figures'
):
    """
    Plot LR concordance scatter (CDS vs n_active_LR).
    Exact Colangiocarcinoma style.
    """
    from .visualizations import set_publication_style
    set_publication_style()
    
    # Filter to pairs with active LR
    plot_df = conc_df[conc_df['n_active_LR'] > 0].copy()
    
    if len(plot_df) < 2:
        print("[WARNING] Not enough pairs for plotting")
        return
    
    x = plot_df['n_active_LR'].values
    y = plot_df['CDS'].values
    labels = plot_df['pair'].values
    
    # Find pair with highest n_active_LR
    max_active_idx = plot_df['n_active_LR'].idxmax()
    max_active_pair = plot_df.loc[max_active_idx, 'pair']
    max_active_count = plot_df.loc[max_active_idx, 'n_active_LR']
    max_active_cds = plot_df.loc[max_active_idx, 'CDS']
    max_active_x = x[plot_df.index.get_loc(max_active_idx)]
    max_active_y = y[plot_df.index.get_loc(max_active_idx)]
    
    # If multiple pairs have same max, pick highest CDS
    max_active_df = plot_df[plot_df['n_active_LR'] == max_active_count]
    if len(max_active_df) > 1:
        max_active_df = max_active_df.sort_values('CDS', ascending=False)
        max_active_pair = max_active_df.iloc[0]['pair']
        max_active_cds = max_active_df.iloc[0]['CDS']
        max_active_count = max_active_df.iloc[0]['n_active_LR']
        max_active_x = max_active_df.iloc[0]['n_active_LR']
        max_active_y = max_active_df.iloc[0]['CDS']
    
    # Regression
    slope, intercept, r_val, p_val, std_err = linregress(x, y)
    x_line = np.linspace(x.min() - 0.5, x.max() + 0.5, 200)
    y_line = slope * x_line + intercept
    
    # Confidence interval
    residuals = y - (slope * x + intercept)
    se = np.sqrt(np.sum(residuals**2) / (len(x) - 2))
    t_val = 2
    ci = t_val * se * np.sqrt(1/len(x) + (x_line - np.mean(x))**2 / np.sum((x - np.mean(x))**2))
    
    # Plot
    plt.figure(figsize=(7, 5))
    
    plt.scatter(x, y, s=80, color='royalblue', zorder=2)
    plt.plot(x_line, y_line, color='black', linewidth=2, zorder=3)
    plt.fill_between(x_line, y_line - ci, y_line + ci, color='gray', alpha=0.25, zorder=1)
    
    # Highlight max active LR pair
    plt.scatter([max_active_x], [max_active_y], s=120, color='royalblue', zorder=4,
                edgecolors='black', linewidth=1.5)
    
    x_offset = -0.3 if max_active_x > 2 else 0.3
    plt.text(max_active_x + x_offset, max_active_y + 0.008,
             max_active_pair, fontsize=9, fontweight='bold')
    
    # Statistics annotation
    plt.text(x.min() - 0.3, y.max() + 0.006,
             f"r = {r_val:.3f}\np = {p_val:.4f}",
             fontsize=12)
    
    plt.xlabel("Number of Active LR Pairs", fontsize=12)
    plt.ylabel("CDS", fontsize=12)
    plt.title("CDS Concordance with Active Ligand-Receptor Pairs — BRCR", fontsize=13)
    
    plt.xlim(x.min() - 0.5, x.max() + 0.5)
    plt.ylim(y.min() - 0.015, y.max() + 0.025)
    
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/LR_concordance_n_active_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] LR concordance scatter plot saved to: {base_name}.pdf/.png")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY — BRCR LR Concordance (CDS vs n_active_LR)")
    print("="*80)
    summary_table = plot_df[['pair', 'CDS', 'n_active_LR', 'mean_LR_score']].copy()
    summary_table = summary_table.sort_values('CDS', ascending=False).reset_index(drop=True)
    summary_table['CDS'] = summary_table['CDS'].round(6)
    print(summary_table.to_string(index=False))
    
    print(f"\n🎯 Highlighted Pair: {max_active_pair} (highest active LR)")
    print(f"   • n_active_LR: {max_active_count}")
    print(f"   • CDS: {max_active_cds:.6f}")
    
    return max_active_pair, max_active_count, max_active_cds



# MAIN LR ANALYSIS PIPELINE

def run_lr_analysis(
    adata,
    all_cds_dfs,
    test_cores,
    celltype_col='cell_type_coarse',
    sample_col='core',
    expr_threshold=0.05,
    save_dir='results/tables',
    fig_save_dir='results/figures'
):
    """
    Run complete LR concordance analysis.
    
    Parameters
    ----------
    adata : AnnData
        Full AnnData object
    all_cds_dfs : dict
        CDS results
    test_cores : list
        Test core IDs
    celltype_col : str
        Column name for cell types
    sample_col : str
        Column name for core IDs
    expr_threshold : float
        Minimum expression to call a gene active
    save_dir : str
        Directory to save tables
    fig_save_dir : str
        Directory to save figures
    
    Returns
    -------
    dict
        Dictionary with all LR analysis results
    """
    print("="*80)
    print("LR CONCORDANCE ANALYSIS")
    print("="*80)
    
    # 1. Prepare test data
    adata_test = adata[adata.obs[sample_col].isin(test_cores)].copy()
    adata_test.obs_names_make_unique()
    
    # 2. Load CellChatDB
    lr_db_raw = load_cellchatdb()
    
    # 3. Get custom LR pairs
    custom_lr = get_custom_lr_pairs()
    
    # 4. Filter LR pairs
    panel_genes = set(adata.var_names)
    lr_filtered = filter_lr_pairs(lr_db_raw, panel_genes, custom_lr)
    
    # 5. Compute mean expression
    mean_expr_df = compute_celltype_mean_expression(adata_test, celltype_col)
    
    # 6. Score LR pairs
    pair_lr_summary = score_lr_pairs(all_cds_dfs, lr_filtered, mean_expr_df, expr_threshold)
    
    # 7. Build concordance table
    conc_df = build_concordance_table(all_cds_dfs, pair_lr_summary)
    
    # 8. Save concordance table
    os.makedirs(save_dir, exist_ok=True)
    conc_df.to_csv(f'{save_dir}/LR_concordance_table_custom.csv', index=False)
    print(f"\n[OK] Concordance table saved to: {save_dir}/LR_concordance_table_custom.csv")
    
    # 9. Save top LR pairs
    lr_details_rows = []
    for pair_key, info in pair_lr_summary.items():
        for _, row in info['top_pairs'].iterrows():
            lr_details_rows.append({'pair': pair_key, **row.to_dict()})
    
    if lr_details_rows:
        pd.DataFrame(lr_details_rows).to_csv(
            f'{save_dir}/LR_top_pairs_detail_custom_BRCR.csv', index=False
        )
        print(f"[OK] LR top pairs saved to: {save_dir}/LR_top_pairs_detail_custom_BRCR.csv")
    
    # 10. Spearman correlation
    corr_results = compute_spearman_correlation(conc_df)
    
    # 11. Multi-panel plot (6 panels)
    plot_multi_panel_lr_concordance(conc_df, pair_lr_summary, fig_save_dir)
    
    # 12. Scatter plot (CDS vs n_active_LR)
    max_pair, max_count, max_cds = plot_lr_concordance_scatter(conc_df, fig_save_dir)
    
    print("\n" + "="*80)
    print("LR ANALYSIS COMPLETE")
    print("="*80)
    print(f"  Highlighted pair: {max_pair}")
    print(f"  n_active_LR: {max_count}")
    print(f"  CDS: {max_cds:.6f}")
    
    return {
        'conc_df': conc_df,
        'pair_lr_summary': pair_lr_summary,
        'lr_filtered': lr_filtered,
        'mean_expr_df': mean_expr_df,
        'corr_results': corr_results,
        'max_active_pair': max_pair
    }



# IF RUN AS SCRIPT

if __name__ == "__main__":
    print("="*80)
    print("LR ANALYSIS MODULE TEST")
    print("="*80)
    
    print("\n[INFO] This module requires CDS results and preprocessed data.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] LR analysis module ready.")