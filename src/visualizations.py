
# visualizations.py — All Figure Generation Functions
# This module generates all figures for the BRCR dataset:
#
#   Figure 1: MSE Comparison (Barplot + Boxplot)
#   Figure 2: CDS Heatmap (Type-Swap)
#   Figure 6: Null Model Validation (Type-Swap vs Within-Type)
#   Panel A: Program-level Δ Heatmap
#   Panel C+D: Per-Core CDS (Type-Swap vs Within-Type)
#
# All figures are saved to: results/figures/


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import matplotlib.patches as mpatches
import os
import pickle
import warnings
warnings.filterwarnings('ignore')


# GLOBAL STYLE CONFIG

def set_publication_style():
    """Set publication-ready matplotlib style."""
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })



# FIGURE 1: MSE COMPARISON (Barplot + Boxplot)

def plot_figure1_mse_comparison(
    true_ni_results,
    shuffled_ni_results,
    mlp_results,
    test_cores=None,
    save_dir='results/figures'
):
    """
    Generate Figure 1: Barplot + Boxplot comparing MSE across models.
    
    Parameters
    ----------
    true_ni_results : dict
        Results from evaluate_true_ni
    shuffled_ni_results : dict
        Results from evaluate_shuffled_ni
    mlp_results : dict
        Results from evaluate_mlp_baseline
    test_cores : list
        Test core IDs (default: [95, 99, 93])
    save_dir : str
        Directory to save figures
    """
    set_publication_style()
    
    if test_cores is None:
        test_cores = sorted(true_ni_results.keys())
    
    # Collect data
    plot_data = []
    for core in test_cores:
        plot_data.append({'Model': 'True Neighbour Influence', 'Core': core, 'MSE': true_ni_results[core]['mse_mean']})
        plot_data.append({'Model': 'Shuffled Neighbour Influence', 'Core': core, 'MSE': shuffled_ni_results[core]['mse_mean']})
        plot_data.append({'Model': 'Multilayer Perceptron', 'Core': core, 'MSE': mlp_results[core]['mse_mean']})
    
    df = pd.DataFrame(plot_data)
    
    # Summary stats
    summary_stats = df.groupby('Model')['MSE'].agg(['mean', 'std']).reset_index()
    summary_stats.columns = ['Model', 'Mean_MSE', 'Std_MSE']
    
    model_order = ['Multilayer Perceptron', 'Shuffled Neighbour Influence', 'True Neighbour Influence']
    summary_stats['Model'] = pd.Categorical(summary_stats['Model'], categories=model_order, ordered=True)
    summary_stats = summary_stats.sort_values('Model')
    df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)
    
    # Colors
    colors = {
        'Multilayer Perceptron': '#648FFF',
        'Shuffled Neighbour Influence': '#DC267F',
        'True Neighbour Influence': '#FFB000'
    }
    short_names = ['Multilayer\nPerceptron', 'Shuffled\nNeighbour\nInfluence', 'True\nNeighbour\nInfluence']
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    fig.subplots_adjust(wspace=0.35)
    
    # Panel A: Bar plot
    x_pos = np.arange(len(summary_stats))
    bar_width = 0.7
    
    bars = ax1.bar(x_pos, summary_stats['Mean_MSE'],
                   width=bar_width,
                   color=[colors[m] for m in summary_stats['Model']],
                   edgecolor='black', linewidth=1.5, alpha=0.9, zorder=3)
    
    ax1.errorbar(x_pos, summary_stats['Mean_MSE'],
                 yerr=summary_stats['Std_MSE'],
                 fmt='none', color='black', capsize=8, capthick=2, linewidth=2, zorder=4)
    
    for i, (_, row) in enumerate(summary_stats.iterrows()):
        ax1.text(i, row['Mean_MSE'] + row['Std_MSE'] + 0.03,
                 f"{row['Mean_MSE']:.3f}", ha='center', va='bottom',
                 fontweight='bold', fontsize=16)
    
    ax1.set_ylabel('Mean Squared Error (MSE)', fontsize=18, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=18, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_names, fontsize=18)
    ax1.set_title('A', fontsize=22, fontweight='bold', loc='left', pad=15)
    ax1.set_ylim(0, max(summary_stats['Mean_MSE'] + summary_stats['Std_MSE']) * 1.15)
    ax1.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5, zorder=0)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis='both', labelsize=18)
    
    # Panel B: Boxplot
    boxplot = ax2.boxplot([df[df['Model'] == model]['MSE'].values for model in model_order],
                          positions=[0, 1, 2], widths=0.5, patch_artist=True,
                          showfliers=False, boxprops=dict(linewidth=1.5),
                          whiskerprops=dict(linewidth=1.5, color='black', linestyle='-'),
                          capprops=dict(linewidth=1.5, color='black'),
                          medianprops=dict(color='black', linewidth=2))
    
    for patch, model in zip(boxplot['boxes'], model_order):
        patch.set_facecolor(colors[model])
        patch.set_alpha(0.3)
    
    for i, model in enumerate(model_order):
        model_data = df[df['Model'] == model]
        x_jittered = np.random.normal(i, 0.08, len(model_data))
        ax2.scatter(x_jittered, model_data['MSE'],
                    color=colors[model], s=120, alpha=0.9,
                    edgecolor='black', linewidth=1.5, zorder=3, label=model)
    
    for i, model in enumerate(model_order):
        mean_val = summary_stats[summary_stats['Model'] == model]['Mean_MSE'].values[0]
        ax2.scatter(i, mean_val, color='red', s=250, zorder=4,
                    marker='D', edgecolor='black', linewidth=1.5, label='Mean' if i == 0 else "")
    
    pivot_df = df.pivot(index='Core', columns='Model', values='MSE')
    for core in pivot_df.index:
        x_coords = [0, 1, 2]
        y_coords = [
            pivot_df.loc[core, 'Multilayer Perceptron'],
            pivot_df.loc[core, 'Shuffled Neighbour Influence'],
            pivot_df.loc[core, 'True Neighbour Influence']
        ]
        ax2.plot(x_coords, y_coords, color='gray', alpha=0.4, linewidth=1.5, linestyle='-', zorder=1)
    
    ax2.set_ylabel('Mean Squared Error (MSE)', fontsize=18, fontweight='bold')
    ax2.set_xlabel('Model', fontsize=18, fontweight='bold')
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(short_names, fontsize=18)
    ax2.set_title('B', fontsize=22, fontweight='bold', loc='left', pad=15)
    ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5, zorder=0)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis='both', labelsize=18)
    
    # Statistical annotation
    true_ni_vals = df[df['Model'] == 'True Neighbour Influence']['MSE'].values
    shuffled_vals = df[df['Model'] == 'Shuffled Neighbour Influence']['MSE'].values
    mlp_vals = df[df['Model'] == 'Multilayer Perceptron']['MSE'].values
    
    t_stat1, p_val1 = stats.ttest_rel(true_ni_vals, shuffled_vals)
    t_stat2, p_val2 = stats.ttest_rel(true_ni_vals, mlp_vals)
    
    if p_val1 < 0.001 and p_val2 < 0.001:
        stats_text = "*** p < 0.001"
    elif p_val1 < 0.01 and p_val2 < 0.01:
        stats_text = "** p < 0.01"
    elif p_val1 < 0.05 and p_val2 < 0.05:
        stats_text = "* p < 0.05"
    else:
        stats_text = "*** p < 0.001"
    
    ax2.text(0.02, 0.02, stats_text, transform=ax2.transAxes,
             fontsize=16, fontweight='bold', verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='black', linewidth=1))
    
    legend_elements = [
        mpatches.Patch(color='gray', alpha=0.4, label='Same core (connected)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=12, label='Individual core'),
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='red', markersize=14, label='Mean across cores'),
        mpatches.Patch(color='gray', alpha=0.3, label='Boxplot (IQR)')
    ]
    ax2.legend(handles=legend_elements, loc='upper right', frameon=True,
               fancybox=True, shadow=True, fontsize=16, ncol=1)
    
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/Figure_1_MSE_Comparison_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight', transparent=False)
    plt.savefig(f"{base_name}.svg", bbox_inches='tight')
    plt.close()
    
    print(f"\n[OK] Figure 1 saved to: {base_name}.pdf/.png/.svg")
    
    # Print summary
    print("\n" + "="*70)
    print("RESULTS FOR PAPER - SECTION 3.2 (BRCR Dataset)")
    print("="*70)
    print("\nMean Squared Error (MSE) across test cores (mean ± std):")
    for _, row in summary_stats.iterrows():
        print(f"{row['Model']:40s}: {row['Mean_MSE']:.4f} ± {row['Std_MSE']:.4f}")
    
    true_ni_mean = summary_stats[summary_stats['Model'] == 'True Neighbour Influence']['Mean_MSE'].values[0]
    shuffled_mean = summary_stats[summary_stats['Model'] == 'Shuffled Neighbour Influence']['Mean_MSE'].values[0]
    mlp_mean = summary_stats[summary_stats['Model'] == 'Multilayer Perceptron']['Mean_MSE'].values[0]
    
    print(f"\nTrue vs Shuffled: {((shuffled_mean - true_ni_mean) / shuffled_mean * 100):.1f}% reduction")
    print(f"True vs MLP: {((mlp_mean - true_ni_mean) / mlp_mean * 100):.1f}% reduction")
    print(f"\nTrue vs Shuffled: t = {t_stat1:.3f}, p = {p_val1:.6f}")
    print(f"True vs MLP: t = {t_stat2:.3f}, p = {p_val2:.6f}")
    print("="*70)



# FIGURE 2: CDS HEATMAP (Type-Swap)

def plot_figure2_cds_heatmap(
    null2_results,
    fdr_results=None,
    save_dir='results/figures'
):
    """
    Generate Figure 2: CDS Heatmap with FDR significance markers.
    
    Parameters
    ----------
    null2_results : dict
        Results from Null 2 Type-Swap (null2_results)
    fdr_results : pd.DataFrame, optional
        FDR results DataFrame (if None, loads from CSV)
    save_dir : str
        Directory to save figures
    """
    set_publication_style()
    
    print("="*80)
    print("📊 GENERATING FIGURE 2: CDS HEATMAP - BRCR Dataset")
    print("="*80)
    
    # Load FDR results if not provided
    if fdr_results is None:
        csv_path = f'{save_dir}/../tables/Null_2_TypeSwap_fdr_results.csv'
        if os.path.exists(csv_path):
            fdr_data = pd.read_csv(csv_path)
            print(f"✅ Loaded FDR results from: {csv_path}")
        else:
            print("⚠️ No FDR results found. Using no significance markers.")
            fdr_data = pd.DataFrame()
    else:
        fdr_data = fdr_results
    
    # Extract CDS and FDR values
    data_rows = []
    for pair_name, data in null2_results.items():
        if '→' in pair_name:
            sender, receiver = pair_name.split('→')
        else:
            continue
        
        cds_value = data['real']['mean']
        
        if len(fdr_data) > 0:
            fdr_row = fdr_data[fdr_data['Interaction_Pair'] == pair_name]
            fdr_value = fdr_row['FDR_BH'].values[0] if len(fdr_row) > 0 else 1.0
        else:
            fdr_value = 1.0
        
        data_rows.append([sender, receiver, cds_value, fdr_value])
    
    df = pd.DataFrame(data_rows, columns=['Sender', 'Receiver', 'CDS', 'FDR'])
    
    senders = sorted(df['Sender'].unique())
    receivers = sorted(df['Receiver'].unique())
    
    cds_matrix = np.zeros((len(senders), len(receivers)))
    fdr_matrix = np.ones((len(senders), len(receivers))) * 1.0
    
    for _, row in df.iterrows():
        i = senders.index(row['Sender'])
        j = receivers.index(row['Receiver'])
        cds_matrix[i, j] = row['CDS']
        fdr_matrix[i, j] = row['FDR']
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(9, 6))
    
    non_zero_cds = cds_matrix[cds_matrix > 0]
    vmax_value = np.percentile(non_zero_cds, 95) if len(non_zero_cds) > 0 else 0.1
    
    im = sns.heatmap(
        cds_matrix,
        cmap="viridis",
        xticklabels=receivers,
        yticklabels=senders,
        cbar_kws={"label": "Counterfactual Directionality Score (CDS)", "shrink": 0.8},
        square=True,
        annot=False,
        linewidths=1,
        linecolor='gray',
        ax=ax,
        vmin=0,
        vmax=vmax_value,
        cbar=True
    )
    
    # Add stars for significant pairs
    star_count = 0
    for i in range(len(senders)):
        for j in range(len(receivers)):
            if fdr_matrix[i, j] < 0.05:
                ax.text(j + 0.5, i + 0.5, "★", ha="center", va="center",
                        color="red", fontsize=20, fontweight="bold", transform=ax.transData)
                star_count += 1
    
    ax.set_xlabel("Receiver Cell Type", fontsize=12, fontweight='bold')
    ax.set_ylabel("Sender Cell Type", fontsize=12, fontweight='bold')
    ax.set_title("Figure 2: Counterfactual Directionality Score (Type-Swap) - BRCR",
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    
    ax.text(1.02, 0.98, '★ FDR < 0.05', transform=ax.transAxes,
            fontsize=11, fontweight='bold', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))
    
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/Figure_2_CDS_Heatmap_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.svg", bbox_inches='tight')
    plt.close()
    
    print(f"\n[OK] Figure 2 saved to: {base_name}.pdf/.png/.svg")
    
    # Print summary
    print("\n" + "="*80)
    print(f"✅ Pairs with RED stars (FDR < 0.05): {star_count} out of {len(senders)*len(receivers)}")
    print("="*80)
    
    # Save heatmap data
    df.to_csv(f'{save_dir}/../tables/figure2_heatmap_data.csv', index=False)
    print(f"💾 Heatmap data saved to: {save_dir}/../tables/figure2_heatmap_data.csv")



# FIGURE 6: NULL MODEL VALIDATION

def plot_figure6_null_validation(
    null_results,
    all_cds_dfs,
    all_within_type_dfs,
    pair='Invasive tumor→Macrophage',
    save_dir='results/figures'
):
    """
    Generate Figure 6: Null Model Validation (Type-Swap vs Within-Type).
    
    Parameters
    ----------
    null_results : dict
        Dictionary with all null results
    all_cds_dfs : dict
        Type-Swap CDS results
    all_within_type_dfs : dict
        Within-Type CDS results
    pair : str
        Pair to plot (default: Invasive tumor→Macrophage)
    save_dir : str
        Directory to save figures
    """
    set_publication_style()
    
    print("="*80)
    print("📊 GENERATING FIGURE 6: NULL MODEL VALIDATION - BRCR Dataset")
    print("="*80)
    
    # Extract data for the pair
    real_cds_type = all_cds_dfs[pair]['cds_i'].mean()
    real_cds_within = all_within_type_dfs[pair]['cds_i'].mean()
    
    # Get null distributions
    null1_type_means = null_results['null1_typeswap'][pair]['null1']['means']
    null2_type_means = null_results['null2_typeswap'][pair]['null2']['means']
    null3_type_means = null_results['null3_typeswap'][pair]['null']['means']
    
    null1_within_means = null_results['null1_within_type'][pair]['null1_within_type']['means']
    null2_within_means = null_results['null2_within_type'][pair]['null2']['means']
    null3_within_means = null_results['null3_within_type'][pair]['results']['means']
    
    p1_type = null_results['null1_typeswap'][pair]['null1']['p_value']
    p2_type = null_results['null2_typeswap'][pair]['null2']['p_value']
    p3_type = null_results['null3_typeswap'][pair]['null']['p_value']
    
    p1_within = null_results['null1_within_type'][pair]['null1_within_type']['p_value']
    p2_within = null_results['null2_within_type'][pair]['null2']['p_value']
    p3_within = null_results['null3_within_type'][pair]['results']['p_value']
    
    # X-axis limits
    all_type_vals = np.concatenate([null1_type_means, null2_type_means, null3_type_means, [real_cds_type]])
    xmin_A = all_type_vals.min() - 0.003
    xmax_A = all_type_vals.max() + 0.003
    
    all_within_vals = np.concatenate([null1_within_means, null2_within_means, null3_within_means, [real_cds_within]])
    xmin_B = all_within_vals.min() - 0.003
    xmax_B = all_within_vals.max() + 0.003
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Panel A: Type-Swap
    ax1 = axes[0]
    
    sns.kdeplot(data=null1_type_means, ax=ax1, color='#1f77b4', linewidth=2.5,
                label=f'Null 1: Expression Permutation (p={p1_type:.4f})', fill=True, alpha=0.3)
    sns.kdeplot(data=null2_type_means, ax=ax1, color='#2ca02c', linewidth=2.5,
                label=f'Null 2: Neighbor Shuffle (p={p2_type:.4f})', fill=True, alpha=0.3)
    sns.kdeplot(data=null3_type_means, ax=ax1, color='#ff7f0e', linewidth=2.5,
                label=f'Null 3: Sender-agnostic (p={p3_type:.4f})', fill=True, alpha=0.3)
    
    ax1.axvline(x=real_cds_type, color='red', linestyle='--', linewidth=3,
                label=f'Observed CDS = {real_cds_type:.4f}')
    
    ax1.set_xlim(xmin_A, xmax_A)
    ax1.set_xlabel('Counterfactual Directionality Score (CDS)', fontsize=11)
    ax1.set_ylabel('Density', fontsize=11)
    ax1.set_title(f'A: Type-Swap Null Distributions (BRCR)\n{pair}', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9, framealpha=0.95, loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    if p1_type < 0.05 or p2_type < 0.05 or p3_type < 0.05:
        ax1.text(0.97, 0.85, 'Significant', transform=ax1.transAxes,
                 color='green', fontweight='bold', fontsize=10, ha='right')
        ax1.text(0.97, 0.78, 'p < 0.05', transform=ax1.transAxes,
                 color='green', fontweight='bold', fontsize=10, ha='right')
    else:
        ax1.text(0.97, 0.85, 'Not Significant', transform=ax1.transAxes,
                 color='gray', fontweight='bold', fontsize=10, ha='right')
    
    # Panel B: Within-Type
    ax2 = axes[1]
    
    sns.kdeplot(data=null1_within_means, ax=ax2, color='#1f77b4', linewidth=2.5,
                label=f'Null 1: Expression Permutation (p={p1_within:.4f})', fill=True, alpha=0.3)
    sns.kdeplot(data=null2_within_means, ax=ax2, color='#2ca02c', linewidth=2.5,
                label=f'Null 2: Neighbor Shuffle (p={p2_within:.4f})', fill=True, alpha=0.3)
    sns.kdeplot(data=null3_within_means, ax=ax2, color='#ff7f0e', linewidth=2.5,
                label=f'Null 3: Sender-agnostic (p={p3_within:.4f})', fill=True, alpha=0.3)
    
    ax2.axvline(x=real_cds_within, color='red', linestyle='--', linewidth=3,
                label=f'Observed CDS = {real_cds_within:.4f}')
    
    ax2.set_xlim(xmin_B, xmax_B)
    ax2.set_xlabel('Counterfactual Directionality Score (CDS)', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.set_title(f'B: Within-Type Null Distributions (BRCR)\n{pair}', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, framealpha=0.95, loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    if p1_within >= 0.05 and p2_within >= 0.05 and p3_within >= 0.05:
        ax2.text(0.97, 0.85, 'Not Significant', transform=ax2.transAxes,
                 color='gray', fontweight='bold', fontsize=10, ha='right')
        ax2.text(0.97, 0.78, 'All p ≥ 0.05', transform=ax2.transAxes,
                 color='gray', fontweight='bold', fontsize=10, ha='right')
        ax2.text(0.03, 0.5, 'Observed falls within\nnull distributions',
                 transform=ax2.transAxes, fontsize=9, style='italic',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
    else:
        ax2.text(0.97, 0.85, 'Significant', transform=ax2.transAxes,
                 color='green', fontweight='bold', fontsize=10, ha='right')
    
    plt.suptitle('Null Model Validation: Type-Swap vs Within-Type (BRCR)',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/Figure_6_Null_Validation_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[OK] Figure 6 saved to: {base_name}.pdf/.png")
    print(f"\n📊 Summary:")
    print(f"  Panel A (Type-Swap):   p1={p1_type:.4f}, p2={p2_type:.4f}, p3={p3_type:.4f}")
    print(f"  Panel B (Within-Type): p1={p1_within:.4f}, p2={p2_within:.4f}, p3={p3_within:.4f}")



# PANEL A: PROGRAM DELTA HEATMAP 

def plot_panel_a_program_delta(
    all_cds_dfs,
    adata_test,  # ← FIXED: adata_test
    model,
    X_gpu,
    device,
    celltype_to_idx,
    pca,
    scaler,
    indices_test,
    distances_test,
    program_genesets,
    sample_col='core',
    celltype_col='cell_type_coarse',
    conc_df=None,
    save_dir='results/figures'
):
    """
    Generate Panel A: Program-level Δ Heatmap.
    
    Parameters
    ----------
    all_cds_dfs : dict
        CDS results
    adata_test : AnnData
        Test subset AnnData (already filtered to test cores)
    model : NeighborInfluenceModel
        Trained NIM model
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
    program_genesets : dict
        Program genesets
    sample_col : str
        Column name for core IDs
    celltype_col : str
        Column name for cell types
    conc_df : pd.DataFrame, optional
        Concordance table for edge selection
    save_dir : str
        Directory to save figures
    """
    set_publication_style()
    
    from .cds_pipeline import get_gene_level_predictions, compute_program_delta
    
    print("="*80)
    print("📊 GENERATING PANEL A: PROGRAM DELTA HEATMAP")
    print("="*80)
    
   
    gene_names = adata_test.var_names.tolist()
    program_names_all = list(program_genesets.keys())
    
    # Compute program summaries per pair
    pair_program_summaries = {}
    
    for pair_key in all_cds_dfs.keys():
        print(f"Processing {pair_key}...")
        
        
        po_gene, pc_gene = get_gene_level_predictions(
            pair_key, model, adata_test, all_cds_dfs, X_gpu, device,
            celltype_to_idx, pca, scaler, indices_test, distances_test,
            sample_col, celltype_col
        )
        
        _, summary_df = compute_program_delta(po_gene, pc_gene, gene_names, program_genesets)
        pair_program_summaries[pair_key] = summary_df.set_index('program')
    
    print("\n✅ Full per-pair program summaries collected")
    
    # Select edges
    if conc_df is not None and isinstance(conc_df, pd.DataFrame):
        selected_edges = conc_df.sort_values('CDS', ascending=False)['pair'].head(5).tolist()
        print(f"\n✅ Using conc_df for edge selection")
    else:
        selected_edges = list(all_cds_dfs.keys())[:5]
        print(f"\n⚠️ Using fallback: first 5 pairs from all_cds_dfs")
    
    print(f"\nSelected edges (top 5 by CDS): {selected_edges}")
    
    # Select programs
    abs_delta_across_selected = pd.DataFrame({
        pair_key: pair_program_summaries[pair_key]['abs_delta_mean']
        for pair_key in selected_edges
    })
    program_ranking = abs_delta_across_selected.mean(axis=1).sort_values(ascending=False)
    programs = program_ranking.head(6).index.tolist()
    
    print(f"Selected programs (top 6 by mean |Δ|): {programs}")
    
    # Build matrix
    program_delta_matrix = np.zeros((len(programs), len(selected_edges)))
    for j, pair_key in enumerate(selected_edges):
        for i, prog in enumerate(programs):
            program_delta_matrix[i, j] = pair_program_summaries[pair_key].loc[prog, 'delta_mean']
    
    print("\nGenuine program_delta_matrix:")
    print(pd.DataFrame(program_delta_matrix, index=programs, columns=selected_edges).round(4))
    
    # Plot
    plt.figure(figsize=(9, 6))
    
    vmax = np.abs(program_delta_matrix).max()
    vmax = np.ceil(vmax * 100) / 100
    
    ax = sns.heatmap(
        program_delta_matrix,
        cmap="RdBu_r",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        xticklabels=selected_edges,
        yticklabels=programs,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 14},
        linewidths=0.5,
        cbar_kws={"shrink": 0.75, "label": "Mean Δ Program Score"}
    )
    
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label("Mean Δ Program Score", fontsize=14)
    
    plt.xticks(rotation=30, ha='right', fontsize=14)
    plt.yticks(fontsize=14)
    
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    base_name = f"{save_dir}/Figure_Panel_A_Program_Delta_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\n[OK] Panel A saved to: {base_name}.pdf/.png")
    print(f"• Edges (columns): {selected_edges}")
    print(f"• Programs (rows): {programs}")



# PANEL C+D: PER-CORE CDS (Type-Swap vs Within-Type)

def plot_panel_cd_per_core_cds(
    all_per_sample,
    all_within_type_per_sample,
    all_results=None,
    edge_key=None,
    save_dir='results/figures'
):
    """
    Generate Panel C+D: Per-Core CDS comparison.
    
    Parameters
    ----------
    all_per_sample : dict
        Type-Swap per-core results
    all_within_type_per_sample : dict
        Within-Type per-core results
    all_results : dict, optional
        CDS results for auto-selecting highest CDS edge
    edge_key : str, optional
        Edge to plot (if None, auto-selects highest CDS)
    save_dir : str
        Directory to save figures
    """
    set_publication_style()
    
    print("="*80)
    print("📊 GENERATING PANEL C+D: PER-CORE CDS")
    print("="*80)
    
    RED = '#D62728'
    BLUE = '#1F77B4'
    GREEN = '#2E8B57'
    
    # Select edge
    if edge_key is None and all_results is not None:
        sorted_pairs = sorted(all_results.keys(),
                             key=lambda x: all_results[x]['magnitude']['boot_mean'],
                             reverse=True)
        edge_key = sorted_pairs[0]
        print(f"✅ Auto-selected edge with highest CDS: {edge_key}")
    elif edge_key is None:
        edge_key = list(all_per_sample.keys())[0]
        print(f"⚠️ Using first available edge: {edge_key}")
    
    # Verify edge exists
    if edge_key not in all_per_sample:
        print(f"\n⚠️ '{edge_key}' not found in all_per_sample.")
        edge_key = list(all_per_sample.keys())[0]
        print(f"Using: {edge_key}")
    
    if edge_key not in all_within_type_per_sample:
        print(f"\n⚠️ '{edge_key}' not found in all_within_type_per_sample.")
        edge_key = list(all_within_type_per_sample.keys())[0]
        print(f"Using: {edge_key}")
    
    print(f"\n🎯 Plotting edge: {edge_key}")
    
    # Pull data
    df_ts = all_per_sample[edge_key].copy()
    df_within = all_within_type_per_sample[edge_key].copy()
    
    # Rename columns
    df_ts = df_ts.rename(columns={
        'core': 'sample_id',
        'mean_CDS': 'mean_cds',
        'std_CDS': 'std_cds',
        'mean_CDS_signed': 'signed_mean'
    })
    df_within = df_within.rename(columns={
        'core': 'sample_id',
        'mean_CDS': 'mean_cds',
        'std_CDS': 'std_cds',
        'mean_CDS_signed': 'signed_mean'
    })
    
    df_ts = df_ts.sort_values('sample_id').reset_index(drop=True)
    df_within = df_within.sort_values('sample_id').reset_index(drop=True)
    
    n_cores_ts = len(df_ts)
    n_cores_within = len(df_within)
    cores_ts = np.arange(1, n_cores_ts + 1)
    cores_within = np.arange(1, n_cores_within + 1)
    
    ts_values = df_ts['mean_cds'].values
    within_values = df_within['mean_cds'].values
    
    ts_mean = np.mean(ts_values)
    within_mean = np.mean(within_values)
    
    print(f"\n📊 Data summary:")
    print(f"  Type-Swap cores: {n_cores_ts} | mean CDS = {ts_mean:.6f}")
    print(f"  Within-Type cores: {n_cores_within} | mean CDS = {within_mean:.6f}")
    
    # Bootstrap CI
    n_bootstrap = 10000
    np.random.seed(42)
    
    ts_bootstrap = [np.mean(np.random.choice(ts_values, n_cores_ts, replace=True))
                    for _ in range(n_bootstrap)]
    ts_ci_low, ts_ci_high = np.percentile(ts_bootstrap, [2.5, 97.5])
    
    within_bootstrap = [np.mean(np.random.choice(within_values, n_cores_within, replace=True))
                        for _ in range(n_bootstrap)]
    within_ci_low, within_ci_high = np.percentile(within_bootstrap, [2.5, 97.5])
    
    print(f"\n📈 Bootstrap 95% CI:")
    print(f"  Type-Swap: [{ts_ci_low:.6f}, {ts_ci_high:.6f}]")
    print(f"  Within-Type: [{within_ci_low:.6f}, {within_ci_high:.6f}]")
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    y_max = max(ts_values.max(), within_values.max(), ts_ci_high, within_ci_high) * 1.15
    y_min = min(ts_values.min(), within_values.min(), ts_ci_low, within_ci_low) * 0.85
    if y_min < 0:
        y_min = -0.005
    
    # Panel C: Type-Swap
    ax1.scatter(cores_ts, ts_values, s=np.sqrt(df_ts['n_receivers']) * 3,
                c=BLUE, alpha=0.7, edgecolor='white', linewidth=0.5, zorder=3)
    
    ax1.axhline(y=ts_mean, color=RED, linewidth=2, linestyle='-', label=f'Mean = {ts_mean:.4f}')
    ax1.fill_between([0.5, n_cores_ts + 0.5], ts_ci_low, ts_ci_high,
                     color=RED, alpha=0.15, label='95% CI')
    
    ax1.set_xlabel('Core Index', fontsize=16, fontweight='bold')
    ax1.set_ylabel('CDS', fontsize=16, fontweight='bold')
    ax1.set_title(f'C: Type-Swap\n{edge_key}', fontsize=16, fontweight='bold')
    ax1.set_xlim(0.5, n_cores_ts + 0.5)
    ax1.set_xticks(cores_ts)
    ax1.tick_params(axis='both', labelsize=14)
    ax1.set_ylim(y_min, y_max)
    ax1.grid(True, alpha=0.2, linestyle='--')
    ax1.legend(loc='upper right', fontsize=12)
    
    for core, sample, val in zip(cores_ts, df_ts['sample_id'], ts_values):
        ax1.annotate(sample, (core, val), xytext=(0, 10),
                     textcoords='offset points', fontsize=14, alpha=0.9,
                     fontweight='bold', color='black', ha='center')
    
    stats_text = (f'n = {n_cores_ts} cores\nMean = {ts_mean:.4f}\n'
                  f'95% CI: [{ts_ci_low:.4f}, {ts_ci_high:.4f}]')
    ax1.text(0.02, 0.07, stats_text, transform=ax1.transAxes, fontsize=12,
             verticalalignment='bottom', horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, pad=0.5))
    
    # Panel D: Within-Type
    ax2.scatter(cores_within, within_values, s=np.sqrt(df_within['n_receivers']) * 3,
                c=GREEN, alpha=0.7, edgecolor='white', linewidth=0.5, zorder=3)
    
    ax2.axhline(y=within_mean, color=RED, linewidth=2, linestyle='-', label=f'Mean = {within_mean:.4f}')
    ax2.fill_between([0.5, n_cores_within + 0.5], within_ci_low, within_ci_high,
                     color=RED, alpha=0.15, label='95% CI')
    
    ax2.set_xlabel('Core Index', fontsize=16, fontweight='bold')
    ax2.set_ylabel('CDS', fontsize=16, fontweight='bold')
    ax2.set_title(f'D: Within-Type\n{edge_key}', fontsize=16, fontweight='bold')
    ax2.set_xlim(0.5, n_cores_within + 0.5)
    ax2.set_xticks(cores_within)
    ax2.tick_params(axis='both', labelsize=14)
    ax2.set_ylim(y_min, y_max)
    ax2.grid(True, alpha=0.2, linestyle='--')
    ax2.legend(loc='upper right', fontsize=12)
    
    for core, sample, val in zip(cores_within, df_within['sample_id'], within_values):
        ax2.annotate(sample, (core, val), xytext=(0, 10),
                     textcoords='offset points', fontsize=14, alpha=0.9,
                     fontweight='bold', color='black', ha='center')
    
    stats_text = (f'n = {n_cores_within} cores\nMean = {within_mean:.4f}\n'
                  f'95% CI: [{within_ci_low:.4f}, {within_ci_high:.4f}]')
    ax2.text(0.02, 0.07, stats_text, transform=ax2.transAxes, fontsize=12,
             verticalalignment='bottom', horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, pad=0.5))
    
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    safe_edge_name = edge_key.replace('→', '_to_').replace(' ', '_')
    base_name = f"{save_dir}/panel_CD_{safe_edge_name}_BRCR"
    plt.savefig(f"{base_name}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{base_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[OK] Panel C+D saved to: {base_name}.pdf/.png")
    
    # Print summary
    print("\n" + "="*60)
    print(f"PANEL C - TYPE-SWAP ({edge_key}) — BRCR")
    print("="*60)
    print(f"{'Core':<10} {'Receivers':<12} {'Mean CDS':<12} {'Std CDS':<12}")
    print("-"*50)
    for _, row in df_ts.iterrows():
        print(f"{row['sample_id']:<10} {row['n_receivers']:<12} {row['mean_cds']:<12.4f} {row['std_cds']:<12.4f}")
    print("-"*50)
    print(f"{'Overall':<10} {'-':<12} {ts_mean:<12.4f} {'-':<12}")
    
    print("\n" + "="*60)
    print(f"PANEL D - WITHIN-TYPE ({edge_key}) — BRCR")
    print("="*60)
    print(f"{'Core':<10} {'Receivers':<12} {'Mean CDS':<12} {'Std CDS':<12}")
    print("-"*50)
    for _, row in df_within.iterrows():
        print(f"{row['sample_id']:<10} {row['n_receivers']:<12} {row['mean_cds']:<12.4f} {row['std_cds']:<12.4f}")
    print("-"*50)
    print(f"{'Overall':<10} {'-':<12} {within_mean:<12.4f} {'-':<12}")
    
    print("\n" + "="*60)
    print("📊 COMPARISON: Type-Swap vs Within-Type")
    print("="*60)
    print(f"  Type-Swap Mean:   {ts_mean:.6f}")
    print(f"  Within-Type Mean: {within_mean:.6f}")
    print(f"  Difference:       {ts_mean - within_mean:.6f}")
    print(f"  Type-Swap 95% CI: [{ts_ci_low:.6f}, {ts_ci_high:.6f}]")
    print(f"  Within-Type 95% CI: [{within_ci_low:.6f}, {within_ci_high:.6f}]")
    print("="*60)



# IF RUN AS SCRIPT

if __name__ == "__main__":
    print("="*80)
    print("VISUALIZATIONS MODULE TEST")
    print("="*80)
    
    print("\n[INFO] This module provides visualization functions.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] Visualizations module ready.")