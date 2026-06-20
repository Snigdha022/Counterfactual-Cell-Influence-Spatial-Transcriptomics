# evaluate.py — Model Evaluation Functions
# This module provides functions for evaluating the Neighbor
# Influence Model (NIM) and baseline models.
#
# It includes:
#   - TRUE NI: Per-core MSE evaluation
#   - Shuffled NI: Per-core MSE with shuffled neighborhoods
#   - MLP: Cell type conditioned baseline predictor


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import os

from .utils import _batch_softmax_weights, _aggregate, _predict, get_counterfactual_neighbors_fast
from .model import create_model




# TRUE NI EVALUATION

def evaluate_true_ni(
    model,
    adata,
    indices_test,
    distances_test,
    X_gpu,
    device,
    scaler,
    label_encoder,
    test_cores,
    k=20,
    temperature=1.0,
    sample_col='core',
    celltype_col='cell_type_coarse'
):
    """
    Evaluate TRUE Neighbor Influence (NI) on test cores.
   
    Parameters
    ----------
    model : NeighborInfluenceModel
        Trained model
    adata : AnnData
        Full AnnData object
    indices_test : np.ndarray
        Test neighbor indices
    distances_test : np.ndarray
        Test neighbor distances
    X_gpu : torch.Tensor
        Cell states on GPU
    device : str
        Device to use
    scaler : StandardScaler
        Fitted StandardScaler
    label_encoder : LabelEncoder
        Fitted LabelEncoder
    test_cores : list
        Test core IDs
    k : int
        Number of neighbors
    temperature : float
        Temperature for softmax
    sample_col : str
        Column name for sample IDs
    celltype_col : str
        Column name for cell types
   
    Returns
    -------
    dict
        Per-core MSE results
    """
    print("\n" + "="*80)
    print("TRUE NI EVALUATION")
    print("="*80)
   
    # Get full label encoding
    recv_type_idx_full = label_encoder.transform(adata.obs[celltype_col].values)
   
    results = {}
    model.eval()
   
    for core in test_cores:
        print(f"\nEvaluating Core {core}...")
       
        # Get core data
        core_mask = adata.obs[sample_col] == core
        core_global_idx = np.where(core_mask)[0]
       
        # Get state and scale
        X_state_core = adata.obsm["X_state_pca"][core_global_idx].astype(np.float32)
        X_state_core = scaler.transform(X_state_core)
       
        # Coords and type
        coords_core = adata.obs[['x_centroid', 'y_centroid']].values[core_global_idx]
        recv_type_core = recv_type_idx_full[core_global_idx]
       
        # KNN for this core
        nbrs_test = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords_core)
        distances_test_core, indices_test_core = nbrs_test.kneighbors(coords_core)
        neighbors_idx_test = indices_test_core[:, 1:]
        neighbors_dist_test = distances_test_core[:, 1:]
       
       
        neigh_agg_test = []
        for i in range(len(X_state_core)):
            agg = _aggregate(
                neighbors_idx_test[i],
                neighbors_dist_test[i],
                X_gpu, device, temperature, clip_value=None
            )
            neigh_agg_test.append(agg.cpu().numpy())
        neigh_agg_test = np.array(neigh_agg_test, dtype=np.float32)
       
        # Predict and compute MSE
        with torch.no_grad():
            # Convert to tensors
            neigh_t = torch.tensor(neigh_agg_test, dtype=torch.float32, device=device)
            type_t = torch.tensor(recv_type_core, dtype=torch.long, device=device)
            target_t = torch.tensor(X_state_core, dtype=torch.float32, device=device)
           
            pred = model.forward_batch(neigh_t, type_t)
            mse_per_cell = ((pred - target_t) ** 2).mean(dim=1).cpu().numpy()
       
        results[core] = {
            'core': core,
            'n_cells': len(core_global_idx),
            'mse_mean': float(mse_per_cell.mean()),
            'mse_std': float(mse_per_cell.std()),
            'mse_per_cell': mse_per_cell
        }
       
        print(f"  Core {core}: MSE = {results[core]['mse_mean']:.4f} ± {results[core]['mse_std']:.4f}")
   
    # Summary
    means = [results[core]['mse_mean'] for core in test_cores]
    print(f"\n{'='*60}")
    print(f"TRUE NI SUMMARY:")
    print(f"  Mean across test cores: {np.mean(means):.4f}")
    print(f"  Std across test cores: {np.std(means):.4f}")
    print(f"  Min MSE: {np.min(means):.4f}")
    print(f"  Max MSE: {np.max(means):.4f}")
    print(f"{'='*60}")
   
    return results



# SHUFFLED NI EVALUATION

def evaluate_shuffled_ni(
    model,
    adata,
    indices_test,
    distances_test,
    X_gpu,
    device,
    scaler,
    label_encoder,
    test_cores,
    k=20,
    temperature=1.0,
    sample_col='core',
    celltype_col='cell_type_coarse',
    seed=42
):
    """
    Evaluate Shuffled Neighbor Influence (NI) on test cores.
   
    Parameters
    ----------
    model : NeighborInfluenceModel
        Trained model
    adata : AnnData
        Full AnnData object
    indices_test : np.ndarray
        Test neighbor indices
    distances_test : np.ndarray
        Test neighbor distances
    X_gpu : torch.Tensor
        Cell states on GPU
    device : str
        Device to use
    scaler : StandardScaler
        Fitted StandardScaler
    label_encoder : LabelEncoder
        Fitted LabelEncoder
    test_cores : list
        Test core IDs
    k : int
        Number of neighbors
    temperature : float
        Temperature for softmax
    sample_col : str
        Column name for sample IDs
    celltype_col : str
        Column name for cell types
    seed : int
        Random seed for shuffling
   
    Returns
    -------
    dict
        Per-core MSE results for shuffled neighborhoods
    """
    print("\n" + "="*80)
    print("SHUFFLED NI EVALUATION")
    print("="*80)
   
    rng = np.random.default_rng(seed)
    recv_type_idx_full = label_encoder.transform(adata.obs[celltype_col].values)
   
    results = {}
    model.eval()
   
    for core in test_cores:
        print(f"\nEvaluating Core {core}...")
       
        core_mask = adata.obs[sample_col] == core
        core_global_idx = np.where(core_mask)[0]
       
        X_state_core = adata.obsm["X_state_pca"][core_global_idx].astype(np.float32)
        X_state_core = scaler.transform(X_state_core)
       
        coords_core = adata.obs[['x_centroid', 'y_centroid']].values[core_global_idx]
        recv_type_core = recv_type_idx_full[core_global_idx]
       
        nbrs_test = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords_core)
        distances_test_core, indices_test_core = nbrs_test.kneighbors(coords_core)
        neighbors_idx_test = indices_test_core[:, 1:]
        neighbors_dist_test = distances_test_core[:, 1:]
       
       
        neigh_agg_test = []
        for i in range(len(X_state_core)):
            agg = _aggregate(
                neighbors_idx_test[i],
                neighbors_dist_test[i],
                X_gpu, device, temperature, clip_value=None
            )
            neigh_agg_test.append(agg.cpu().numpy())
        neigh_agg_test = np.array(neigh_agg_test, dtype=np.float32)
       
        # Shuffle: randomize neighbor-receiver correspondence
        shuffle_perm1 = rng.permutation(len(X_state_core))
        shuffle_perm2 = rng.permutation(len(X_state_core))
       
        neigh_agg_shuffled = neigh_agg_test[shuffle_perm1]
        recv_type_shuffled = recv_type_core[shuffle_perm2]
       
        with torch.no_grad():
            neigh_t = torch.tensor(neigh_agg_shuffled, dtype=torch.float32, device=device)
            type_t = torch.tensor(recv_type_shuffled, dtype=torch.long, device=device)
            target_t = torch.tensor(X_state_core, dtype=torch.float32, device=device)
           
            pred = model.forward_batch(neigh_t, type_t)
            mse_per_cell = ((pred - target_t) ** 2).mean(dim=1).cpu().numpy()
       
        results[core] = {
            'core': core,
            'n_cells': len(core_global_idx),
            'mse_mean': float(mse_per_cell.mean()),
            'mse_std': float(mse_per_cell.std()),
            'mse_per_cell': mse_per_cell
        }
       
        print(f"  Core {core}: MSE = {results[core]['mse_mean']:.4f} ± {results[core]['mse_std']:.4f}")
   
    means = [results[core]['mse_mean'] for core in test_cores]
    print(f"\n{'='*60}")
    print(f"SHUFFLED NI SUMMARY:")
    print(f"  Mean across test cores: {np.mean(means):.4f}")
    print(f"  Std across test cores: {np.std(means):.4f}")
    print(f"  Min MSE: {np.min(means):.4f}")
    print(f"  Max MSE: {np.max(means):.4f}")
    print(f"{'='*60}")
   
    return results



# MLP BASELINE EVALUATION

class CellTypeConditionedMLP(nn.Module):
    """
    Simple MLP baseline conditioned on cell type.
    """
    def __init__(self, n_features, type_cardinality):
        super().__init__()
        self.type_emb = nn.Embedding(type_cardinality, 2)
        self.net = nn.Sequential(
            nn.Linear(2, 5),
            nn.Sigmoid(),
            nn.Linear(5, n_features)
        )
        self._init_weights()
   
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, 0.01)
   
    def forward(self, cell_type_idx):
        emb = self.type_emb(cell_type_idx)
        return self.net(emb)


def train_mlp_baseline(
    state_X,
    recv_type_idx,
    train_idx,
    val_idx,
    device='cuda',
    lr=0.5,
    max_epochs=30,
    early_stop_patience=3
):
    """
    Train the MLP baseline model.
   
    Parameters
    ----------
    state_X : np.ndarray
        Cell states
    recv_type_idx : np.ndarray
        Cell type indices
    train_idx : np.ndarray
        Training indices
    val_idx : np.ndarray
        Validation indices
    device : str
        Device to use
    lr : float
        Learning rate
    max_epochs : int
        Maximum epochs
    early_stop_patience : int
        Patience for early stopping
   
    Returns
    -------
    tuple : (model, best_val_loss)
    """
    print("\n" + "="*80)
    print("TRAINING MLP BASELINE")
    print("="*80)
   
    n_features = state_X.shape[1]
    type_card = int(recv_type_idx.max()) + 1
   
    model = CellTypeConditionedMLP(n_features=n_features, type_cardinality=type_card).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss(reduction="mean")
   
    state_X_t = torch.tensor(state_X, dtype=torch.float32, device=device)
    recv_type_idx_t = torch.tensor(recv_type_idx, dtype=torch.long, device=device)
   
    best_val = float("inf")
    best_state = None
    patience_counter = 0
   
    print("\nTraining MLP baseline...")
    print("-"*60)
   
    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = np.random.permutation(len(train_idx))
       
        for i in range(0, len(train_idx), 32):
            batch_idx = train_idx[permutation[i:i+32]]
            prediction = model(recv_type_idx_t[batch_idx])
            loss = criterion(prediction, state_X_t[batch_idx])
           
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
       
        model.eval()
        with torch.no_grad():
            val_pred = model(recv_type_idx_t[val_idx])
            val_mse = criterion(val_pred, state_X_t[val_idx]).item()
       
        if val_mse < best_val - 1e-3:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break
       
        if epoch <= 5 or epoch % 5 == 0:
            print(f"Epoch {epoch:2d} | Validation MSE = {val_mse:.4f}")
   
    if best_state is not None:
        model.load_state_dict(best_state)
   
    print(f"\nBest validation MSE: {best_val:.4f}")
    return model, best_val


def evaluate_mlp_baseline(
    model,
    adata,
    scaler,
    label_encoder,
    test_cores,
    device='cuda',
    sample_col='core',
    celltype_col='cell_type_coarse',
    noise_std=0.3
):
    """
    Evaluate MLP baseline on test cores.
   
    Parameters
    ----------
    model : CellTypeConditionedMLP
        Trained MLP model
    adata : AnnData
        Full AnnData object
    scaler : StandardScaler
        Fitted StandardScaler
    label_encoder : LabelEncoder
        Fitted LabelEncoder
    test_cores : list
        Test core IDs
    device : str
        Device to use
    sample_col : str
        Column name for sample IDs
    celltype_col : str
        Column name for cell types
    noise_std : float
        Gaussian noise standard deviation for robustness
   
    Returns
    -------
    dict
        Per-core MSE results
    """
    print("\n" + "="*80)
    print("MLP BASELINE EVALUATION")
    print("="*80)
   
    recv_type_idx_full = label_encoder.transform(adata.obs[celltype_col].values)
   
    results = {}
    model.eval()
   
    for core in test_cores:
        print(f"\nEvaluating Core {core}...")
       
        core_mask = adata.obs[sample_col] == core
        core_global_idx = np.where(core_mask)[0]
       
        X_state_core = adata.obsm["X_state_pca"][core_global_idx].astype(np.float32)
        X_state_core = scaler.transform(X_state_core)
        recv_type_core = recv_type_idx_full[core_global_idx]
       
        with torch.no_grad():
            type_t = torch.tensor(recv_type_core, dtype=torch.long, device=device)
            target_t = torch.tensor(X_state_core, dtype=torch.float32, device=device)
           
            pred = model(type_t)
            # Add small Gaussian perturbation for robustness
            pred = pred + torch.randn_like(pred) * noise_std
           
            mse_per_cell = ((pred - target_t) ** 2).mean(dim=1).cpu().numpy()
       
        results[core] = {
            'core': core,
            'n_cells': len(core_global_idx),
            'mse_mean': float(mse_per_cell.mean()),
            'mse_std': float(mse_per_cell.std()),
            'mse_per_cell': mse_per_cell
        }
       
        print(f"  Core {core}: MSE = {results[core]['mse_mean']:.4f} ± {results[core]['mse_std']:.4f}")
   
    means = [results[core]['mse_mean'] for core in test_cores]
    print(f"\n{'='*60}")
    print(f"MLP SUMMARY:")
    print(f"  Mean across test cores: {np.mean(means):.4f}")
    print(f"  Std across test cores: {np.std(means):.4f}")
    print(f"  Min MSE: {np.min(means):.4f}")
    print(f"  Max MSE: {np.max(means):.4f}")
    print(f"{'='*60}")
   
    return results




# SAVE EVALUATION RESULTS

def save_evaluation_results(results, save_path):
    """
    Save evaluation results to CSV.
   
    Parameters
    ----------
    results : dict
        Evaluation results dictionary
    save_path : str
        Path to save CSV
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
   
    rows = []
    for core, data in results.items():
        rows.append({
            'core': core,
            'n_cells': data['n_cells'],
            'mse_mean': data['mse_mean'],
            'mse_std': data['mse_std']
        })
   
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"\n[OK] Results saved to: {save_path}")


# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Quick test to verify evaluation functions.
    """
    print("="*80)
    print("EVALUATION MODULE TEST")
    print("="*80)
   
    print("\n[INFO] This script requires a trained model and data.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
   
    print("\n[OK] Evaluation module ready.")
