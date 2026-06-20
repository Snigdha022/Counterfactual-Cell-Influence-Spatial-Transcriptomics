
# train.py — Model Training Functions for NIM
# This module provides functions for training the Neighbor
# Influence Model (NIM) on spatial transcriptomics data.
#
# It includes:
#   - Training loop with early stopping
#   - Validation monitoring
#   - Model checkpointing
#   - Learning rate scheduling


import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.neighbors import NearestNeighbors
import time
import os

from .model import create_model
from .utils import _batch_softmax_weights



# AGGREGATE NEIGHBORS

def aggregate_neighbors_state(state_X, neighbors_idx, neighbors_dist, temperature=1.0):
    """
    Aggregate neighbor states using softmax weights based on distance.
    
    Parameters
    ----------
    state_X : np.ndarray
        Cell state matrix of shape (n_cells, n_features)
    neighbors_idx : np.ndarray
        Neighbor indices of shape (n_cells, k)
    neighbors_dist : np.ndarray
        Distances to neighbors of shape (n_cells, k)
    temperature : float, optional
        Temperature for softmax weighting (default: 1.0)
    
    Returns
    -------
    np.ndarray
        Aggregated neighbor states of shape (n_cells, n_features)
    """
    n_cells, k = neighbors_idx.shape
    n_features = state_X.shape[1]
    neigh_agg = np.zeros((n_cells, n_features), dtype=np.float32)
    
    # Compute softmax weights from distances
    logits = -neighbors_dist / float(temperature)
    maxl = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - maxl)
    weights = exp / (exp.sum(axis=1, keepdims=True) + 1e-12)
    
    # Weighted aggregation
    for i in range(n_cells):
        idx = neighbors_idx[i]
        neigh_agg[i] = (weights[i][:, None] * state_X[idx]).sum(axis=0)
    
    return neigh_agg


# PREPARE TRAINING DATA

def prepare_training_data(adata, train_cores, val_cores, test_cores, k=20):
    """
    Prepare data for model training.
    
    Parameters
    ----------
    adata : AnnData
        Preprocessed AnnData object with 'X_state_pca' in obsm
    train_cores : list
        Core IDs for training
    val_cores : list
        Core IDs for validation
    test_cores : list
        Core IDs for testing
    k : int, optional
        Number of nearest neighbors (default: 20)
    
    Returns
    -------
    dict
        Dictionary containing all training-ready data:
        - X_state: Scaled cell states (train+val)
        - coords: Spatial coordinates (train+val)
        - recv_type_idx: Cell type indices (train+val)
        - train_idx: Training indices within combined set
        - val_idx: Validation indices within combined set
        - scaler: Fitted StandardScaler
        - label_encoder: Fitted LabelEncoder
        - neigh_agg: Aggregated neighbor states
    """
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    
    print("="*80)
    print("PREPARING TRAINING DATA")
    print("="*80)
    
    # Extract cell states (PCA-reduced)
    X_state_full = adata.obsm["X_state_pca"].astype(np.float32)
    
    # Create masks for splits
    train_mask = adata.obs['core'].isin(train_cores)
    val_mask = adata.obs['core'].isin(val_cores)
    test_mask = adata.obs['core'].isin(test_cores)
    
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]
    
    print(f"Training cells: {len(train_idx):,}")
    print(f"Validation cells: {len(val_idx):,}")
    print(f"Testing cells: {len(test_idx):,}")
    
    # Combine train and val for state
    all_train_val_idx = np.concatenate([train_idx, val_idx])
    X_state = X_state_full[all_train_val_idx]
    
    # Coordinates (spatial)
    coords_full = adata.obs[['x_centroid', 'y_centroid']].values
    coords = coords_full[all_train_val_idx]
    
    # Cell type labels
    le = LabelEncoder()
    recv_type_idx_full = le.fit_transform(adata.obs["cell_type_coarse"].values)
    recv_type_idx = recv_type_idx_full[all_train_val_idx]
    
    # Create local indices for train and val within combined set
    train_idx_sub = np.arange(len(train_idx))
    val_idx_sub = np.arange(len(train_idx), len(train_idx) + len(val_idx))
    
    # Scale features
    scaler = StandardScaler()
    X_state_scaled = scaler.fit_transform(X_state)
    
    print(f"\nScaled features: {X_state_scaled.shape}")
    print(f"Feature dimension: {X_state_scaled.shape[1]}")
    
    # KNN aggregation
    print(f"\nComputing KNN with k={k}...")
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
    distances, indices = nbrs.kneighbors(coords)
    neighbors_idx = indices[:, 1:]
    neighbors_dist = distances[:, 1:]
    
    # Aggregate neighbors
    print("Aggregating neighbors...")
    neigh_agg = aggregate_neighbors_state(
        X_state_scaled, neighbors_idx, neighbors_dist, temperature=1.0
    )
    
    print(f"Neighbor aggregation complete: {neigh_agg.shape}")
    
    return {
        'X_state': X_state_scaled,
        'coords': coords,
        'recv_type_idx': recv_type_idx,
        'train_idx': train_idx_sub,
        'val_idx': val_idx_sub,
        'test_idx': test_idx,
        'scaler': scaler,
        'label_encoder': le,
        'neigh_agg': neigh_agg,
        'k': k,
        'temperature': 1.0
    }



# TRAIN MODEL

def train_model(
    state_X,
    neigh_agg,
    recv_type_idx,
    train_idx,
    val_idx,
    device='cuda',
    lr=3e-4,
    weight_decay=1e-4,
    batch_size=1024,
    max_epochs=100,
    early_stop_patience=15,
    model_config=None
):
    """
    Train the Neighbor Influence Model.
    
    Parameters
    ----------
    state_X : np.ndarray
        Scaled cell states of shape (n_cells, n_features)
    neigh_agg : np.ndarray
        Aggregated neighbor states of shape (n_cells, n_features)
    recv_type_idx : np.ndarray
        Cell type indices of shape (n_cells,)
    train_idx : np.ndarray
        Training indices
    val_idx : np.ndarray
        Validation indices
    device : str, optional
        Device to use ('cuda' or 'cpu')
    lr : float, optional
        Learning rate (default: 3e-4)
    weight_decay : float, optional
        Weight decay for optimizer (default: 1e-4)
    batch_size : int, optional
        Batch size for training (default: 1024)
    max_epochs : int, optional
        Maximum number of epochs (default: 100)
    early_stop_patience : int, optional
        Patience for early stopping (default: 15)
    model_config : dict, optional
        Model configuration dictionary
    
    Returns
    -------
    tuple : (model, best_val_loss, train_losses, val_losses)
        Trained model, best validation loss, and loss histories.
    """
    print("\n" + "="*80)
    print("TRAINING NEIGHBOR INFLUENCE MODEL")
    print("="*80)
    
    # Determine device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available. Using CPU.")
        device = 'cpu'
    print(f"Using device: {device}")
    
    # Get model parameters
    n_features = state_X.shape[1]
    type_card = int(recv_type_idx.max()) + 1
    
    # Create model
    if model_config is None:
        model_config = {}
    model_config.update({
        'n_features': n_features,
        'type_cardinality': type_card
    })
    model = create_model(**model_config).to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer and loss
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.HuberLoss(delta=1.0)  # Robust to outliers
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Move data to device
    state_X_t = torch.tensor(state_X, dtype=torch.float32, device=device)
    neigh_agg_t = torch.tensor(neigh_agg, dtype=torch.float32, device=device)
    recv_type_idx_t = torch.tensor(recv_type_idx, dtype=torch.long, device=device)
    
    # Training loop
    best_val = np.inf
    best_state = None
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    
    print("\nStarting training...")
    print("-"*60)
    
    for epoch in range(max_epochs):
        # Training phase
        model.train()
        perm = np.random.permutation(len(train_idx))
        train_loss_sum = 0
        n_batches = 0
        
        for i in range(0, len(train_idx), batch_size):
            batch_idx = train_idx[perm[i:i + batch_size]]
            
            # Forward pass
            pred = model.forward_batch(neigh_agg_t[batch_idx], recv_type_idx_t[batch_idx])
            loss = criterion(pred, state_X_t[batch_idx])
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss_sum += loss.item()
            n_batches += 1
        
        train_loss = train_loss_sum / n_batches
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            pred_val = model.forward_batch(neigh_agg_t[val_idx], recv_type_idx_t[val_idx])
            val_loss = criterion(pred_val, state_X_t[val_idx]).item()
        val_losses.append(val_loss)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Early stopping check
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Progress logging
        if epoch % 5 == 0 or epoch == max_epochs - 1:
            print(f"Epoch {epoch:3d}/{max_epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"Best: {best_val:.6f} | "
                  f"Patience: {patience_counter}")
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    print("\n" + "="*80)
    print(f"TRAINING COMPLETE")
    print("="*80)
    print(f"Best validation loss: {best_val:.6f}")
    print(f"Total epochs: {len(train_losses)}")
    
    return model, best_val, train_losses, val_losses


# SAVE MODEL

def save_model(
    model,
    scaler,
    label_encoder,
    train_cores,
    val_cores,
    test_cores,
    train_idx,
    val_idx,
    test_idx,
    k,
    temperature=1.0,
    save_path='models/NIM_trained_model.pt'
):
    """
    Save trained model with all necessary metadata.
    
    Parameters
    ----------
    model : NeighborInfluenceModel
        Trained model
    scaler : StandardScaler
        Fitted StandardScaler
    label_encoder : LabelEncoder
        Fitted LabelEncoder
    train_cores : list
        Training core IDs
    val_cores : list
        Validation core IDs
    test_cores : list
        Testing core IDs
    train_idx : np.ndarray
        Training indices
    val_idx : np.ndarray
        Validation indices
    test_idx : np.ndarray
        Testing indices
    k : int
        Number of neighbors used
    temperature : float
        Temperature used for softmax
    save_path : str
        Path to save the model
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'label_encoder': label_encoder,
        'model_config': {
            'n_features': model.input_fc.in_features,
            'type_cardinality': model.type_emb.num_embeddings
        },
        'split': {
            'train_cores': train_cores,
            'val_cores': val_cores,
            'test_cores': test_cores,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx
        },
        'knn_config': {
            'k': k,
            'temperature': temperature
        }
    }, save_path)
    
    print(f"\n[OK] Model saved to: {save_path}")



# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Quick test to verify training pipeline.
    """
    print("="*80)
    print("TRAINING PIPELINE TEST")
    print("="*80)
    
    # This is a placeholder - actual training requires real data
    print("\n[INFO] This script requires data from preprocessing.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    print("\n[SKIP] Training test completed.")