
# model.py — Neighbor Influence Model (NIM) Architecture
# This module defines the Neighbor Influence Model (NIM) used
# to predict cell states based on spatial neighborhood context.
#
# The model takes:
#   1. Aggregated neighbor states (from spatial KNN)
#   2. Receiver cell type information
#
# And predicts the receiver cell's state.


import torch
import torch.nn as nn
import torch.nn.functional as F


class NeighborInfluenceModel(nn.Module):
    """
    Neighbor Influence Model (NIM) for spatial transcriptomics.
    
    The model learns how neighboring cells influence a receiver cell's
    state. It uses:
        - A multi-layer perceptron (MLP) to process neighbor information
        - Cell type embeddings for conditional modulation
        - Residual connections for stable gradient flow
        - GELU activation for non-linearities
    
    Parameters
    ----------
    n_features : int
        Dimensionality of cell state features (PCA components)
    type_cardinality : int
        Number of distinct cell types
    type_emb_dim : int, optional
        Dimension of cell type embeddings (default: 64)
    hidden_dim : int, optional
        Hidden layer dimension (default: 512)
    num_hidden_layers : int, optional
        Number of hidden layers (default: 3)
    dropout : float, optional
        Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        n_features: int,
        type_cardinality: int,
        type_emb_dim: int = 64,
        hidden_dim: int = 512,
        num_hidden_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Input normalization
        self.input_bn = nn.BatchNorm1d(n_features)
        
        # Input projection
        self.input_fc = nn.Linear(n_features, hidden_dim)
        
        # Hidden layers with residual connections
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers)
        ])
        self.layernorms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_hidden_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        
        # Cell type conditioning (gating mechanism)
        self.type_emb = nn.Embedding(
            num_embeddings=type_cardinality,
            embedding_dim=type_emb_dim
        )
        self.type_proj = nn.Linear(type_emb_dim, hidden_dim)
        
        # Output projection
        self.head = nn.Linear(hidden_dim, n_features)
        
        # Activation function
        self.act = nn.GELU()
        
        # Initialize weights for better convergence
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier/Glorot initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward_batch(self, neigh_matrix: torch.Tensor, recv_type_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for batched inference.
        
        Parameters
        ----------
        neigh_matrix : torch.Tensor
            Aggregated neighbor states of shape (batch_size, n_features)
        recv_type_idx : torch.Tensor
            Receiver cell type indices of shape (batch_size,)
        
        Returns
        -------
        torch.Tensor
            Predicted cell states of shape (batch_size, n_features)
        """
        # Input normalization
        h = self.input_bn(neigh_matrix)
        
        # Input projection
        h = self.act(self.input_fc(h))
        
        # Hidden layers with residual connections
        for i, layer in enumerate(self.hidden_layers):
            residual = h
            h = self.act(layer(h))
            h = self.layernorms[i](h)
            h = self.dropout(h)
            h = h + residual  # Residual connection
        
        # Cell type gating (multiplicative interaction)
        t_emb = self.type_emb(recv_type_idx)
        h_t = torch.sigmoid(self.type_proj(t_emb))  # Gate values in [0, 1]
        h = h * h_t  # Element-wise gating
        
        # Output projection
        return self.head(h)
    
    def forward_single(self, neigh_vector: torch.Tensor, recv_type_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for single-cell inference (used during CDS computation).
        
        Parameters
        ----------
        neigh_vector : torch.Tensor
            Aggregated neighbor state of shape (n_features,)
        recv_type_idx : torch.Tensor
            Receiver cell type index (scalar)
        
        Returns
        -------
        torch.Tensor
            Predicted cell state of shape (n_features,)
        """
        # Ensure proper dimensions
        if neigh_vector.dim() == 1:
            neigh_vector = neigh_vector.unsqueeze(0)
        
        if recv_type_idx.dim() == 0:
            recv_type_idx = recv_type_idx.unsqueeze(0)
        
        # Forward through the network
        h = self.input_bn(neigh_vector)
        h = self.act(self.input_fc(h))
        
        for i, layer in enumerate(self.hidden_layers):
            residual = h
            h = self.act(layer(h))
            h = self.layernorms[i](h)
            h = self.dropout(h)
            h = h + residual
        
        t_emb = self.type_emb(recv_type_idx)
        h_t = torch.sigmoid(self.type_proj(t_emb))
        h = h * h_t
        
        out = self.head(h)
        return out.squeeze(0)  # Remove batch dimension if single sample
    
    def forward(self, neigh_matrix: torch.Tensor, recv_type_idx: torch.Tensor) -> torch.Tensor:
        """
        Unified forward pass (auto-detects batch vs single).
        
        Parameters
        ----------
        neigh_matrix : torch.Tensor
            Aggregated neighbor states (batch or single)
        recv_type_idx : torch.Tensor
            Receiver cell type indices (batch or single)
        
        Returns
        -------
        torch.Tensor
            Predicted cell states
        """
        if neigh_matrix.dim() == 1:
            return self.forward_single(neigh_matrix, recv_type_idx)
        else:
            return self.forward_batch(neigh_matrix, recv_type_idx)



# MODEL CONFIGURATION

def get_model_config(n_features: int, type_cardinality: int) -> dict:
    """
    Get default model configuration for NIM.
    
    Parameters
    ----------
    n_features : int
        Number of features (PCA components)
    type_cardinality : int
        Number of cell types
    
    Returns
    -------
    dict
        Model configuration dictionary.
    """
    return {
        'n_features': n_features,
        'type_cardinality': type_cardinality,
        'type_emb_dim': 64,
        'hidden_dim': 512,
        'num_hidden_layers': 3,
        'dropout': 0.1
    }


def create_model(n_features: int, type_cardinality: int, **kwargs) -> NeighborInfluenceModel:
    """
    Factory function to create a NIM model.
    
    Parameters
    ----------
    n_features : int
        Number of features (PCA components)
    type_cardinality : int
        Number of cell types
    **kwargs : dict
        Additional model parameters
    
    Returns
    -------
    NeighborInfluenceModel
        Initialized model ready for training.
    """
    config = get_model_config(n_features, type_cardinality)
    config.update(kwargs)
    return NeighborInfluenceModel(**config)



# IF RUN AS SCRIPT

if __name__ == "__main__":
    """
    Quick test to verify model architecture.
    """
    print("="*80)
    print("MODEL ARCHITECTURE TEST")
    print("="*80)
    
    # Test parameters
    n_features = 120
    type_cardinality = 8
    batch_size = 32
    
    # Create model
    model = create_model(n_features, type_cardinality)
    
    # Print model summary
    print(f"\nModel parameters:")
    print(f"  n_features: {n_features}")
    print(f"  type_cardinality: {type_cardinality}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    test_neigh = torch.randn(batch_size, n_features)
    test_types = torch.randint(0, type_cardinality, (batch_size,))
    
    with torch.no_grad():
        output = model.forward_batch(test_neigh, test_types)
    
    print(f"  Input shape: {test_neigh.shape}")
    print(f"  Output shape: {output.shape}")
    print("\n[OK] Model test passed!")
    
    # Test single forward
    print("\nTesting single-cell forward...")
    single_neigh = torch.randn(n_features)
    single_type = torch.tensor(0)
    
    with torch.no_grad():
        single_output = model.forward_single(single_neigh, single_type)
    
    print(f"  Input shape: {single_neigh.shape}")
    print(f"  Output shape: {single_output.shape}")
    print("\n[OK] Single-cell forward test passed!")
    
    print("\n" + "="*80)
    print("MODEL READY FOR TRAINING")
    print("="*80)