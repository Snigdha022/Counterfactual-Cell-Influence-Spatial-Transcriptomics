
# utils.py — Shared helper functions for BRCR pipeline


import numpy as np
import torch
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder



# DISTANCE BINS (Global config)

distance_bins = np.array([0, 10, 20, 30, 40, np.inf], dtype=float)
bin_labels = ['0-10', '10-20', '20-30', '30-40', '>40']


# SOFTMAX WEIGHTS

def _softmax_weights(d, temperature=1.0):
    """
    Per-receiver softmax weights from distance array (1D).
    """
    logits = -d / float(temperature)
    logits -= np.max(logits)
    w = np.exp(logits)
    return (w / (np.sum(w) + 1e-12)).astype(np.float32)


def _batch_softmax_weights(dist_mat, temp):
    """
    Batch softmax weights for multiple receivers.
    """
    logits = -dist_mat / temp
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= (w.sum(axis=1, keepdims=True) + 1e-12)
    return w.astype(np.float32)


# AGGREGATION & PREDICTION

def _aggregate(neighbor_idx, neighbor_distances, X_gpu, device,
               temperature=1.0, clip_value=None):
    """
    Single-receiver aggregation using softmax weights.
    """
    w = _softmax_weights(neighbor_distances, temperature)
    neigh_states = X_gpu[torch.tensor(neighbor_idx, device=device, dtype=torch.long)]
    w_t = torch.tensor(w, device=device, dtype=torch.float32).unsqueeze(1)
    vec = (w_t * neigh_states).sum(dim=0)
    if clip_value is not None:
        vec = torch.clamp(vec, -clip_value, clip_value)
    return vec


def _predict(model, vec, recv_type_idx, device):
    """
    Single-receiver model prediction.
    """
    t = torch.tensor(recv_type_idx, device=device, dtype=torch.long)
    return model.forward_single(vec, t)



# COUNTERFACTUAL NEIGHBORS (Type-Swap)

def get_counterfactual_neighbors_fast(receiver_idx, sender_celltype,
                                       cell_types, sample_ids,
                                       indices, distances, rng):
    """
    Replace sender slots with bin-matched non-sender cells from same core.
    Distances are NEVER modified (slot-preserving).
    Returns: new_neighbors (k,), new_distances (k,), n_replaced (int)
    """
    orig_neighbors = indices[receiver_idx].copy()
    orig_distances = distances[receiver_idx].copy()

    is_sender = (cell_types[orig_neighbors] == sender_celltype)
    if not is_sender.any():
        return orig_neighbors, orig_distances, 0

    sid = sample_ids[receiver_idx]
    core_cells = np.where(sample_ids == sid)[0]
    core_non_sender = core_cells[
        (cell_types[core_cells] != sender_celltype) &
        (core_cells != receiver_idx)
    ]

    k_bins = np.array([
        max(0, min(np.digitize(d, distance_bins) - 1, len(distance_bins) - 2))
        for d in orig_distances
    ])

    new_neighbors = orig_neighbors.copy()
    new_distances = orig_distances.copy()
    used = set(orig_neighbors.tolist())
    used.add(int(receiver_idx))
    n_replaced = 0

    for i in range(len(orig_neighbors)):
        if not is_sender[i]:
            continue

        bin_idx = k_bins[i]
        for expansion in [0, 1, 2]:
            lo = max(0, bin_idx - expansion)
            hi = min(len(distance_bins) - 2, bin_idx + expansion)

            non_sender_in_bin = [
                orig_neighbors[j] for j in range(len(orig_neighbors))
                if not is_sender[j]
                and orig_neighbors[j] not in used
                and lo <= k_bins[j] <= hi
            ]
            core_extras = [c for c in core_non_sender if c not in used]
            candidates = non_sender_in_bin if non_sender_in_bin else core_extras

            if candidates:
                pick = int(rng.choice(candidates))
                new_neighbors[i] = pick
                used.add(pick)
                n_replaced += 1
                break

    return new_neighbors, new_distances, n_replaced



# BOOTSTRAP CI BY CORE

def bootstrap_ci_by_core(cds_df, sample_col='core',
                          n_bootstrap=1000, seed=42, value_col='cds_i'):
    """
    Bootstrap 95% CI across cores.
    """
    rng = np.random.default_rng(seed)
    cores = cds_df[sample_col].unique()
    n_cores = len(cores)
    print(f"\n  Bootstrapping ({value_col}) | {n_cores} cores | B={n_bootstrap}")

    core_groups = {c: cds_df.loc[cds_df[sample_col] == c, value_col].values for c in cores}
    for c, v in core_groups.items():
        print(f"    Core {c}: {len(v)} cells | mean={np.mean(v):.4f}")

    boot_vals = [
        np.mean(np.concatenate([core_groups[c]
                                for c in rng.choice(cores, size=n_cores, replace=True)]))
        for _ in range(n_bootstrap)
    ]
    boot_vals = np.array(boot_vals)
    ci_95 = (float(np.percentile(boot_vals, 2.5)),
             float(np.percentile(boot_vals, 97.5)))
    print(f"    mean={boot_vals.mean():.6f} ± {boot_vals.std():.6f} | "
          f"95% CI=({ci_95[0]:.6f}, {ci_95[1]:.6f})")
    return {
        'boot_vals': boot_vals,
        'boot_mean': float(boot_vals.mean()),
        'boot_std': float(boot_vals.std()),
        'ci_95': ci_95,
        'ci_90': (float(np.percentile(boot_vals, 5)),
                  float(np.percentile(boot_vals, 95))),
        'ci_80': (float(np.percentile(boot_vals, 10)),
                  float(np.percentile(boot_vals, 90))),
        'by_core_stats': {c: {'n_cells': len(v), 'mean': float(np.mean(v)),
                               'std': float(np.std(v))}
                          for c, v in core_groups.items()},
    }


# FDR CORRECTION (Benjamini-Hochberg)

def bh_fdr(pvals):
    """
    Benjamini–Hochberg FDR correction.
    """
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)

    valid = np.isfinite(p)
    pv = p[valid]
    m = pv.size
    if m == 0:
        return q

    order = np.argsort(pv)
    pv_sorted = pv[order]
    ranks = np.arange(1, m + 1)
    q_sorted = pv_sorted * m / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q_valid = np.empty_like(pv_sorted)
    q_valid[order] = q_sorted
    q[valid] = q_valid
    return q


# RECEIVER DATA PREPARATION (for null models)

def _prepare_receiver_data(receiver_indices, label_enc, indices, distances,
                            sample_ids, distance_bins, min_receivers=20):
    """
    Pre-filter receivers and cache bin matrices.
    """
    if len(receiver_indices) < min_receivers:
        return None

    neigh_matrix = indices[receiver_indices].copy()
    dist_matrix = distances[receiver_indices].copy()

    bin_matrix = np.clip(
        np.digitize(dist_matrix, distance_bins) - 1,
        0, len(distance_bins) - 2
    )

    neigh_labels = label_enc[neigh_matrix]
    has_sender = neigh_labels.any(axis=1)

    if not has_sender.any():
        return None

    return {
        'neigh_matrix': neigh_matrix[has_sender],
        'dist_matrix': dist_matrix[has_sender],
        'bin_matrix': bin_matrix[has_sender],
        'neigh_labels': neigh_labels[has_sender],
        'receiver_indices': receiver_indices[has_sender],
        'has_sender': has_sender
    }