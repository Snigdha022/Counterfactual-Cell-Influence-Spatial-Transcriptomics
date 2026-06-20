
# null_models.py — Null Models for CDS Validation
# This module implements six null models to validate the
# Counterfactual Directionality Score (CDS):

# Each null model tests a different aspect of the spatial
# interaction to determine if the observed CDS is significant.

import numpy as np
import torch
import pandas as pd
import time
from numba import jit, prange
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

from .utils import (
    distance_bins,
    _batch_softmax_weights,
    _softmax_weights,
    _aggregate,
    _predict,
    get_counterfactual_neighbors_fast,
    _prepare_receiver_data,
    bh_fdr
)


# SHARED: PARALLEL NULL ITERATIONS 

def run_null_iterations_parallel(
    null_fn,
    null_fn_kwargs,
    real_mean_CDS,
    B=200,
    seed=42,
    n_jobs=24,
    verbose=True
):
    """
    Run null iterations in parallel using joblib.
    
    Parameters
    ----------
    null_fn : callable
        Function that computes null CDS for one iteration
    null_fn_kwargs : dict
        Keyword arguments for null_fn
    real_mean_CDS : float
        Real CDS mean for p-value calculation
    B : int
        Number of bootstrap iterations
    seed : int
        Random seed
    n_jobs : int
        Number of parallel jobs
    verbose : bool
        Print progress messages
    
    Returns
    -------
    dict
        Dictionary with null distribution statistics
    """
    
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 1_000_000, size=B)
    
    results = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
        delayed(null_fn)(**null_fn_kwargs, random_seed=int(s))
        for s in seeds
    )
    
    null_means = [np.mean(cds) for cds in results if cds and len(cds) > 0]
    if not null_means:
        return {
            'p_value': np.nan,
            'null_mean': 0,
            'null_std': 0,
            'n_valid_iter': 0,
            'null_means': np.array([])
        }
    
    return {
        'null_means': np.array(null_means),
        'null_mean': np.mean(null_means),
        'null_std': np.std(null_means),
        'p_value': np.mean(np.array(null_means) >= real_mean_CDS),
        'n_valid_iter': len(null_means),
        'avg_receivers_per_iter': np.mean([len(c) for c in results if c])
    }



# HELPER: SHUFFLE NEIGHBORS WITHIN BINS

def _shuffle_neighbors_within_bins(neigh_matrix, dist_matrix, bin_matrix, rng):
    """
    Slot-preserving neighbor shuffle within each receiver.
    Neighbor identity AND distance are swapped together.
    """
    shuf_neigh = neigh_matrix.copy()
    shuf_dist = dist_matrix.copy()
    n_valid, k = shuf_neigh.shape
    unique_bins = np.unique(bin_matrix)
    
    for i in range(n_valid):
        for b in unique_bins:
            slots = np.where(bin_matrix[i] == b)[0]
            if len(slots) > 1:
                perm = rng.permutation(len(slots))
                shuf_neigh[i, slots] = shuf_neigh[i, slots[perm]]
                shuf_dist[i, slots] = shuf_dist[i, slots[perm]]
    
    return shuf_neigh, shuf_dist



# HELPER: TYPE-SWAP REPLACE ROW

def _type_swap_replace_row(
    neigh_row,
    sender_mask_row,
    bin_row,
    receiver_idx,
    sample_id,
    sample_ids_all,
    cell_types_all,
    sender_celltype,
    distance_bins,
    rng
):
    """Replace sender slots with non-sender cells from same core."""
    k = neigh_row.shape[0]
    out = neigh_row.copy()
    
    core_cells = np.where(sample_ids_all == sample_id)[0]
    core_non_sender = core_cells[
        (cell_types_all[core_cells] != sender_celltype) & 
        (core_cells != receiver_idx)
    ]
    if core_non_sender.size == 0:
        return out, 0
    
    used = set()
    used.add(int(receiver_idx))
    n_replaced = 0
    n_bins = len(distance_bins) - 1
    
    for slot in np.where(sender_mask_row)[0]:
        slot_bin = int(bin_row[slot])
        replaced = False
        
        for expansion in (0, 1, 2):
            lo = max(0, slot_bin - expansion)
            hi = min(n_bins - 1, slot_bin + expansion)
            
            local_candidates = []
            for j in range(k):
                if sender_mask_row[j]:
                    continue
                cand = int(out[j])
                if cand in used:
                    continue
                if lo <= int(bin_row[j]) <= hi:
                    local_candidates.append(cand)
            
            if local_candidates:
                pick = int(rng.choice(local_candidates))
                out[slot] = pick
                used.add(pick)
                n_replaced += 1
                replaced = True
                break
            
            fallback = core_non_sender[~np.isin(core_non_sender, np.array(list(used), dtype=int))]
            if fallback.size > 0:
                pick = int(rng.choice(fallback))
                out[slot] = pick
                used.add(pick)
                n_replaced += 1
                replaced = True
                break
        
        if not replaced:
            pass
    
    return out, n_replaced


# HELPER: WITHIN-TYPE REPLACE ROW

def _within_type_replace_row(
    neigh_row,
    sender_mask_row,
    receiver_idx,
    sample_id,
    sample_ids_all,
    cell_types_all,
    sender_celltype,
    rng
):
    """Replace sender slots with same-type cells from same core."""
    k = neigh_row.shape[0]
    out = neigh_row.copy()
    
    core_cells = np.where(sample_ids_all == sample_id)[0]
    core_sender = core_cells[
        (cell_types_all[core_cells] == sender_celltype) &
        (core_cells != receiver_idx)
    ]
    if core_sender.size == 0:
        return out, 0
    
    used = set(out.tolist())
    used.add(int(receiver_idx))
    n_replaced = 0
    
    for slot in np.where(sender_mask_row)[0]:
        donors = core_sender[~np.isin(core_sender, np.array(list(used), dtype=int))]
        if donors.size == 0:
            donors = core_sender
        pick = int(rng.choice(donors))
        out[slot] = pick
        used.add(pick)
        n_replaced += 1
    
    return out, n_replaced



# NULL 1:(TYPE-SWAP)

def compute_null1_expression_permutation(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    """Null 1 —(Type-Swap)."""
    
    rng = np.random.default_rng(random_seed)
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    
    neigh_matrix = indices[receiver_indices].copy()
    dist_matrix = distances[receiver_indices].copy()
    bin_matrix = np.clip(np.digitize(dist_matrix, distance_bins) - 1, 0, len(distance_bins) - 2)
    
    neigh_labels = cell_types[neigh_matrix]
    sender_mask = (neigh_labels == str(sender_celltype))
    has_sender = sender_mask.any(axis=1)
    
    keep = np.where(has_sender)[0]
    if len(keep) < min_receivers:
        return []
    
    receiver_indices = receiver_indices[keep]
    neigh_matrix = neigh_matrix[keep]
    dist_matrix = dist_matrix[keep]
    bin_matrix = bin_matrix[keep]
    sender_mask = sender_mask[keep]
    n_valid = len(receiver_indices)
    
    is_not_sender_type = (cell_types != str(sender_celltype))
    n_bins = len(distance_bins) - 1
    
    with_null_matrix = neigh_matrix.copy()
    cf_null_matrix = neigh_matrix.copy()
    
    for i in range(n_valid):
        recv_idx = int(receiver_indices[i])
        sample_id = sample_ids[recv_idx]
        
        core_cells = np.where(sample_ids == sample_id)[0]
        core_non_sender = core_cells[
            is_not_sender_type[core_cells] & (core_cells != recv_idx)
        ]
        
        if core_non_sender.size == 0:
            continue
        
        used_with = {recv_idx}
        used_cf = {recv_idx}
        sender_slots = np.where(sender_mask[i])[0]
        
        for slot in sender_slots:
            slot_bin = int(bin_matrix[i, slot])
            
            # with_null: Set A
            cands_with = []
            for j in range(neigh_matrix.shape[1]):
                if sender_mask[i, j]:
                    continue
                cand = int(neigh_matrix[i, j])
                if cand in used_with:
                    continue
                if abs(int(bin_matrix[i, j]) - slot_bin) == 0:
                    cands_with.append(cand)
            
            if not cands_with:
                for expansion in range(1, 3):
                    lo = max(0, slot_bin - expansion)
                    hi = min(n_bins - 1, slot_bin + expansion)
                    for j in range(neigh_matrix.shape[1]):
                        if sender_mask[i, j]:
                            continue
                        cand = int(neigh_matrix[i, j])
                        if cand in used_with:
                            continue
                        if lo <= int(bin_matrix[i, j]) <= hi:
                            cands_with.append(cand)
                    if cands_with:
                        break
            
            if not cands_with:
                fb = core_non_sender[~np.isin(core_non_sender, np.array(list(used_with), dtype=int))]
                if fb.size > 0:
                    cands_with = fb.tolist()
            
            if cands_with:
                pick_with = int(rng.choice(cands_with))
                with_null_matrix[i, slot] = pick_with
                used_with.add(pick_with)
            
            # cf_null: Set B (different from with_null)
            used_cf_extended = used_cf | used_with
            cands_cf = []
            for j in range(neigh_matrix.shape[1]):
                if sender_mask[i, j]:
                    continue
                cand = int(neigh_matrix[i, j])
                if cand in used_cf_extended:
                    continue
                if abs(int(bin_matrix[i, j]) - slot_bin) == 0:
                    cands_cf.append(cand)
            
            if not cands_cf:
                for expansion in range(1, 3):
                    lo = max(0, slot_bin - expansion)
                    hi = min(n_bins - 1, slot_bin + expansion)
                    for j in range(neigh_matrix.shape[1]):
                        if sender_mask[i, j]:
                            continue
                        cand = int(neigh_matrix[i, j])
                        if cand in used_cf_extended:
                            continue
                        if lo <= int(bin_matrix[i, j]) <= hi:
                            cands_cf.append(cand)
                    if cands_cf:
                        break
            
            if not cands_cf:
                fb = core_non_sender[~np.isin(core_non_sender, np.array(list(used_cf_extended), dtype=int))]
                if fb.size > 0:
                    cands_cf = fb.tolist()
                else:
                    fb2 = core_non_sender[~np.isin(core_non_sender, np.array(list(used_cf), dtype=int))]
                    if fb2.size > 0:
                        cands_cf = fb2.tolist()
            
            if cands_cf:
                pick_cf = int(rng.choice(cands_cf))
                cf_null_matrix[i, slot] = pick_cf
                used_cf.add(pick_cf)
    
    recv_types = recv_type_idx_all[receiver_indices]
    weights = _batch_softmax_weights(dist_matrix, temperature)
    
    model.eval()
    cds_vals = []
    
    with torch.no_grad():
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            bs = end - start
            
            w_t = torch.tensor(weights[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(with_null_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_null_matrix[start:end], device=device, dtype=torch.long)
            type_b = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            v_with = (w_t.unsqueeze(-1) * with_states).sum(dim=1)
            v_cf = (w_t.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value:
                v_with = torch.clamp(v_with, -clip_value, clip_value)
                v_cf = torch.clamp(v_cf, -clip_value, clip_value)
            
            pred_with = model.forward_batch(v_with, type_b)
            pred_cf = model.forward_batch(v_cf, type_b)
            
            cds_b = torch.mean(torch.abs(pred_with - pred_cf), dim=1)
            cds_vals.extend(cds_b.cpu().numpy().tolist())
    
    return cds_vals



# NULL 1: WITHIN-TYPE

def compute_null1_within_type_expression_permutation(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    """Null 1 —(Within-Type)."""
    # FIXED: Use default_rng
    rng = np.random.default_rng(random_seed)
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    
    neigh_matrix = indices[receiver_indices].copy()
    dist_matrix = distances[receiver_indices].copy()
    bin_matrix = np.clip(np.digitize(dist_matrix, distance_bins) - 1, 0, len(distance_bins) - 2)
    
    neigh_labels = cell_types[neigh_matrix]
    sender_mask = (neigh_labels == str(sender_celltype))
    has_sender = sender_mask.any(axis=1)
    
    keep = np.where(has_sender)[0]
    if len(keep) < min_receivers:
        return []
    
    receiver_indices = receiver_indices[keep]
    neigh_matrix = neigh_matrix[keep]
    dist_matrix = dist_matrix[keep]
    bin_matrix = bin_matrix[keep]
    sender_mask = sender_mask[keep]
    n_valid = len(receiver_indices)
    
    is_sender_type = (cell_types == str(sender_celltype))
    n_bins = len(distance_bins) - 1
    
    with_null_matrix = neigh_matrix.copy()
    cf_null_matrix = neigh_matrix.copy()
    
    for i in range(n_valid):
        recv_idx = int(receiver_indices[i])
        sample_id = sample_ids[recv_idx]
        
        core_cells = np.where(sample_ids == sample_id)[0]
        core_same_type = core_cells[
            is_sender_type[core_cells] & (core_cells != recv_idx)
        ]
        
        if core_same_type.size == 0:
            continue
        
        used_with = {recv_idx}
        used_cf = {recv_idx}
        sender_slots = np.where(sender_mask[i])[0]
        
        for slot in sender_slots:
            slot_bin = int(bin_matrix[i, slot])
            
            # with_null: same-type cells
            cands_with = []
            if core_same_type.size > 0:
                avail = core_same_type[~np.isin(core_same_type, np.array(list(used_with), dtype=int))]
                if avail.size > 0:
                    cands_with = avail.tolist()
            
            if cands_with:
                pick_with = int(rng.choice(cands_with))
                with_null_matrix[i, slot] = pick_with
                used_with.add(pick_with)
            
            # cf_null: different from with_null
            used_cf_extended = used_cf | used_with
            cands_cf = []
            
            for j in range(neigh_matrix.shape[1]):
                if sender_mask[i, j]:
                    continue
                cand = int(neigh_matrix[i, j])
                if cand in used_cf_extended:
                    continue
                if cell_types[cand] == str(sender_celltype):
                    continue
                if int(bin_matrix[i, j]) == slot_bin:
                    cands_cf.append(cand)
            
            if not cands_cf:
                for expansion in range(1, 3):
                    lo = max(0, slot_bin - expansion)
                    hi = min(n_bins - 1, slot_bin + expansion)
                    for j in range(neigh_matrix.shape[1]):
                        if sender_mask[i, j]:
                            continue
                        cand = int(neigh_matrix[i, j])
                        if cand in used_cf_extended:
                            continue
                        if cell_types[cand] == str(sender_celltype):
                            continue
                        if lo <= int(bin_matrix[i, j]) <= hi:
                            cands_cf.append(cand)
                    if cands_cf:
                        break
            
            if not cands_cf:
                fb = core_same_type[~np.isin(core_same_type, np.array(list(used_cf_extended), dtype=int))]
                if fb.size > 0:
                    cands_cf = fb.tolist()
                else:
                    fb2 = core_same_type[~np.isin(core_same_type, np.array(list(used_cf), dtype=int))]
                    if fb2.size > 0:
                        cands_cf = fb2.tolist()
            
            if cands_cf:
                pick_cf = int(rng.choice(cands_cf))
                cf_null_matrix[i, slot] = pick_cf
                used_cf.add(pick_cf)
    
    recv_types = recv_type_idx_all[receiver_indices]
    weights = _batch_softmax_weights(dist_matrix, temperature)
    
    model.eval()
    cds_vals = []
    
    with torch.no_grad():
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            bs = end - start
            
            w_t = torch.tensor(weights[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(with_null_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_null_matrix[start:end], device=device, dtype=torch.long)
            type_b = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            v_with = (w_t.unsqueeze(-1) * with_states).sum(dim=1)
            v_cf = (w_t.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value:
                v_with = torch.clamp(v_with, -clip_value, clip_value)
                v_cf = torch.clamp(v_cf, -clip_value, clip_value)
            
            pred_with = model.forward_batch(v_with, type_b)
            pred_cf = model.forward_batch(v_cf, type_b)
            
            cds_b = torch.mean(torch.abs(pred_with - pred_cf), dim=1)
            cds_vals.extend(cds_b.cpu().numpy().tolist())
    
    return cds_vals



# NULL 2: NEIGHBOR SHUFFLE (TYPE-SWAP)

def compute_null2_neighbor_shuffle_typeswap(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    """Null 2 — Neighbor Shuffle (Type-Swap)."""
    # FIXED: Use default_rng
    rng = np.random.default_rng(random_seed)
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    label_enc = np.zeros(len(cell_types), dtype=np.int8)
    label_enc[cell_types == sender_celltype] = 1
    
    prep = _prepare_receiver_data(receiver_indices, label_enc, indices, distances, sample_ids, distance_bins, min_receivers)
    if prep is None:
        return []
    
    neigh_matrix = prep['neigh_matrix']
    dist_matrix = prep['dist_matrix']
    bin_matrix = prep['bin_matrix']
    neigh_labels = prep['neigh_labels']
    receiver_indices = prep['receiver_indices']
    n_valid = len(receiver_indices)
    
    shuf_matrix, shuf_dist = _shuffle_neighbors_within_bins(neigh_matrix, dist_matrix, bin_matrix, rng)
    shuf_sender_mask = (cell_types[shuf_matrix] == str(sender_celltype))
    
    cf_matrix = shuf_matrix.copy()
    for i in range(n_valid):
        cf_row, n_replaced = _type_swap_replace_row(
            neigh_row=cf_matrix[i],
            sender_mask_row=shuf_sender_mask[i],
            bin_row=bin_matrix[i],
            receiver_idx=int(receiver_indices[i]),
            sample_id=str(sample_ids[int(receiver_indices[i])]),
            sample_ids_all=sample_ids,
            cell_types_all=cell_types,
            sender_celltype=str(sender_celltype),
            distance_bins=distance_bins,
            rng=rng
        )
        cf_matrix[i] = cf_row
    
    recv_types = recv_type_idx_all[receiver_indices]
    w = _batch_softmax_weights(shuf_dist, temperature)
    
    model.eval()
    cds_vals = []
    
    with torch.no_grad():
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            bs = end - start
            
            w_t = torch.tensor(w[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(shuf_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_matrix[start:end], device=device, dtype=torch.long)
            type_b = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            v_with = (w_t.unsqueeze(-1) * with_states).sum(dim=1)
            v_cf = (w_t.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value is not None:
                v_with = torch.clamp(v_with, -clip_value, clip_value)
                v_cf = torch.clamp(v_cf, -clip_value, clip_value)
            
            pred_with = model.forward_batch(v_with, type_b)
            pred_cf = model.forward_batch(v_cf, type_b)
            
            cds_vals.extend(torch.mean(torch.abs(pred_with - pred_cf), dim=1).cpu().numpy().tolist())
    
    return cds_vals



# NULL 2: NEIGHBOR SHUFFLE (WITHIN-TYPE)

def compute_null2_neighbor_shuffle_within_type(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    """Null 2 — Neighbor Shuffle (Within-Type)."""
    # FIXED: Use default_rng
    rng = np.random.default_rng(random_seed)
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    receiver_indices = np.where(cell_types == str(receiver_celltype))[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    label_enc = np.zeros(len(cell_types), dtype=np.int8)
    label_enc[cell_types == sender_celltype] = 1
    
    prep = _prepare_receiver_data(receiver_indices, label_enc, indices, distances, sample_ids, distance_bins, min_receivers)
    if prep is None:
        return []
    
    neigh_matrix = prep['neigh_matrix']
    dist_matrix = prep['dist_matrix']
    bin_matrix = prep['bin_matrix']
    neigh_labels = prep['neigh_labels']
    receiver_indices = prep['receiver_indices']
    n_valid = len(receiver_indices)
    
    shuf_matrix, shuf_dist = _shuffle_neighbors_within_bins(neigh_matrix, dist_matrix, bin_matrix, rng)
    shuf_sender_mask = (cell_types[shuf_matrix] == str(sender_celltype))
    
    cf_matrix = shuf_matrix.copy()
    nrep = 0
    for i in range(n_valid):
        cf_row, n_replaced = _within_type_replace_row(
            neigh_row=cf_matrix[i],
            sender_mask_row=shuf_sender_mask[i],
            receiver_idx=int(receiver_indices[i]),
            sample_id=str(sample_ids[int(receiver_indices[i])]),
            sample_ids_all=sample_ids,
            cell_types_all=cell_types,
            sender_celltype=str(sender_celltype),
            rng=rng
        )
        cf_matrix[i] = cf_row
        nrep += n_replaced
    
    if nrep == 0:
        return []
    
    recv_types = recv_type_idx_all[receiver_indices]
    w = _batch_softmax_weights(shuf_dist, temperature)
    
    model.eval()
    cds_vals = []
    
    with torch.no_grad():
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            bs = end - start
            
            w_t = torch.tensor(w[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(shuf_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_matrix[start:end], device=device, dtype=torch.long)
            type_b = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            v_with = (w_t.unsqueeze(-1) * with_states).sum(dim=1)
            v_cf = (w_t.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value is not None:
                v_with = torch.clamp(v_with, -clip_value, clip_value)
                v_cf = torch.clamp(v_cf, -clip_value, clip_value)
            
            pred_with = model.forward_batch(v_with, type_b)
            pred_cf = model.forward_batch(v_cf, type_b)
            
            cds_vals.extend(torch.mean(torch.abs(pred_with - pred_cf), dim=1).cpu().numpy().tolist())
    
    return cds_vals



# NULL 3: SENDER-AGNOSTIC (TYPE-SWAP) — GLOBAL 

@jit(nopython=True, parallel=True)
def _global_typeswap_replacement(
    agnostic_matrix,
    neigh_matrix,
    bin_matrix,
    sender_mask,
    receiver_indices,
    sample_ids_array,
    cell_types_array,
    sender_celltype_idx,
    k,
    n_valid,
    n_bins
):
    
    for ri in prange(n_valid):
        receiver_idx = receiver_indices[ri]
        sample_id = sample_ids_array[receiver_idx]
        
        core_non_senders = []
        for cell_idx in range(len(cell_types_array)):
            if (sample_ids_array[cell_idx] == sample_id and
                cell_types_array[cell_idx] != sender_celltype_idx and
                cell_idx != receiver_idx):
                core_non_senders.append(cell_idx)
        
        if len(core_non_senders) == 0:
            continue
        
        for slot_i in range(k):
            if sender_mask[ri, slot_i] == 1:
                slot_bin = bin_matrix[ri, slot_i]
                
                best_candidates = []
                min_bin_dist = 999
                
                for cand_idx in core_non_senders:
                    cand_bin = -1
                    for j in range(k):
                        if neigh_matrix[ri, j] == cand_idx:
                            cand_bin = bin_matrix[ri, j]
                            break
                    
                    if cand_bin == -1:
                        continue
                    
                    bin_diff = abs(cand_bin - slot_bin)
                    if bin_diff < min_bin_dist:
                        min_bin_dist = bin_diff
                        best_candidates = [cand_idx]
                    elif bin_diff == min_bin_dist:
                        best_candidates.append(cand_idx)
                
                if len(best_candidates) == 0:
                    pick_idx = np.random.randint(0, len(core_non_senders))
                    agnostic_matrix[ri, slot_i] = core_non_senders[pick_idx]
                else:
                    pick_idx = np.random.randint(0, len(best_candidates))
                    agnostic_matrix[ri, slot_i] = best_candidates[pick_idx]
    
    return agnostic_matrix


def compute_null3_proper_typeswap(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    """Null 3 — Sender-Agnostic (Type-Swap) — Global."""
    
    rng = np.random.default_rng(random_seed)
    np.random.seed(random_seed)  
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    cell_type_indices = np.zeros(len(cell_types), dtype=np.int32)
    for i, ct in enumerate(cell_types):
        cell_type_indices[i] = celltype_to_idx.get(ct, -1)
    
    sender_idx = celltype_to_idx.get(str(sender_celltype), -1)
    receiver_idx_type = celltype_to_idx.get(str(receiver_celltype), -1)
    
    receiver_indices = np.where(cell_type_indices == receiver_idx_type)[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    
    neigh_matrix = indices[receiver_indices].copy()
    dist_matrix = distances[receiver_indices].copy()
    n_recv, k = neigh_matrix.shape
    
    bin_matrix = np.clip(np.digitize(dist_matrix, distance_bins) - 1, 0, len(distance_bins) - 2)
    
    sender_mask = (cell_type_indices[neigh_matrix] == sender_idx)
    has_sender = sender_mask.any(axis=1)
    keep = np.where(has_sender)[0]
    
    if len(keep) < min_receivers:
        return []
    
    receiver_indices = receiver_indices[keep]
    neigh_matrix = neigh_matrix[keep]
    dist_matrix = dist_matrix[keep]
    bin_matrix = bin_matrix[keep]
    sender_mask = sender_mask[keep]
    n_valid = len(receiver_indices)
    
    cf_matrix = neigh_matrix.copy()
    
    sample_ids_array = np.array(pd.factorize(sample_ids)[0], dtype=np.int32)
    recv_sample_ids = sample_ids_array[receiver_indices]
    unique_samples = np.unique(recv_sample_ids)
    
    for sample_val in unique_samples:
        recv_in_core = np.where(recv_sample_ids == sample_val)[0]
        if len(recv_in_core) == 0:
            continue
        
        cf_matrix[recv_in_core] = _global_typeswap_replacement(
            cf_matrix[recv_in_core].copy(),
            neigh_matrix[recv_in_core],
            bin_matrix[recv_in_core],
            sender_mask[recv_in_core],
            receiver_indices[recv_in_core],
            sample_ids_array,
            cell_type_indices,
            sender_idx,
            k,
            len(recv_in_core),
            len(distance_bins) - 1
        )
    
    recv_types = recv_type_idx_all[receiver_indices]
    weights = _batch_softmax_weights(dist_matrix, temperature)
    
    model.eval()
    cds_vals = []
    
    with torch.no_grad():
        for start in range(0, n_valid, batch_size):
            end = min(start + batch_size, n_valid)
            bs = end - start
            
            w_tensor = torch.tensor(weights[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(neigh_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_matrix[start:end], device=device, dtype=torch.long)
            type_batch = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            with_vecs = (w_tensor.unsqueeze(-1) * with_states).sum(dim=1)
            cf_vecs = (w_tensor.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value:
                with_vecs = torch.clamp(with_vecs, -clip_value, clip_value)
                cf_vecs = torch.clamp(cf_vecs, -clip_value, clip_value)
            
            pred_with = model.forward_batch(with_vecs, type_batch)
            pred_cf = model.forward_batch(cf_vecs, type_batch)
            cds_b = torch.mean(torch.abs(pred_with - pred_cf), dim=1)
            cds_vals.extend(cds_b.cpu().numpy().tolist())
    
    return cds_vals



# NULL 3: SENDER-AGNOSTIC (WITHIN-TYPE) — GLOBAL 

@jit(nopython=True, parallel=True)
def _global_within_type_replacement_fixed(
    agnostic_matrix,
    neigh_matrix,
    bin_matrix,
    sender_mask,
    receiver_indices,
    sample_ids_array,
    cell_types_array,
    sender_celltype_idx,
    k,
    n_valid,
    n_bins
):
    
    
    for ri in prange(n_valid):
        receiver_idx = receiver_indices[ri]
        sample_id = sample_ids_array[receiver_idx]
        
        core_same_type = []
        for cell_idx in range(len(cell_types_array)):
            if (sample_ids_array[cell_idx] == sample_id and
                cell_types_array[cell_idx] == sender_celltype_idx and
                cell_idx != receiver_idx):
                core_same_type.append(cell_idx)
        
        if len(core_same_type) == 0:
            continue
        
        for slot_i in range(k):
            if sender_mask[ri, slot_i] == 1:
                slot_bin = bin_matrix[ri, slot_i]
                
                best_candidates = []
                min_bin_dist = 999
                
                for cand_idx in core_same_type:
                    cand_bin = -1
                    for j in range(k):
                        if neigh_matrix[ri, j] == cand_idx:
                            cand_bin = bin_matrix[ri, j]
                            break
                    
                    if cand_bin == -1:
                        cand_bin = slot_bin
                    
                    bin_diff = abs(cand_bin - slot_bin)
                    if bin_diff < min_bin_dist:
                        min_bin_dist = bin_diff
                        best_candidates = [cand_idx]
                    elif bin_diff == min_bin_dist:
                        best_candidates.append(cand_idx)
                
                if len(best_candidates) > 0:
                    pick_idx = np.random.randint(0, len(best_candidates))
                    agnostic_matrix[ri, slot_i] = best_candidates[pick_idx]
                else:
                    pick_idx = np.random.randint(0, len(core_same_type))
                    agnostic_matrix[ri, slot_i] = core_same_type[pick_idx]
    
    return agnostic_matrix


def compute_null3_within_type_fixed(
    sender_celltype,
    receiver_celltype,
    model,
    adata,
    indices,
    distances,
    X_gpu,
    device,
    celltype_to_idx,
    distance_bins,
    random_seed=None,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    batch_size=16384,
    min_receivers=20
):
    
   
    rng = np.random.default_rng(random_seed)
    np.random.seed(random_seed)  
    
    cell_types = adata.obs[celltype_col].astype(str).values
    sample_ids = adata.obs[sample_col].astype(str).values
    
    cell_type_indices = np.zeros(len(cell_types), dtype=np.int32)
    for i, ct in enumerate(cell_types):
        cell_type_indices[i] = celltype_to_idx.get(ct, -1)
    
    sender_idx = celltype_to_idx.get(str(sender_celltype), -1)
    receiver_idx_type = celltype_to_idx.get(str(receiver_celltype), -1)
    
    receiver_indices = np.where(cell_type_indices == receiver_idx_type)[0]
    if len(receiver_indices) < min_receivers:
        return []
    
    recv_type_idx_all = np.array([celltype_to_idx[t] for t in cell_types], dtype=np.int64)
    
    neigh_matrix = indices[receiver_indices].copy()
    dist_matrix = distances[receiver_indices].copy()
    n_recv, k = neigh_matrix.shape
    
    bin_matrix = np.clip(np.digitize(dist_matrix, distance_bins) - 1, 0, len(distance_bins) - 2)
    
    sender_mask = (cell_type_indices[neigh_matrix] == sender_idx)
    has_sender = sender_mask.any(axis=1)
    keep = np.where(has_sender)[0]
    
    if len(keep) < min_receivers:
        return []
    
    receiver_indices = receiver_indices[keep]
    neigh_matrix = neigh_matrix[keep]
    dist_matrix = dist_matrix[keep]
    bin_matrix = bin_matrix[keep]
    sender_mask = sender_mask[keep]
    n_valid = len(receiver_indices)
    
    cf_matrix = neigh_matrix.copy()
    
    sample_ids_array = np.array(pd.factorize(sample_ids)[0], dtype=np.int32)
    recv_sample_ids = sample_ids_array[receiver_indices]
    unique_samples = np.unique(recv_sample_ids)
    
    for sample_val in unique_samples:
        recv_in_core = np.where(recv_sample_ids == sample_val)[0]
        if len(recv_in_core) == 0:
            continue
        
        cf_matrix[recv_in_core] = _global_within_type_replacement_fixed(
            cf_matrix[recv_in_core].copy(),
            neigh_matrix[recv_in_core],
            bin_matrix[recv_in_core],
            sender_mask[recv_in_core],
            receiver_indices[recv_in_core],
            sample_ids_array,
            cell_type_indices,
            sender_idx,
            k,
            len(recv_in_core),
            len(distance_bins) - 1
        )
    
    recv_types = recv_type_idx_all[receiver_indices]
    weights = _batch_softmax_weights(dist_matrix, temperature)
    
    model.eval()
    cds_vals = []
    gpu_batch_size = batch_size
    
    with torch.no_grad():
        for start in range(0, n_valid, gpu_batch_size):
            end = min(start + gpu_batch_size, n_valid)
            bs = end - start
            
            w_tensor = torch.tensor(weights[start:end], device=device, dtype=torch.float32)
            with_idx = torch.tensor(neigh_matrix[start:end], device=device, dtype=torch.long)
            cf_idx = torch.tensor(cf_matrix[start:end], device=device, dtype=torch.long)
            type_batch = torch.tensor(recv_types[start:end], device=device, dtype=torch.long)
            
            with_states = X_gpu[with_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            cf_states = X_gpu[cf_idx.view(-1)].view(bs, -1, X_gpu.shape[1])
            
            with_vecs = (w_tensor.unsqueeze(-1) * with_states).sum(dim=1)
            cf_vecs = (w_tensor.unsqueeze(-1) * cf_states).sum(dim=1)
            
            if clip_value:
                with_vecs = torch.clamp(with_vecs, -clip_value, clip_value)
                cf_vecs = torch.clamp(cf_vecs, -clip_value, clip_value)
            
            pred_with = model.forward_batch(with_vecs, type_batch)
            pred_cf = model.forward_batch(cf_vecs, type_batch)
            cds_b = torch.mean(torch.abs(pred_with - pred_cf), dim=1)
            cds_vals.extend(cds_b.cpu().numpy().tolist())
    
    return cds_vals



# RUN ALL NULL MODELS 

def run_all_null_models(
    model,
    adata,
    test_cores,
    celltype_to_idx,
    test_pairs,
    scaler,
    X_gpu,
    device,
    all_cds_dfs,
    all_within_type_dfs,
    k=20,
    temperature=1.0,
    clip_value=None,
    sample_col='core',
    celltype_col='cell_type_coarse',
    B=200,
    n_jobs=24,
    min_receivers=20,
    save_dir='results/tables'
):
    """
    Run all six null models for all cell type pairs.
    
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
    all_cds_dfs : dict
        Real CDS DataFrames (Type-Swap)
    all_within_type_dfs : dict
        Real CDS DataFrames (Within-Type)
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
    B : int
        Number of bootstrap iterations
    n_jobs : int
        Number of parallel jobs
    min_receivers : int
        Minimum receivers per core
    save_dir : str
        Directory to save results
    
    Returns
    -------
    dict
        Dictionary with results for all six null models.
    """
    print("="*80)
    print("RUNNING ALL NULL MODELS")
    print("="*80)
    print(f"Total pairs: {len(test_pairs)}")
    print(f"Bootstrap iterations: {B}")
    print(f"Using device: {device}")
    
    # Prepare test data
    adata_test = adata[adata.obs[sample_col].isin(test_cores)].copy()
    adata_test.obs_names_make_unique()
    
    X_state_test_scaled = scaler.transform(
        adata_test.obsm['X_state_pca'].astype(np.float32)
    )
    X_gpu_local = torch.tensor(X_state_test_scaled, dtype=torch.float32, device=device)
    
    coords_test = adata_test.obs[['x_centroid', 'y_centroid']].values
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(coords_test)
    dist_all, idx_all = nbrs.kneighbors(coords_test)
    indices_test = idx_all[:, 1:]
    distances_test = dist_all[:, 1:]
    
    model.eval()
    model.to(device)
    
    # Define null models with their functions, CDS sources, and keys
    null_models = [
        ('null1_typeswap', compute_null1_expression_permutation, all_cds_dfs, 'null1'),
        ('null1_within_type', compute_null1_within_type_expression_permutation, all_cds_dfs, 'null1_within_type'),
        ('null2_typeswap', compute_null2_neighbor_shuffle_typeswap, all_cds_dfs, 'null2'),
        ('null2_within_type', compute_null2_neighbor_shuffle_within_type, all_within_type_dfs, 'null2'),
        ('null3_typeswap', compute_null3_proper_typeswap, all_cds_dfs, 'null'),
        ('null3_within_type', compute_null3_within_type_fixed, all_within_type_dfs, 'results'),
    ]
    
    all_null_results = {}
    start_time = time.time()
    
    for null_name, null_fn, cds_source, key_name in null_models:
        print(f"\n{'='*70}")
        print(f"RUNNING: {null_name}")
        print(f"{'='*70}")
        
        null_results = {}
        
        for sender, receiver in test_pairs:
            pair_key = f"{sender}→{receiver}"
            
            if pair_key not in cds_source:
                print(f"  [WARNING] {pair_key} not in CDS source, skipping")
                continue
            
            real_mean_CDS = cds_source[pair_key]['cds_i'].mean()
            real_individual_cds = cds_source[pair_key]['cds_i'].tolist()
            
            print(f"\n  {pair_key} | Real CDS: {real_mean_CDS:.6f}")
            
            shared_kwargs = dict(
                sender_celltype=sender,
                receiver_celltype=receiver,
                model=model,
                adata=adata_test,
                indices=indices_test,
                distances=distances_test,
                X_gpu=X_gpu_local,
                device=device,
                celltype_to_idx=celltype_to_idx,
                distance_bins=distance_bins,
                temperature=temperature,
                clip_value=clip_value,
                sample_col=sample_col,
                celltype_col=celltype_col,
                batch_size=16384,
                min_receivers=min_receivers
            )
            
            res = run_null_iterations_parallel(
                null_fn,
                shared_kwargs,
                real_mean_CDS,
                B=B,
                seed=42,
                n_jobs=n_jobs
            )
            
            null_results[pair_key] = {
                'real': {
                    'mean': real_mean_CDS,
                    'individual': real_individual_cds
                },
                key_name: {
                    'means': res['null_means'],
                    'mean': res['null_mean'],
                    'std': res['null_std'],
                    'p_value': res['p_value'],
                    'n_valid_iter': res.get('n_valid_iter', 0),
                    'avg_receivers_per_iter': res.get('avg_receivers_per_iter', 0)
                }
            }
            
            means = res['null_means']
            print(f"    unique={len(np.unique(means))}, std={means.std():.2e}, p={res['p_value']:.4f}")
            
            if device == 'cuda':
                torch.cuda.empty_cache()
        
        all_null_results[null_name] = null_results
        
        # Save individual null results
        os.makedirs(save_dir, exist_ok=True)
        with open(f'{save_dir}/{null_name}_complete_results.pkl', 'wb') as f:
            pickle.dump(null_results, f)
        print(f"\n  [OK] Saved: {null_name}_complete_results.pkl")
    
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"ALL NULL MODELS COMPLETE")
    print(f"{'='*80}")
    print(f"Total time: {total_time / 60:.2f} minutes")
    
    return all_null_results



# IF RUN AS SCRIPT

if __name__ == "__main__":
    print("="*80)
    print("NULL MODELS MODULE TEST")
    print("="*80)
    
    print("\n[INFO] This module provides null model functions.")
    print("Please run the full pipeline using:")
    print("  python scripts/run_all.py")
    
    print("\n[OK] Null models module ready.")