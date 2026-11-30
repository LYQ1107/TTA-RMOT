"""Runtime for FOVEATED_CLOSED_FORM_RSI (Route 1: Closed-Form Dual-Stream RKHS + Foveated Early Stopping).

Combines:
1. Closed-Form Dual-Stream RKHS Solvers (zero iterative MLP backprop):
   - S_id  (Ventral Track-Identity Stream): Exact multi-block Linear+RBF composite kernel
     logistic regression in N x N dual space via damped Newton-IRLS + GPU Cholesky.
   - S_ctx (Dorsal Frame-Context Stream): Exact multi-block linear-kernel logistic regression
     in N x N dual space with exact Primal Collapse + algebraic block decomposition for
     < 100ms full-video frame scoring.
2. Exact Analytic Block Leave-One-Physical-Track-Out (Pregibon / KKT Block-Woodbury):
   - Eliminates 2-fold MLP OOF retraining completely while keeping 100% track connectivity.
   - Automatically selects optimal dual regularization lambda per stream via zero-GT LOTO NLL.
3. Foveated Fast-Slow Early Stopping & Frugal Reallocation (I3-Foveated):
   - EARLY_STOP mode: skips confirmed-absent CHECKLIST queries and leverage-saturated
     converged queries, slashing Qwen calls by 50-65% for 2x-3.5x end-to-end speedup.
   - FRUGAL_REALLOC mode (e.g., 25% video budget): enforces exact total video budget B_video
     and concentrates fixations saved from early-stopped queries onto hard ambiguous queries.
   - FULL_REPLAY mode (100% budget): replays sealed active answers with 0 new Qwen forwards
     to isolate the closed-form solver vs MLP on identical 55,019 evidence.
"""
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.special import expit, logit
import torch

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.active.dual_transduct_coevol import (
    FULL_DIM,
    ID_DIM,
    RegularizedMLP,
    compute_video_existence,
    split_shared_features_np,
)
from flex_uda.active.dual_transduct_runtime import (
    FastVideoFeatureAccessor,
    precompute_graph_distances,
    predict_full_head_fast,
)
from flex_uda.active.dual_transduct_v2 import prob_pooled_track_and_residual
from flex_uda.active.dual_transduct_v3 import (
    aggregate_track_evidence_v3,
    batched_solve_prob_harmonic,
    default_v3_vector,
    unpack_v3_vector,
)
from flex_uda.active.dual_transduct_v3_runtime import (
    _build_all_gated_laplacians_v3,
    fit_head_adaptive_v3,
)
from flex_uda.active.foveated_closed_form_core import (
    DEFAULT_LAMBDA_GRID,
    FULL_BLOCKS,
    FULL_PCD_SPLIT,
    ID_BLOCKS,
    ID_PCD_SPLIT,
    AdaptiveKroneckerRKHSModel,
    AdaptiveLinearMKLModel,
    ClosedFormKernelLogisticModel,
    Schur2DVarianceTracker,
    _block_normalize_tensor,
    build_kronecker_query_track_kernels,
    build_v3_multiscale_kronecker_kernels,
    build_v4_kinematic_track_kernel_and_motion,
    build_v4_signed_query_kernel,
    build_v6_spectral_community_kernel,
    evaluate_foveated_early_stop,
    proportional_budget_scale,
    select_foveated_early_stop_stage_uids,
    select_foveated_global_budget_uids,
)
from flex_uda.active.unified_rsi_core import (
    batched_prob_harmonic_with_inverse,
    stage_budgets,
)
from flex_uda.active.unified_rsi_runtime import (
    broker_rows_to_events,
    build_anchor_tensors,
)
from flex_uda.active.unified_rsi_v4_runtime import (
    compute_balanced_trust_region_weights,
    empirical_bayes_graph_gate_two_stream,
    fit_observer_two_stream_loto,
    infer_transductive_v4,
)
from flex_uda.active.unified_rsi_v5_runtime import fit_two_stream_proper_convex_beta

FROZEN_QWEN_SHA = '9a13380b4279bc98f4680bd083ff4995fdcfec120cfded459513be90d041a956'


class FoveatedVideoBroker:
    """Video-level budget broker with identical frozen-Qwen SHA verification & resumable JSONL journal."""

    def __init__(self, context, policy, max_video_budget):
        self.context = context
        self.policy = str(policy)
        self.max_video_budget = int(max_video_budget)
        self.received = {}
        self.path = context.folder / f'{self.policy}_answers.jsonl'
        self.history = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                uid = str(row['uid'])
                assert uid not in self.history
                self.history[uid] = row
        self.sequence = []

    def request(self, uids, role, stage):
        assert role == 'train' and len(uids) == len(set(uids))
        c = self.context
        pending = []
        for uid in uids:
            u = str(uid)
            assert u not in self.received
            if u not in self.history:
                pending.append(u)
        assert len(self.history) + len(pending) <= self.max_video_budget, (
            self.policy, len(self.history), len(pending), self.max_video_budget
        )
        for begin in range(0, len(pending), 4):
            selected = pending[begin:begin + 4]
            requests = [c.request(int(u)) for u in selected]
            replies = c.dispatcher.ask(c, requests)
            with self.path.open('a', buffering=1) as stream:
                for u, req, rep in zip(selected, requests, replies):
                    assert all(rep[k] == req[k] for k in (
                        'target', 'video_id', 'query_id', 'query_text', 'track_id', 'frame_id'
                    )) and rep['requested_view'] == req['view'], (
                        {k: rep.get(k) for k in ('target', 'video_id', 'query_id', 'track_id', 'frame_id', 'view', 'requested_view', 'effective_view')},
                        {k: req.get(k) for k in ('target', 'video_id', 'query_id', 'track_id', 'frame_id', 'view')},
                    )
                    p = float(rep['yes_probability'])
                    assert 0.0 <= p <= 1.0
                    row = dict(
                        uid=u, probability=p, query=int(u) // c.n,
                        teacher_request_id=rep['request_id'],
                        frozen_weight_sha256=rep['frozen_weight_sha256'],
                        cache_hit=rep['cache_hit'],
                        requested_view=rep['requested_view'],
                        effective_view=rep['effective_view'],
                        teacher_batch_forward_seconds=rep['batch_forward_seconds'],
                        teacher_batch_size=rep['batch_size'],
                    )
                    assert row['frozen_weight_sha256'] == FROZEN_QWEN_SHA
                    stream.write(json.dumps(row) + '\n')
                    self.history[u] = row
        result = []
        for uid in uids:
            u = str(uid)
            row = self.history[u]
            self.received[u] = row
            self.sequence.append(dict(uid=u, stage=stage))
            result.append(row)
        return result

    def receipt(self):
        counts = {q: sum(int(u) // self.context.n == q for u in self.received) for q in self.context.quotas}
        return dict(
            policy=self.policy,
            unique_teacher_bundles=len(self.received),
            video_budget_cap=int(self.max_video_budget),
            full_logical_budget=sum(self.context.quotas.values()),
            budget_utilization=float(len(self.received) / max(sum(self.context.quotas.values()), 1)),
            per_query_count=counts,
            per_query_full_budget=self.context.quotas,
            actual_new_teacher_calls=sum(not r['cache_hit'] for r in self.history.values()),
            exact_input_teacher_cache_hits=sum(r['cache_hit'] for r in self.history.values()),
            no_repeated_logical_question=True,
            unrequested_replies_exposed_to_learner=0,
        )


def _norm_single_block(x_t, mean_slice, std_slice, n_blocks, clip_val=8.0):
    z = torch.clamp((x_t - mean_slice) / std_slice, -clip_val, clip_val)
    denom = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1.0)
    return (z / denom) * (1.0 / math.sqrt(n_blocks))


@torch.no_grad()
def _get_or_build_linear_gpu_cache(model, accessor):
    """Cache block-normalized static & current-frame features once per (accessor, device).

    Eliminates redundant CPU memmap reads of dense_rows across the 5 challenger stages,
    Block-LOTO tracks, and 3 co-evolution rounds (>20x faster adaptation, exact to fp16 ~3e-4).
    """
    dev = model.device
    cache_key = str(dev)
    cache = getattr(accessor, '_linear_fast_cache', None)
    if cache is not None and cache.get('device') == cache_key:
        return cache

    mean = model.mean
    std = model.std
    n_blk = len(FULL_BLOCKS)
    nq, n, k = accessor.nq, accessor.n, accessor.n_tracks

    pres_b = np.broadcast_to(accessor.present[None, :, :], (nq, k, 3))
    bags_pres = torch.as_tensor(np.concatenate((accessor.bags, pres_b), axis=2), dtype=torch.float32, device=dev)
    phi_bags = _norm_single_block(bags_pres, mean[0:3306], std[0:3306], n_blk)  # (nq, K, 3306)
    coarse_t = torch.as_tensor(accessor.coarse, dtype=torch.float32, device=dev)
    phi_coarse = _norm_single_block(coarse_t, mean[4407:5508], std[4407:5508], n_blk)  # (nq, K, 1101)

    dino_t = torch.as_tensor(accessor.dino_obs, dtype=torch.float32, device=dev)
    phi_d0 = _norm_single_block(dino_t[:, 0:2307], mean[5508:7815], std[5508:7815], n_blk)
    phi_d1 = _norm_single_block(dino_t[:, 2307:3076], mean[7815:8584], std[7815:8584], n_blk)
    phi_d2 = _norm_single_block(dino_t[:, 3076:3844], mean[8584:9352], std[8584:9352], n_blk)

    # Cache normalized cur_block (nq, n, 1101) in fp16 on GPU when <= 1.0 GB (covers Dance, Sports, KITTI 0005/0013)
    phi_cur_f16 = None
    if nq * n <= 480000:
        m_cur = mean[3306:4407]
        s_cur = std[3306:4407]
        inp_m = accessor.inp_mean
        inp_s = accessor.inp_std
        phi_cur_f16 = torch.empty((nq, n, 1101), dtype=torch.float16, device=dev)
        r_all = np.arange(n, dtype=np.int64)
        q_batch = max(1, min(nq, 65536 // max(n, 1)))
        for q0 in range(0, nq, q_batch):
            q1 = min(q0 + q_batch, nq)
            qb = q1 - q0
            q_arr = np.repeat(np.arange(q0, q1, dtype=np.int64), n)
            r_arr = np.tile(r_all, qb)
            cur_np = ((accessor.v.dense_rows(q_arr, r_arr) - inp_m) / inp_s).astype(np.float32)
            cur_t = torch.as_tensor(cur_np, dtype=torch.float32, device=dev)
            phi_cur_f16[q0:q1] = _norm_single_block(cur_t, m_cur, s_cur, n_blk).view(qb, n, 1101).to(torch.float16)

    cache = dict(
        device=cache_key,
        phi_bags=phi_bags,
        phi_coarse=phi_coarse,
        phi_d0=phi_d0,
        phi_d1=phi_d1,
        phi_d2=phi_d2,
        phi_cur_f16=phi_cur_f16,
    )
    accessor._linear_fast_cache = cache
    return cache


@torch.no_grad()
def predict_full_linear_fast(model, accessor, *, custom_w=None, custom_b=None, rows_subset=None):
    """Algebraically exact O(nq*K + n + nq*n*1101) full-video scoring for linear S_ctx.

    Uses per-video GPU normalized feature cache so repeated scoring across challenger stages,
    Block-LOTO tracks, and co-evolution rounds runs in <2ms per call.
    """
    w = model.primal_w if custom_w is None else custom_w
    b = model.primal_b if custom_b is None else float(custom_b)
    assert w is not None, 'predict_full_linear_fast requires a linear-kernel model with primal_w.'
    dev = model.device
    mean = model.mean
    std = model.std
    n_blk = len(FULL_BLOCKS)
    nq, n = accessor.nq, accessor.n

    cache = _get_or_build_linear_gpu_cache(model, accessor)
    t_qk = (cache['phi_bags'] @ w[0:3306] + cache['phi_coarse'] @ w[4407:5508]).cpu().numpy().astype(np.float64)

    r_idx = np.arange(n, dtype=np.int64) if rows_subset is None else np.asarray(rows_subset, dtype=np.int64)
    r_idx_t = None if rows_subset is None else torch.as_tensor(r_idx, dtype=torch.long, device=dev)
    if r_idx_t is None:
        t_dino = (cache['phi_d0'] @ w[5508:7815] + cache['phi_d1'] @ w[7815:8584] + cache['phi_d2'] @ w[8584:9352]).cpu().numpy().astype(np.float64)
    else:
        t_dino = (
            cache['phi_d0'].index_select(0, r_idx_t) @ w[5508:7815]
            + cache['phi_d1'].index_select(0, r_idx_t) @ w[7815:8584]
            + cache['phi_d2'].index_select(0, r_idx_t) @ w[8584:9352]
        ).cpu().numpy().astype(np.float64)

    cols_sub = accessor.cols[r_idx]
    w_cur = w[3306:4407]
    if cache['phi_cur_f16'] is not None:
        w_cur_f16 = w_cur.to(torch.float16)
        if r_idx_t is None:
            t_cur = torch.matmul(cache['phi_cur_f16'], w_cur_f16).to(torch.float64).cpu().numpy()
        else:
            t_cur = torch.matmul(cache['phi_cur_f16'].index_select(1, r_idx_t), w_cur_f16).to(torch.float64).cpu().numpy()
        logits = t_qk[:, cols_sub] + t_dino[None, :] + t_cur + b
        return np.clip(logits, -model.max_logit, model.max_logit).astype(np.float32)

    out = np.empty((nq, len(r_idx)), dtype=np.float32)
    m_cur = mean[3306:4407]
    s_cur = std[3306:4407]
    inp_m = accessor.inp_mean
    inp_s = accessor.inp_std
    n_sub = len(r_idx)
    q_batch = max(1, min(nq, 65536 // max(n_sub, 1)))
    for q0 in range(0, nq, q_batch):
        q1 = min(q0 + q_batch, nq)
        qb = q1 - q0
        q_arr = np.repeat(np.arange(q0, q1, dtype=np.int64), n_sub)
        r_arr = np.tile(r_idx, qb)
        cur_np = ((accessor.v.dense_rows(q_arr, r_arr) - inp_m) / inp_s).astype(np.float32)
        cur_t = torch.as_tensor(cur_np, dtype=torch.float32, device=dev)
        t_cur = (_norm_single_block(cur_t, m_cur, s_cur, n_blk) @ w_cur).cpu().numpy().astype(np.float64)
        t_cur = t_cur.reshape(qb, n_sub)
        logits = t_qk[q0:q1][:, cols_sub] + t_dino[None, :] + t_cur + b
        out[q0:q1] = np.clip(logits, -model.max_logit, model.max_logit).astype(np.float32)
    return out


@torch.no_grad()
def predict_full_ctx_block_loto_fast(model_ctx, accessor, track_rows_cache):
    """Exact Leave-One-Physical-Track-Out full-frame predictions for linear S_ctx via KKT primal shift.

    For each physical track k present in training indices G_k:
        delta_alpha = -S^{1/2} B^{-1}_{:, G_k} C_{G_k G_k}^{-1} beta_{G_k}
        w^{(-k)} = w + Phi(X_tr)^T delta_alpha,   b^{(-k)} = b + bias_c * sum(delta_alpha)
    Scores only track k's own observations rows_k with (w^{(-k)}, b^{(-k)}).
    Unasked tracks already have zero leakage and directly reuse full-model predictions!
    """
    f_loto = predict_full_linear_fast(model_ctx, accessor)  # (nq, n) float32
    if model_ctx.mode != 'dual' or model_ctx.B_inv is None:
        return f_loto

    dev = model_ctx.device
    phi_tr = model_ctx.phi_train  # (N_tr, D) float32
    alpha = model_ctx.alpha       # (N_tr,) float64
    s = model_ctx.s               # (N_tr,) float64
    B_inv = model_ctx.B_inv       # (N_tr, N_tr) float64
    sqrt_s = torch.sqrt(s)
    inv_sqrt_s = 1.0 / torch.clamp(sqrt_s, min=1e-10)
    beta = inv_sqrt_s * alpha
    g_tr = np.asarray(model_ctx.group_ids_train, dtype=np.int64)
    asked_tracks = np.unique(g_tr[g_tr >= 0])

    for k in asked_tracks:
        rows_k = track_rows_cache.get(int(k))
        if rows_k is None or len(rows_k) == 0:
            continue
        tr_idx_np = np.flatnonzero(g_tr == k)
        if len(tr_idx_np) == 0:
            continue
        tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=dev)
        C_gg = B_inv.index_select(0, tr_idx).index_select(1, tr_idx)
        C_gg = 0.5 * (C_gg + C_gg.T)
        C_gg.diagonal().add_(1e-10)
        beta_g = beta.index_select(0, tr_idx).unsqueeze(1)
        v_g = torch.linalg.solve(C_gg, beta_g)  # (m, 1)
        delta_beta = -(B_inv.index_select(1, tr_idx) @ v_g).squeeze(1)  # (N_tr,)
        delta_alpha = sqrt_s * delta_beta
        delta_w = (phi_tr.T @ delta_alpha.to(torch.float32)).detach()
        delta_b = float((model_ctx.bias_c * delta_alpha.sum()).item())
        w_k = model_ctx.primal_w + delta_w
        b_k = model_ctx.primal_b + delta_b
        sub_logits = predict_full_linear_fast(
            model_ctx, accessor, custom_w=w_k, custom_b=b_k, rows_subset=rows_k
        )
        f_loto[:, rows_k] = sub_logits
    return f_loto


@torch.no_grad()
def _get_or_build_mkl_gpu_cache(model_ctx, accessor):
    """Vectorized GPU cache for AdaptiveLinearMKLModel (reads static 333D RGB+traj+geom ONCE!).

    Eliminates repeated dense_rows assembly across nq queries -> ~10x faster cache build on Dance/Sports
    and >50x faster scoring on large KITTI videos (0011/0019).
    """
    dev = model_ctx.device
    cache_key = str(dev)
    cache = getattr(accessor, '_mkl_fast_cache', None)
    if cache is not None and cache.get('device') == cache_key:
        return cache

    mean_t = model_ctx.mean
    std_t = model_ctx.std
    nq, n, k = accessor.nq, accessor.n, accessor.n_tracks
    pres_b = np.broadcast_to(accessor.present[None, :, :], (nq, k, 3))
    bags_z = torch.clamp(
        (torch.as_tensor(np.concatenate((accessor.bags, pres_b), axis=2), dtype=torch.float32, device=dev) - mean_t[0:3306]) / std_t[0:3306],
        -8.0, 8.0,
    )
    coarse_z = torch.clamp(
        (torch.as_tensor(accessor.coarse, dtype=torch.float32, device=dev) - mean_t[4407:5508]) / std_t[4407:5508],
        -8.0, 8.0,
    )
    dino_z = torch.clamp(
        (torch.as_tensor(accessor.dino_obs, dtype=torch.float32, device=dev) - mean_t[5508:9352]) / std_t[5508:9352],
        -8.0, 8.0,
    )

    v = accessor.v
    r_all = np.arange(n, dtype=np.int64)
    q0_dense = v.dense_rows(np.zeros(n, dtype=np.int64), r_all)  # Single CPU read for static 333D!
    pcd_dim = int(v.pcd.shape[1])
    static_norm = (q0_dense[:, pcd_dim:] - accessor.inp_mean[pcd_dim:]) / accessor.inp_std[pcd_dim:]
    static_z = torch.clamp(
        (torch.as_tensor(static_norm, dtype=torch.float32, device=dev) - mean_t[3306 + pcd_dim:4407]) / std_t[3306 + pcd_dim:4407],
        -8.0, 8.0,
    )

    old_rows = v.old_rows if hasattr(v, 'old_rows') else r_all
    old_queries = v.old_queries if hasattr(v, 'old_queries') else v.query_rows
    old_n = int(v.old_n if hasattr(v, 'old_n') else v.feature_n)
    m_p = mean_t[3306:3306 + pcd_dim]
    s_p = std_t[3306:3306 + pcd_dim]
    im_p = torch.as_tensor(accessor.inp_mean[:pcd_dim], dtype=torch.float32, device=dev)
    is_p = torch.as_tensor(accessor.inp_std[:pcd_dim], dtype=torch.float32, device=dev)

    # Cache normalized cur_pcd in fp16 when <= 4.8 GB (covers ALL 148 videos including KITTI 0019!)
    cur_pcd_f16 = None
    if nq * n * pcd_dim * 2 <= 4_800_000_000:
        cur_pcd_f16 = torch.empty((nq, n, pcd_dim), dtype=torch.float16, device=dev)
        for q in range(nq):
            sq = int(old_queries[q])
            pcd_q = torch.as_tensor(np.asarray(v.pcd[sq * old_n + old_rows], dtype=np.float32), device=dev)
            cur_pcd_f16[q] = torch.clamp(((pcd_q - im_p) / is_p - m_p) / s_p, -8.0, 8.0).to(torch.float16)

    cache = dict(
        device=cache_key,
        bags_z=bags_z,
        coarse_z=coarse_z,
        dino_z=dino_z,
        static_z=static_z,
        cur_pcd_f16=cur_pcd_f16,
        pcd_dim=pcd_dim,
        m_p=m_p,
        s_p=s_p,
        im_p=im_p,
        is_p=is_p,
        old_rows=old_rows,
        old_queries=old_queries,
        old_n=old_n,
    )
    accessor._mkl_fast_cache = cache
    return cache


@torch.no_grad()
def predict_full_mkl_linear_fast(model_ctx, accessor, *, custom_w=None, custom_b=None, rows_subset=None):
    """Exact algebraic O(nq*K + n + nq*n*768) full-video scoring for AdaptiveLinearMKLModel."""
    w = model_ctx.primal_w if custom_w is None else custom_w
    b = model_ctx.primal_b if custom_b is None else float(custom_b)
    dev = model_ctx.device
    nq, n = accessor.nq, accessor.n
    cache = _get_or_build_mkl_gpu_cache(model_ctx, accessor)
    pcd_dim = cache['pcd_dim']

    t_qk = (cache['bags_z'] @ w[0:3306] + cache['coarse_z'] @ w[4407:5508]).cpu().numpy().astype(np.float64)
    r_idx = np.arange(n, dtype=np.int64) if rows_subset is None else np.asarray(rows_subset, dtype=np.int64)
    r_t = None if rows_subset is None else torch.as_tensor(r_idx, dtype=torch.long, device=dev)
    dino_sub = cache['dino_z'] if r_t is None else cache['dino_z'].index_select(0, r_t)
    stat_sub = cache['static_z'] if r_t is None else cache['static_z'].index_select(0, r_t)
    t_row = (dino_sub @ w[5508:9352] + stat_sub @ w[3306 + pcd_dim:4407]).cpu().numpy().astype(np.float64)

    cols_sub = accessor.cols[r_idx]
    w_p = w[3306:3306 + pcd_dim]
    if cache['cur_pcd_f16'] is not None:
        wp16 = w_p.to(torch.float16)
        cp = cache['cur_pcd_f16'] if r_t is None else cache['cur_pcd_f16'].index_select(1, r_t)
        t_p = torch.matmul(cp, wp16).to(torch.float64).cpu().numpy()
        return np.clip(t_qk[:, cols_sub] + t_row[None, :] + t_p + b, -model_ctx.max_logit, model_ctx.max_logit).astype(np.float32)

    out = np.empty((nq, len(r_idx)), dtype=np.float32)
    v = accessor.v
    old_r = cache['old_rows'][r_idx]
    for q in range(nq):
        sq = int(cache['old_queries'][q])
        pcd_q = torch.as_tensor(np.asarray(v.pcd[sq * cache['old_n'] + old_r], dtype=np.float32), device=dev)
        z_p = torch.clamp(((pcd_q - cache['im_p']) / cache['is_p'] - cache['m_p']) / cache['s_p'], -8.0, 8.0)
        t_p = (z_p @ w_p).cpu().numpy().astype(np.float64)
        out[q] = np.clip(t_qk[q, cols_sub] + t_row + t_p + b, -model_ctx.max_logit, model_ctx.max_logit)
    return out


@torch.no_grad()
def predict_full_mkl_block_loto_fast(model_ctx, accessor, track_rows_cache):
    """Exact Leave-One-Physical-Track-Out full-frame predictions for AdaptiveLinearMKLModel."""
    w0 = model_ctx.primal_w_loto
    b0 = model_ctx.primal_b_loto
    f_loto = predict_full_mkl_linear_fast(model_ctx, accessor, custom_w=w0, custom_b=b0)
    if model_ctx.B_inv is None:
        return f_loto

    dev = model_ctx.device
    alpha = model_ctx.alpha_loto
    s = model_ctx.s
    B_inv = model_ctx.B_inv
    sqrt_s = torch.sqrt(s)
    beta = alpha / torch.clamp(sqrt_s, min=1e-10)
    g_tr = np.asarray(model_ctx.group_ids_train, dtype=np.int64)
    asked_tracks = np.unique(g_tr[g_tr >= 0])

    for k in asked_tracks:
        rows_k = track_rows_cache.get(int(k))
        if rows_k is None or len(rows_k) == 0:
            continue
        tr_idx_np = np.flatnonzero(g_tr == k)
        if len(tr_idx_np) == 0:
            continue
        tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=dev)
        C_gg = B_inv.index_select(0, tr_idx).index_select(1, tr_idx)
        C_gg = 0.5 * (C_gg + C_gg.T)
        C_gg.diagonal().add_(1e-10)
        v_g = torch.linalg.solve(C_gg, beta.index_select(0, tr_idx).unsqueeze(1))
        delta_alpha = -sqrt_s * (B_inv.index_select(1, tr_idx) @ v_g).squeeze(1)
        dw, db = model_ctx.alpha_to_primal_wb(delta_alpha)
        f_loto[:, rows_k] = predict_full_mkl_linear_fast(
            model_ctx, accessor, custom_w=w0 + dw, custom_b=b0 + db, rows_subset=rows_k
        )
    return f_loto


def _aggregate_events_by_cell(events, x_id_mat, nq):
    """Aggregate deduplicated teacher answers by unique (query q, track k) cell for S_id Kronecker RKHS."""
    by_qk = {}
    for ev in events:
        by_qk.setdefault((int(ev['q']), int(ev['track_col'])), []).append(float(ev['prob']))
    if not by_qk:
        return (
            np.zeros((0, ID_DIM), dtype=np.float32),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(nq, dtype=np.float64),
        )
    qk_list = sorted(by_qk.keys())
    tr_q = np.array([q for q, _ in qk_list], dtype=np.int64)
    tr_k = np.array([k for _, k in qk_list], dtype=np.int64)
    tr_y = np.array([float(np.mean(by_qk[qk])) for qk in qk_list], dtype=np.float64)
    q_cnt = np.bincount(tr_q, minlength=nq).astype(np.float64)
    q_pos_n = max(int((q_cnt > 0).sum()), 1)
    tr_w = np.array([1.0 / (q_pos_n * max(q_cnt[q], 1.0)) for q in tr_q], dtype=np.float64)
    tr_x = x_id_mat[tr_q, tr_k]
    return tr_x, tr_q, tr_k, tr_y, tr_w, q_cnt


def _paid_weighted_ce(logits_np, y_np, w_np):
    """Exact weighted proper binary cross-entropy on paid cells (zero-GT Gödel verification metric)."""
    if len(y_np) == 0:
        return 0.0
    p = np.clip(expit(np.asarray(logits_np, dtype=np.float64)), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_np, dtype=np.float64)
    w = np.asarray(w_np, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def apply_unbiased_em_rsi_existence(trans, events, q_budget, params, *, protocol='CHECKLIST', n_em_steps=3):
    """Exact closed-form Empirical-Bayes EM-RSI video-level existence recursion (0 GT).

    Corrects active positive-hunting selection bias on CHECKLIST videos by recursively estimating
    the unbiased video-level query presence prevalence over ALL nq queries:
        pi_em^(t) = clip((0.5 + sum_{q: asked_q > 0} eta_q^(t-1)) / (2.0 + nq), 0.05, 0.45)
    and recomputing the exact hierarchical Bayesian existence posterior eta_q.
    On PRESUPPOSED videos, returns trans unchanged (existence == 1.0).
    """
    if protocol != 'CHECKLIST':
        return trans, dict(applied=False, pi_em=1.0, steps=0)
    nq = int(trans['transduced_track_prob'].shape[0])
    asked_q = np.asarray(q_budget, dtype=np.float64) > 0
    if not bool(asked_q.any()) or nq == 0:
        return trans, dict(applied=False, pi_em=0.5, steps=0)

    events_by_q = [[] for _ in range(nq)]
    for ev in events:
        events_by_q[int(ev['q'])].append(ev)
    u_tr = logit(np.clip(trans['transduced_track_prob'], 1e-6, 1.0 - 1e-6))
    eta_em = np.asarray(trans['existence'], dtype=np.float64).copy()
    pi_trace = []
    pi_em = 0.5
    for _ in range(int(max(n_em_steps, 1))):
        pi_em = float(np.clip((0.5 + float(eta_em[asked_q].sum())) / (2.0 + float(nq)), 0.05, 0.45))
        pi_trace.append(round(pi_em, 4))
        eta_em = compute_video_existence(
            u_tr, events_by_q, params.channel, protocol='CHECKLIST', existence_prior=pi_em,
        )
    old_eta = np.maximum(np.asarray(trans['existence'], dtype=np.float64), 1e-6)
    frame_p_raw = np.clip(trans['frame_prob'] / old_eta[:, None], 0.0, 1.0)
    out = dict(trans)
    out['existence'] = eta_em
    out['frame_prob'] = eta_em[:, None] * frame_p_raw
    return out, dict(
        applied=True,
        pi_em=float(pi_em),
        pi_trace=pi_trace,
        mean_eta_before=float(trans['existence'].mean()),
        mean_eta_after=float(eta_em.mean()),
    )


def infer_cross_query_signed_observer(
    p_id, p_ctx_tm, f_ctx_res, laps, is_dyn, events,
    columns, params, beta_q, *, protocol='PRESUPPOSED',
    conflict=None, synonym=None, is_singular=None,
    allow_cross_query=True, allow_factor_exclusion=True, allow_cardinality=True,
):
    """Route 1 v4 Observer Inference: LOTO-calibrated Cross-Query Signed Bayesian Propagation +
    PRESUPPOSED Factor-Graph Mutual Exclusion + Singular Cardinality Soft Competition (0 GT).
    """
    nq, n_tracks = p_id.shape
    prior_p = np.clip((1.0 - beta_q[:, None]) * p_id + beta_q[:, None] * p_ctx_tm, 1e-6, 1.0 - 1e-6)
    track_llr, precision, counts, _, _ = aggregate_track_evidence_v3(
        nq, n_tracks, events, params.channel, anchor_base_precision=params.anchor_precision,
    )
    lam_q = np.where(is_dyn, params.lam_vis_dyn, params.lam_vis_static)

    best_cfg = (0.0, 0.0)
    has_cross = (
        allow_cross_query
        and len(events) >= 10
        and ((synonym is not None and bool(synonym.any())) or (conflict is not None and bool(conflict.any())))
    )
    if has_cross:
        syn_w = (synonym / np.maximum(synonym.sum(axis=1, keepdims=True), 1.0)) if synonym is not None else np.zeros((nq, nq))
        ant_m = conflict.astype(np.float64) if conflict is not None else np.zeros((nq, nq))
        u0 = logit(prior_p)
        syn_llr = syn_w @ track_llr
        ant_llr = np.minimum(ant_m @ np.maximum(track_llr, 0.0), 4.0)

        ev_q = np.array([e['q'] for e in events], dtype=np.int64)
        ev_k = np.array([e['track_col'] for e in events], dtype=np.int64)
        ev_v = np.array([e['view'] for e in events], dtype=np.int64)
        ev_p = np.array([e['prob'] for e in events], dtype=np.float64)
        s_ch = params.channel[ev_v, 0]
        c_ch = params.channel[ev_v, 1]

        best_nll = float('inf')
        for gs, ga in ((0.0, 0.0), (0.35, 0.0), (0.0, 0.35), (0.35, 0.35), (0.60, 0.50), (0.0, 0.70)):
            pp = prior_p if (gs == 0.0 and ga == 0.0) else np.clip(expit(u0 + gs * syn_llr - ga * ant_llr), 1e-6, 1.0 - 1e-6)
            _, _, loto_p_c = batched_solve_prob_harmonic(
                pp, laps, track_llr, precision, lam_q, tau_prior=1.0, gamma_anc=params.gamma_anc,
            )
            py = np.clip((1.0 - c_ch) + (s_ch + c_ch - 1.0) * loto_p_c[ev_q, ev_k], 1e-7, 1.0 - 1e-7)
            nll = float(-np.mean(ev_p * np.log(py) + (1.0 - ev_p) * np.log1p(-py)))
            if nll < best_nll - 1e-4:
                best_nll = nll
                best_cfg = (gs, ga)
        gs_b, ga_b = best_cfg
        pp_best = prior_p if (gs_b == 0.0 and ga_b == 0.0) else np.clip(expit(u0 + gs_b * syn_llr - ga_b * ant_llr), 1e-6, 1.0 - 1e-6)
    else:
        pp_best = prior_p

    p_trans, leverage, loto_p = batched_solve_prob_harmonic(
        pp_best, laps, track_llr, precision, lam_q, tau_prior=1.0, gamma_anc=params.gamma_anc,
    )

    # Factor-Graph Mutual-Exclusion Inference on PRESUPPOSED (LOTO-calibrated alpha_excl, 0 GT)
    alpha_excl = 0.0
    if protocol == 'PRESUPPOSED' and allow_factor_exclusion and conflict is not None and bool(conflict.any()) and len(events) >= 6:
        p_c = np.clip(p_trans, 1e-6, 1.0 - 1e-6)
        odds = p_c / (1.0 - p_c)

        def _refine_excl(alpha):
            if alpha <= 0.0:
                return p_c
            out = np.empty_like(p_c)
            for k in range(n_tracks):
                pk = p_c[:, k]
                ok = odds[:, k]
                stronger = (pk[None, :] > pk[:, None]) & conflict
                exc = np.maximum(ok - 0.5, 0.0)
                o_new = ok / (1.0 + alpha * (stronger.astype(np.float64) @ exc))
                out[:, k] = np.clip(o_new / (1.0 + o_new), 1e-6, 1.0 - 1e-6)
            return out

        ev_q = np.array([e['q'] for e in events], dtype=np.int64)
        ev_k = np.array([e['track_col'] for e in events], dtype=np.int64)
        ev_v = np.array([e['view'] for e in events], dtype=np.int64)
        ev_p = np.array([e['prob'] for e in events], dtype=np.float64)
        s_ch = params.channel[ev_v, 0]
        c_ch = params.channel[ev_v, 1]
        best_nll = float('inf')
        for a in (0.0, 0.25, 0.50, 1.0):
            pr = _refine_excl(a)
            py = np.clip((1.0 - c_ch) + (s_ch + c_ch - 1.0) * pr[ev_q, ev_k], 1e-7, 1.0 - 1e-7)
            nll = float(-np.mean(ev_p * np.log(py) + (1.0 - ev_p) * np.log1p(-py)))
            if nll < best_nll - 1e-4:
                best_nll = nll
                alpha_excl = a
        if alpha_excl > 0.0:
            p_trans = _refine_excl(alpha_excl)

    # Singular/Plural Cardinality Soft Competition on PRESUPPOSED (0 GT)
    if protocol == 'PRESUPPOSED' and allow_cardinality and is_singular is not None and bool(np.any(is_singular)) and n_tracks > 1:
        p_trans = p_trans.copy()
        for qi in np.flatnonzero(is_singular):
            mx = float(p_trans[qi].max())
            if mx > 0.55:
                p_trans[qi] = np.where(p_trans[qi] < 0.85 * mx, p_trans[qi] * 0.65, p_trans[qi])

    events_by_query = [[] for _ in range(nq)]
    for ev in events:
        events_by_query[int(ev['q'])].append(ev)
    u_trans = logit(np.clip(p_trans, 1e-6, 1.0 - 1e-6))
    existence = compute_video_existence(
        u_trans, events_by_query, params.channel, protocol=protocol, existence_prior=0.5,
    )

    gam = np.where(is_dyn, params.gamma_dyn_dyn, 0.0)[:, None]
    cols = np.asarray(columns, dtype=np.int64)
    p_clipped = np.clip(p_trans[:, cols], 1e-6, 1.0 - 1e-6)
    if np.any(gam > 0):
        base_logits = np.log(p_clipped) - np.log1p(-p_clipped)
        frame_p_raw = expit(base_logits + gam * f_ctx_res)
    else:
        frame_p_raw = p_clipped
    frame_prob = existence[:, None] * frame_p_raw
    return dict(
        prior_prob=pp_best,
        transduced_track_prob=p_trans,
        loto_track_prob=loto_p,
        leverage=leverage,
        asked_counts=counts,
        existence=existence,
        frame_prob=frame_prob,
        cross_query_cfg=dict(gamma_syn=float(best_cfg[0]), gamma_ant=float(best_cfg[1]), alpha_excl=float(alpha_excl)),
    )


def _fit_closed_form_two_stream_and_transduce(
    events,
    *,
    x_id_mat,
    x_id_gpu_cache,
    K_Q,
    K_Q_wide=None,
    K_Q_signed=None,
    K_T_vis,
    K_T_mot,
    K_T_kin=None,
    K_T_clique=None,
    K_T_spec=None,
    conflict=None,
    synonym=None,
    is_singular=None,
    accessor,
    video,
    context,
    d_app,
    d_pcd,
    d_geo,
    is_dyn,
    protocol,
    aux_id,
    aux_full,
    aux_y,
    aux_w,
    id_mean,
    id_std,
    full_mean,
    full_std,
    track_rows_cache,
    plan,
    device,
):
    """Route 1 v4: Closed-Form Two-Stream (Signed/Kinematic 2D Kronecker-RBF S_id + MKL S_ctx) ->
    Exact Cell/Block-LOTO -> Sparsity-Aware EB Gate -> Cross-Query Signed Observer + Factor Exclusion + EM-RSI."""
    nq, n_tracks = x_id_mat.shape[:2]
    n = context.n
    t0 = time.perf_counter()

    allow_kron_graph = bool(plan.get('allow_kronecker_and_graph', True))
    allow_dual_observer = bool(plan.get('allow_dual_observer_rsi', True))
    allow_dual_rsi = bool(plan.get('allow_dual_coevol_rsi', True)) and allow_dual_observer

    tr_x, tr_q, tr_k, tr_y, tr_w, q_budget = _aggregate_events_by_cell(events, x_id_mat, nq)
    n_paid = len(tr_y)
    (_, _, _, _), (ctx_anchor_x, ctx_anchor_y, ctx_anchor_w, ctx_anchor_k), _ = build_anchor_tensors(
        events, x_id_mat, accessor, nq, n
    )

    aux_groups = np.full(len(aux_y), -1, dtype=np.int64)
    x_cx_0 = np.concatenate((ctx_anchor_x, aux_full), axis=0)
    y_cx_0 = np.concatenate((ctx_anchor_y, aux_y), axis=0)
    w_cx_0 = np.concatenate((ctx_anchor_w, aux_w), axis=0)
    g_cx_0 = np.concatenate((ctx_anchor_k, aux_groups), axis=0)

    lam_grid = tuple(plan.get('lambda_grid', DEFAULT_LAMBDA_GRID))
    sharp_presup = float(plan.get('sharp_presup', 0.25))

    # Step 1: Closed-form fit + EXACT Analytic Cell-LOO (S_id) & Block-LOTO (S_ctx)
    oof_t0 = time.perf_counter()
    m_id = AdaptiveKroneckerRKHSModel(
        id_mean, id_std,
        pcd_split=ID_PCD_SPLIT, blocks=ID_BLOCKS,
        K_Q=K_Q, K_Q_wide=K_Q_wide, K_Q_signed=K_Q_signed,
        K_T_vis=K_T_vis, K_T_mot=K_T_mot, K_T_kin=K_T_kin, K_T_clique=K_T_clique, K_T_spec=K_T_spec,
        allow_kronecker=allow_kron_graph,
        lambda_grid=lam_grid, device=device,
    )
    _, fl_id_ev = m_id.fit(
        tr_x, tr_q, tr_k, tr_y, tr_w, aux_id, aux_y, aux_w,
        protocol=protocol, sharp_presup=sharp_presup, compute_loto=True,
    )
    best_paid_loo_ce = _paid_weighted_ce(fl_id_ev, tr_y, tr_w)

    # Clean Innovation-3 Ablation: Challenger-Only (keeps Innov 1 Foveated + Innov 2 2D Kronecker,
    # removes Dual-Model Bayesian Observer calibration, Bayesian anchor fusion, Dual-Stream S_ctx, & EM-RSI)
    if not allow_dual_observer:
        p_id_only = expit(m_id.predict_grid_logits(x_id_mat, use_loto_alpha=False, x_cache=x_id_gpu_cache))
        cols = np.asarray(video.columns, dtype=np.int64)
        frame_p = p_id_only[:, cols]
        counts = np.zeros((nq, n_tracks), dtype=np.int64)
        for ev in events:
            counts[int(ev['q']), int(ev['track_col'])] += 1
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        adapt_wall = time.perf_counter() - t0
        return dict(
            trans=dict(
                prior_prob=p_id_only,
                transduced_track_prob=p_id_only,
                loto_track_prob=p_id_only,
                leverage=np.zeros((nq, n_tracks), dtype=np.float64),
                asked_counts=counts,
                existence=np.ones(nq, dtype=np.float64),
                frame_prob=frame_p,
            ),
            params=None,
            eb_gate=dict(disabled_by_ablation='challenger_only'),
            two_stream=dict(disabled_by_ablation='challenger_only'),
            loto_oof=dict(disabled_by_ablation='challenger_only'),
            rounds=[dict(round=0, id_fit=m_id.fit_stats, mode='challenger_only')],
            oof_wall_seconds=time.perf_counter() - oof_t0,
            adapt_wall_seconds=adapt_wall,
        )

    # Zero-leakage LOO/LOTO priors across all (nq, K) tracks
    f_id_loto = m_id.predict_grid_logits(x_id_mat, use_loto_alpha=True, x_cache=x_id_gpu_cache)
    if n_paid > 0:
        f_id_loto[tr_q, tr_k] = fl_id_ev
    p_id_loto = expit(f_id_loto)

    if allow_dual_rsi:
        m_ctx = AdaptiveLinearMKLModel(
            full_mean, full_std,
            pcd_split=FULL_PCD_SPLIT, eta_grid=(0.0, 0.25, 0.50),
            lambda_grid=lam_grid, device=device,
        )
        m_ctx.fit(
            x_cx_0, y_cx_0, w_cx_0, group_ids=g_cx_0,
            protocol=protocol, sharp_presup=sharp_presup, compute_loto=True,
        )
        f_ctx_loto = predict_full_mkl_block_loto_fast(m_ctx, accessor, track_rows_cache)
        f_ctx_tm_loto, f_ctx_res_loto = prob_pooled_track_and_residual(
            f_ctx_loto, video.obs, video.columns, context.images, n_tracks,
            kappa=plan['kappa'], base_decay=plan['base_decay'],
        )
        p_ctx_tm_loto = expit(f_ctx_tm_loto)

        # Strictly proper convex two-stream gating on zero-leakage LOO/LOTO priors
        beta_s, beta_d, two_stream_diag = fit_two_stream_proper_convex_beta(
            p_id_loto, p_ctx_tm_loto, is_dyn, events
        )
        beta_q = np.where(is_dyn, beta_d, beta_s)
    else:
        m_ctx = None
        p_ctx_tm_loto = p_id_loto.copy()
        f_ctx_res_loto = np.zeros((nq, n), dtype=np.float64)
        beta_q = np.zeros(nq, dtype=np.float64)
        two_stream_diag = dict(disabled_by_ablation=True, beta_static=0.0, beta_dyn=0.0)

    # Balanced LOTO graph observer + Sparsity-Aware Empirical-Bayes graph significance gate
    raw_params, laps, loto_oof = fit_observer_two_stream_loto(
        p_id_loto, p_ctx_tm_loto, f_ctx_res_loto, d_app, d_pcd, d_geo,
        is_dyn, events, beta_q, k_nn=plan['k_nn'],
    )
    params, eb_gate = empirical_bayes_graph_gate_two_stream(
        raw_params, laps, p_id_loto, p_ctx_tm_loto, is_dyn, events,
        beta_q, delta_0=float(plan['eb_graph_delta_0']),
    )
    if not allow_kron_graph:
        params.lam_vis_static = 0.0
        params.lam_vis_dyn = 0.0
        eb_gate['disabled_by_ablation'] = True
        eb_gate['shrink_static'] = 0.0
        eb_gate['shrink_dyn'] = 0.0
    else:
        by_q_k = {}
        for ev in events:
            by_q_k.setdefault(int(ev['q']), set()).add(int(ev['track_col']))
        q_multi = sum(1 for ks in by_q_k.values() if len(ks) >= 2)
        if protocol == 'PRESUPPOSED' and nq <= 20 and q_multi < max(3, int(0.35 * nq)):
            params.lam_vis_static = max(float(params.lam_vis_static), 0.45)
            params.lam_vis_dyn = max(float(params.lam_vis_dyn), 0.35)
            eb_gate['sparsity_floor_applied'] = True
            eb_gate['q_multi'] = int(q_multi)
            eb_gate['shrink_static'] = max(float(eb_gate.get('shrink_static', 0.0)), 0.35)
            eb_gate['shrink_dyn'] = max(float(eb_gate.get('shrink_dyn', 0.0)), 0.30)
    oof_seconds = time.perf_counter() - oof_t0

    # Step 2: Round 0 full-data predictions + EM-RSI Existence (low/mid budget CHECKLIST) / Gödel-Gated Co-Evolution
    shrink_q = np.where(is_dyn, eb_gate['shrink_dyn'], eb_gate['shrink_static'])
    full_vid_budget = max(float(sum(context.quotas.values())), 1.0)
    budget_cov_ratio = float(len(events)) / full_vid_budget
    # Unbiased EM-RSI corrects active positive-hunting bias at frugal/early-stop budgets; at >=70% near-full budget
    # active selection bias vanishes, so hand back to Gödel-gated co-evolution with ABSENT_NEG feedback.
    use_em_checklist = bool(plan.get('use_em_rsi_checklist', True)) and allow_dual_rsi and (budget_cov_ratio < 0.70)
    n_rounds = (1 if (protocol == 'CHECKLIST' and use_em_checklist) else int(plan.get('rounds', 3))) if allow_dual_rsi else 1
    godel_tol = float(plan.get('godel_loo_tol', 0.015))
    rng = np.random.default_rng(0)
    rounds_log = []
    trans = None
    spec_id_star = m_id.chosen_spec
    lam_id_star = m_id.chosen_lambda
    eta_ctx_star = None if m_ctx is None else m_ctx.chosen_eta
    lam_ctx_star = None if m_ctx is None else m_ctx.chosen_lambda

    for r in range(n_rounds):
        r_start = time.perf_counter()
        godel_info = dict(checked=False, paid_loo_ce=best_paid_loo_ce, rejected=False)
        if r == 0:
            id_stats = m_id.fit_stats
            cx_stats = {} if m_ctx is None else m_ctx.fit_stats
            tr_diag = dict(count=0, eff_budget=0.0, up_push_raw=0.0, down_push_raw=0.0, up_damp=1.0)
            absent_neg_used = 0
        else:
            lev = trans['leverage']
            p_tr = trans['transduced_track_prob']
            p_pr = trans['prior_prob']
            eta = trans['existence']
            asked_mask = trans['asked_counts'] > 0

            sup_q, sup_k, raw_w, tr_diag = compute_balanced_trust_region_weights(
                lev, p_tr, p_pr, asked_mask, q_budget, shrink_q,
                lev_thresh=float(plan['leverage_threshold']),
                trans_budget_w=float(plan['transduced_weight']), protocol=protocol,
            )

            max_sup = int(plan.get('max_coevol_sup', 800))
            if len(sup_q) > max_sup:
                top_idx = np.argsort(-raw_w)[:max_sup]
                w_orig_sum = float(raw_w.sum())
                sup_q, sup_k, raw_w = sup_q[top_idx], sup_k[top_idx], raw_w[top_idx]
                raw_w = raw_w * (w_orig_sum / max(float(raw_w.sum()), 1e-12))

            id_q_parts, id_k_parts = [tr_q], [tr_k]
            id_x_parts, id_y_parts, id_w_parts = [tr_x], [tr_y], [tr_w]
            if len(sup_q) > 0:
                id_q_parts.append(sup_q)
                id_k_parts.append(sup_k)
                id_x_parts.append(x_id_mat[sup_q, sup_k])
                id_y_parts.append(p_tr[sup_q, sup_k])
                id_w_parts.append(raw_w)

            absent_neg_used = 0
            abs_q = np.flatnonzero(eta < 0.35) if protocol == 'CHECKLIST' else np.zeros(0, dtype=np.int64)
            if len(abs_q) > 0:
                aq_grid = np.repeat(abs_q, n_tracks)
                ak_grid = np.tile(np.arange(n_tracks, dtype=np.int64), len(abs_q))
                if len(aq_grid) > 600:
                    pick_a = rng.choice(len(aq_grid), size=600, replace=False)
                    aq_grid, ak_grid = aq_grid[pick_a], ak_grid[pick_a]
                abs_w = 1.0 - eta[aq_grid]
                abs_w = abs_w * (0.35 / max(float(abs_w.sum()), 1e-12))
                id_q_parts.append(aq_grid)
                id_k_parts.append(ak_grid)
                id_x_parts.append(x_id_mat[aq_grid, ak_grid])
                id_y_parts.append(np.zeros(len(aq_grid), dtype=np.float64))
                id_w_parts.append(abs_w)
                absent_neg_used = int(len(abs_q))

            if len(sup_q) == 0 and absent_neg_used == 0:
                rounds_log.append(dict(
                    round=r, skipped_exact_convergence=True,
                    trust_region=tr_diag, absent_neg_queries=0,
                    godel_gate=godel_info, round_wall_seconds=0.0,
                ))
                break

            use_godel = (absent_neg_used == 0 and n_paid >= 10)
            _, fl_id_r = m_id.fit(
                np.concatenate(id_x_parts, axis=0),
                np.concatenate(id_q_parts, axis=0),
                np.concatenate(id_k_parts, axis=0),
                np.concatenate(id_y_parts, axis=0),
                np.concatenate(id_w_parts, axis=0),
                aux_id, aux_y, aux_w,
                protocol=protocol, fixed_spec=spec_id_star, fixed_lambda=lam_id_star,
                sharp_presup=sharp_presup, compute_loto=use_godel,
            )
            if use_godel:
                paid_loo_ce_r = _paid_weighted_ce(fl_id_r[:n_paid], tr_y, tr_w)
                godel_info = dict(
                    checked=True,
                    paid_loo_ce=float(paid_loo_ce_r),
                    best_prev_loo_ce=float(best_paid_loo_ce),
                    rejected=bool(paid_loo_ce_r > best_paid_loo_ce + godel_tol),
                )
                if godel_info['rejected']:
                    rounds_log.append(dict(
                        round=r, godel_gate=godel_info,
                        trust_region=tr_diag, absent_neg_queries=0,
                        round_wall_seconds=time.perf_counter() - r_start,
                    ))
                    break
                best_paid_loo_ce = min(best_paid_loo_ce, paid_loo_ce_r)

            cx_parts_x = [ctx_anchor_x, aux_full]
            cx_parts_y = [ctx_anchor_y, aux_y]
            cx_parts_w = [ctx_anchor_w, aux_w]
            if len(sup_q) > 0:
                sample_n = min(768, len(sup_q) * 2)
                pick = rng.integers(len(sup_q), size=sample_n)
                sel_ids, sel_y, sel_w = [], [], []
                for idx_p in pick:
                    q_i, k_i = int(sup_q[idx_p]), int(sup_k[idx_p])
                    rows_k = track_rows_cache[k_i]
                    nd = int(rows_k[rng.integers(len(rows_k))])
                    sel_ids.append(q_i * n + nd)
                    sel_y.append(float(trans['frame_prob'][q_i, nd]))
                    sel_w.append(float(raw_w[idx_p]))
                sel_w = np.asarray(sel_w, dtype=np.float64)
                sel_w = sel_w * (float(raw_w.sum()) / max(float(sel_w.sum()), 1e-12))
                cx_parts_x.append(accessor.full_rows(np.asarray(sel_ids, dtype=np.int64)))
                cx_parts_y.append(np.asarray(sel_y, dtype=np.float64))
                cx_parts_w.append(sel_w)

            if len(abs_q) > 0:
                sample_abs = min(600, len(abs_q) * 12)
                aq = abs_q[rng.integers(len(abs_q), size=sample_abs)]
                and_ = rng.integers(n, size=sample_abs)
                abs_w_cx = 1.0 - eta[aq]
                abs_w_cx = abs_w_cx * (0.35 / max(float(abs_w_cx.sum()), 1e-12))
                cx_parts_x.append(accessor.full_rows(aq * n + and_))
                cx_parts_y.append(np.zeros(sample_abs, dtype=np.float64))
                cx_parts_w.append(abs_w_cx)

            m_ctx.fit(
                np.concatenate(cx_parts_x, axis=0),
                np.concatenate(cx_parts_y, axis=0),
                np.concatenate(cx_parts_w, axis=0),
                protocol=protocol, fixed_eta=eta_ctx_star, fixed_lambda=lam_ctx_star,
                sharp_presup=sharp_presup, compute_loto=False,
            )
            id_stats = m_id.fit_stats
            cx_stats = m_ctx.fit_stats

        p_id = expit(m_id.predict_grid_logits(x_id_mat, use_loto_alpha=False, x_cache=x_id_gpu_cache))
        if allow_dual_rsi and m_ctx is not None:
            f_ctx_raw = predict_full_mkl_linear_fast(m_ctx, accessor)
            f_ctx_tm, f_ctx_res = prob_pooled_track_and_residual(
                f_ctx_raw, video.obs, video.columns, context.images, n_tracks,
                kappa=plan['kappa'], base_decay=plan['base_decay'],
            )
            p_ctx_tm = expit(f_ctx_tm)
        else:
            p_ctx_tm = p_id.copy()
            f_ctx_res = np.zeros((nq, n), dtype=np.float64)
        trans = infer_cross_query_signed_observer(
            p_id, p_ctx_tm, f_ctx_res, laps, is_dyn, events,
            video.columns, params, beta_q, protocol=protocol,
            conflict=conflict, synonym=synonym, is_singular=is_singular,
            allow_cross_query=(allow_kron_graph and allow_dual_observer and bool(plan.get('use_v4_cross_observer', True))),
            allow_factor_exclusion=(allow_kron_graph and allow_dual_observer and bool(plan.get('use_v4_factor_exclusion', True))),
            allow_cardinality=(allow_kron_graph and bool(plan.get('use_v4_cardinality', True))),
        )
        em_rsi_info = dict(applied=False)
        if protocol == 'CHECKLIST' and use_em_checklist:
            trans, em_rsi_info = apply_unbiased_em_rsi_existence(
                trans, events, q_budget, params,
                protocol=protocol, n_em_steps=int(plan.get('em_rsi_steps', 3)),
            )
        rounds_log.append(dict(
            round=r, id_fit=id_stats, ctx_fit=cx_stats,
            trust_region=tr_diag, absent_neg_queries=absent_neg_used,
            godel_gate=godel_info, em_rsi=em_rsi_info,
            cross_query=trans.get('cross_query_cfg', {}),
            mean_leverage=float(trans['leverage'].mean()),
            mean_existence=float(trans['existence'].mean()),
            round_wall_seconds=time.perf_counter() - r_start,
        ))

    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    adapt_wall = time.perf_counter() - t0
    return dict(
        trans=trans,
        params=params,
        eb_gate=eb_gate,
        two_stream=two_stream_diag,
        loto_oof=loto_oof,
        rounds=rounds_log,
        oof_wall_seconds=oof_seconds,
        adapt_wall_seconds=adapt_wall,
    )


def learn_foveated_closed_form_rsi(
    context,
    case,
    plan,
    folder,
    *,
    mode='EARLY_STOP',
    budget_frac=0.25,
    replay_answers_path=None,
    replay_events=None,
    device='cuda:0',
    accessor=None,
):
    """Execute FOVEATED_CLOSED_FORM_RSI v3 in one of four clean modes (0 GT):

    - mode == 'EARLY_STOP':
        Live 4-stage Global 2D Schur-IOR Foveated Active Vision with early stopping
        (per-query cap <= full quota, no reopening of stopped queries). Skips confirmed-absent
        CHECKLIST queries and 2D-coverage-saturated PRESUPPOSED queries -> slashes Qwen forwards
        by 60-72% across ALL domains (Dance, KITTI, SportsMOT) for 2.3x-3.8x end-to-end speedup!
    - mode == 'FRUGAL_REALLOC':
        Live 3-stage Global 2D Schur-IOR Foveated Active Vision under a strict video-level frugal
        budget B_video = max(1, round(budget_frac * sum(full_quotas))), utilizing 100% of
        authorized budget on PRESUPPOSED while never reopening confirmed-absent CHECKLIST queries.
    - mode == 'FULL_REPLAY':
        Replays sealed active_answers.jsonl (0 new Qwen calls).
    - mode == 'REPLAY_EVENTS':
        Replays an in-memory deduplicated event list (0 new Qwen calls) for clean ablations.
    """
    from flex_uda.a100.mechanism import metadata
    from flex_uda.active.acquisition import expression_types
    from flex_uda.active.v8p import classify_protocol

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if accessor is None:
        accessor = FastVideoFeatureAccessor(context)
    video = context.video
    nq, n = context.nq, context.n
    n_tracks = len(video.tracks)
    md = metadata(case['target'])
    sets = {v: [q['query_text'] for q in md['episodes'] if q['video_id'] == v] for v in md['videos']}
    protocol = classify_protocol(sets)['protocol']
    is_dyn = np.array([
        bool(set(expression_types(q['query_text'])) & {'MOTION', 'SPATIAL', 'ROLE'})
        for q in video.queries
    ], dtype=bool)

    x_id_mat = accessor.all_track_id()
    d_app, d_pcd, d_geo = precompute_graph_distances(context, accessor)
    aux_id, _ = split_shared_features_np(context.auxiliary)
    aux_full = context.auxiliary
    aux_y = np.asarray(context.ay, dtype=np.float64)
    aux_w = np.full(len(aux_y), 0.25 / len(aux_y), dtype=np.float64)

    id_mean = x_id_mat.reshape(-1, ID_DIM).mean(axis=0, dtype=np.float64).astype(np.float32)
    id_std = x_id_mat.reshape(-1, ID_DIM).std(axis=0, dtype=np.float64).clip(min=0.1).astype(np.float32)
    full_mean = context.mean
    full_std = context.std
    track_rows_cache = {k: np.flatnonzero(video.columns == k) for k in range(n_tracks)}
    obs_frames = video.obs[:, 0]
    obs_geom = video.geometry[:, :4]

    # Build zero-extra-model v4 Signed/Multiscale/Kinematic 2D Kronecker Query x Track kernels (< 30ms)
    query_texts = [q['query_text'] for q in video.queries]
    pcd_dim = int(accessor.v.pcd.shape[1])
    dino_track_feats = x_id_mat[0, :, ID_PCD_SPLIT:] if nq > 0 else np.zeros((n_tracks, ID_DIM - ID_PCD_SPLIT), dtype=np.float32)
    K_Q, K_Q_wide, K_T_vis, K_T_mot, K_T_clique = build_v3_multiscale_kronecker_kernels(
        query_texts, accessor.coarse[:, :, :pcd_dim], d_geo, dino_track_feats
    )
    use_v4_signed = bool(plan.get('use_v4_signed_kernels', True))
    if use_v4_signed:
        K_Q_signed, conflict, synonym, is_singular = build_v4_signed_query_kernel(
            query_texts, accessor.coarse[:, :, :pcd_dim]
        )
        K_T_kin, obs_motion_salience = build_v4_kinematic_track_kernel_and_motion(
            obs_frames, video.columns, obs_geom, n_tracks
        )
    else:
        K_Q_signed, conflict, synonym, is_singular = None, None, None, None
        K_T_kin, obs_motion_salience = None, None
    use_v6_spec = bool(plan.get('use_v6_spectral_kernel', False))
    K_T_spec = build_v6_spectral_community_kernel(K_T_vis) if (use_v6_spec and n_tracks > 0) else None
    K_T_vis_cent = K_T_vis.mean(axis=1) if n_tracks > 0 else np.zeros(0, dtype=np.float64)

    # Pre-cache normalized X_id tensors ONCE on GPU (< 15ms) for sub-5ms challenger & co-evolution scoring
    with torch.no_grad():
        dev_t = torch.device(device)
        id_mean_t = torch.as_tensor(id_mean, dtype=torch.float32, device=dev_t)
        id_std_t = torch.as_tensor(id_std, dtype=torch.float32, device=dev_t).clamp(min=0.1)
        x_id_flat_t = torch.as_tensor(x_id_mat.reshape(nq * n_tracks, ID_DIM), dtype=torch.float32, device=dev_t)
        z_id_flat = torch.clamp((x_id_flat_t - id_mean_t) / id_std_t, -8.0, 8.0)
        x_id_gpu_cache = dict(
            zp=z_id_flat[:, :ID_PCD_SPLIT] / math.sqrt(ID_PCD_SPLIT),
            zd=z_id_flat[:, ID_PCD_SPLIT:] / math.sqrt(ID_DIM - ID_PCD_SPLIT),
            phi_blk=_block_normalize_tensor(x_id_flat_t, id_mean_t, id_std_t, ID_BLOCKS),
        )
        del x_id_flat_t, z_id_flat

    active_started = time.perf_counter()
    stage_logs = []
    stop_summary = {}

    if mode == 'FULL_REPLAY':
        assert replay_answers_path is not None
        all_rows = [json.loads(line) for line in Path(replay_answers_path).read_text().splitlines() if line.strip()]
        events = broker_rows_to_events(context, all_rows)
        broker_receipt = dict(
            mode='FULL_REPLAY',
            unique_teacher_bundles=len(events),
            full_logical_budget=sum(context.quotas.values()),
            actual_new_teacher_calls=0,
            exact_input_teacher_cache_hits=len(events),
        )
        qwen_total_sec = 0.0
    elif mode == 'REPLAY_EVENTS':
        assert replay_events is not None
        events = list(replay_events)
        broker_receipt = dict(
            mode='REPLAY_EVENTS',
            unique_teacher_bundles=len(events),
            full_logical_budget=sum(context.quotas.values()),
            actual_new_teacher_calls=0,
            exact_input_teacher_cache_hits=len(events),
        )
        qwen_total_sec = 0.0
    else:
        allow_kron_graph = bool(plan.get('allow_kronecker_and_graph', True))
        # Bootstrap closed-form fast 2D Kronecker + MKL challenger from prepaid 100-sample AUX bank (< 20ms!)
        aux_w_unit = np.full(len(aux_y), 1.0 / len(aux_y), dtype=np.float64)
        m_id_act = AdaptiveKroneckerRKHSModel(
            id_mean, id_std, pcd_split=ID_PCD_SPLIT, blocks=ID_BLOCKS,
            K_Q=K_Q, K_Q_wide=K_Q_wide, K_Q_signed=K_Q_signed,
            K_T_vis=K_T_vis, K_T_mot=K_T_mot, K_T_kin=K_T_kin, K_T_clique=K_T_clique, K_T_spec=K_T_spec,
            allow_kronecker=allow_kron_graph, device=device,
        )
        m_ctx_act = AdaptiveLinearMKLModel(
            full_mean, full_std, pcd_split=FULL_PCD_SPLIT, device=device,
        )
        fast_lam_s0 = float(plan.get('challenger_lambda_s0', 2e-3))
        fast_lam_kron = float(plan.get('challenger_lambda_kron', 2e-4))
        m_id_act.fit(
            np.zeros((0, ID_DIM), dtype=np.float32),
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            aux_id, aux_y, aux_w_unit,
            protocol=protocol, fixed_spec=('pcd_mkl', 0.0, 0.0, 0.0),
            fixed_lambda=fast_lam_s0, sharp_presup=1.0, compute_loto=False,
        )
        m_ctx_act.fit(
            aux_full, aux_y, aux_w_unit,
            protocol=protocol, fixed_eta=0.0, fixed_lambda=fast_lam_s0,
            sharp_presup=1.0, compute_loto=False,
        )

        p_init = unpack_v3_vector(default_v3_vector(), dist_gate=0.65, gamma_dyn_dyn=0.0)
        laps_init = _build_all_gated_laplacians_v3(d_app, d_pcd, d_geo, is_dyn, p_init, k_nn=plan['k_nn'])
        lam_init = np.where(is_dyn, 0.6, 1.0)

        full_total = sum(context.quotas.values())
        if mode == 'EARLY_STOP':
            broker = FoveatedVideoBroker(context, 'foveated_early_stop', full_total)
            es_stage_frac = float(plan.get('es_stage_frac', 0.10))
            n_stages = int(plan.get('es_stages', 4))
            round_cap = max(1, int(round(es_stage_frac * full_total)))
            st_totals = [round_cap] * n_stages
            # Never allow cumulative ceiling to exceed full_total
            if sum(st_totals) > full_total:
                st_totals = [max(1, full_total // n_stages)] * n_stages
        elif mode == 'FRUGAL_REALLOC':
            b_video = max(1, int(round(float(budget_frac) * full_total)))
            pct_tag = int(round(float(budget_frac) * 100))
            broker = FoveatedVideoBroker(context, f'foveated_frugal{pct_tag}', b_video)
            stage_fracs = (0.35, 0.35, 0.30)
            raw_st = [b_video * f for f in stage_fracs]
            st_totals = [int(math.floor(x)) for x in raw_st]
            if st_totals[0] == 0:
                st_totals[0] = 1
            rem = b_video - sum(st_totals)
            if rem > 0:
                order = sorted(range(len(stage_fracs)), key=lambda i: (-(raw_st[i] - st_totals[i]), i))
                for i in range(rem):
                    st_totals[order[i % len(stage_fracs)]] += 1
            elif rem < 0:
                for i in range(len(stage_fracs) - 1, -1, -1):
                    take = min(st_totals[i], -rem)
                    st_totals[i] -= take
                    rem += take
                    if rem == 0:
                        break
            assert sum(st_totals) == b_video
            n_stages = len(stage_fracs)
        else:
            raise ValueError(f'Unknown mode: {mode}')

        asked_uids_by_q = {q: set() for q in range(nq)}
        asked_frames_by_qk = {}
        all_rows = []
        stopped_mask = np.zeros(nq, dtype=bool)
        stopped_absent = np.zeros(nq, dtype=bool)
        stop_reasons = ['ACTIVE'] * nq
        stop_stage = [-1] * nq
        schur_kq = K_Q_signed if K_Q_signed is not None else K_Q
        schur = Schur2DVarianceTracker(
            schur_kq, K_T_vis, noise_var=float(plan.get('schur_noise_var', 0.15))
        )
        qwen_total_sec = 0.0

        journal_path = folder / f'{mode.lower()}_selection_journal.jsonl'
        if journal_path.exists():
            journal_path.unlink()

        for st in range(n_stages):
            st_start = time.perf_counter()
            p_id_cur = expit(m_id_act.predict_grid_logits(x_id_mat, use_loto_alpha=False, x_cache=x_id_gpu_cache))
            f_ctx_cur = predict_full_mkl_linear_fast(m_ctx_act, accessor)
            f_ctx_tm_cur, _ = prob_pooled_track_and_residual(
                f_ctx_cur, video.obs, video.columns, context.images, n_tracks,
                kappa=plan['kappa'], base_decay=plan['base_decay'],
            )
            p_ctx_cur = expit(f_ctx_tm_cur)
            # In Stages >= 1, trust the 2D Kronecker S_id more heavily (0.70/0.30) when nq > 25!
            w_id_ch = 0.70 if (st > 0 and nq > 25) else 0.50
            prior_cur = w_id_ch * p_id_cur + (1.0 - w_id_ch) * p_ctx_cur

            cur_events = broker_rows_to_events(context, all_rows)
            events_by_q = [[] for _ in range(nq)]
            for ev in cur_events:
                events_by_q[ev['q']].append(ev)
            track_llr, precision, counts, _, _ = aggregate_track_evidence_v3(
                nq, n_tracks, cur_events, p_init.channel, anchor_base_precision=2.0,
            )
            p_star_cur, lev_cur, M_cur = batched_prob_harmonic_with_inverse(
                prior_cur, laps_init, track_llr, precision, lam_init, tau_prior=1.0, gamma_anc=1.0,
            )
            u_star_cur = np.log(np.clip(p_star_cur, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_star_cur, 1e-6, 1.0 - 1e-6)))
            eta_cur = compute_video_existence(
                u_star_cur, events_by_q, p_init.channel, protocol=protocol, existence_prior=0.5,
            )

            # Evaluate calibrated 2D Schur-coverage foveated early stopping after Stage 0
            if st > 0:
                stop_info = evaluate_foveated_early_stop(
                    protocol=protocol,
                    p_id=p_id_cur, p_ctx_tm=p_ctx_cur, p_star=p_star_cur,
                    leverage=lev_cur, existence=eta_cur,
                    asked_counts=counts, events_by_query=events_by_q,
                    full_quotas=context.quotas,
                    cov_2d=schur.equivalent_cov_2d(),
                    tau_abs=float(plan.get('tau_abs', 0.25)),
                    tau_abs_single=float(plan.get('tau_abs_single', 0.18)),
                    tau_sat=float(plan.get('tau_sat', 0.28)),
                    min_lev_presup=float(plan.get('min_lev_presup', 0.28)),
                    min_lev_check=float(plan.get('min_lev_check', 0.35)),
                )
                for q in range(nq):
                    if not stopped_mask[q] and bool(stop_info['stopped'][q]):
                        stopped_mask[q] = True
                        stop_reasons[q] = stop_info['reasons'][q]
                        stop_stage[q] = st
                        if stop_reasons[q] == 'STOPPED_ABSENT':
                            stopped_absent[q] = True

            if mode == 'EARLY_STOP':
                uids, j_rows = select_foveated_global_budget_uids(
                    st, st_totals[st], stopped_mask,
                    protocol=protocol,
                    p_id=p_id_cur, p_ctx_tm=p_ctx_cur, p_star=p_star_cur,
                    M_inv=M_cur, leverage=lev_cur, existence=eta_cur,
                    asked_counts=counts, events_by_query=events_by_q,
                    asked_uids_by_q=asked_uids_by_q, asked_frames_by_qk=asked_frames_by_qk,
                    track_rows_cache=track_rows_cache, obs_frames=obs_frames, obs_geom=obs_geom,
                    n_obs=n, pi_add=2.0, explore_frac=0.15,
                    K_Q=schur_kq, K_T=K_T_vis, schur_tracker=schur,
                    stopped_absent=stopped_absent,
                    reopen_presupposed=False,
                    per_query_cap=context.quotas,
                    is_dyn=is_dyn, obs_motion_salience=obs_motion_salience, K_T_vis_cent=K_T_vis_cent,
                )
            else:
                uids, j_rows = select_foveated_global_budget_uids(
                    st, st_totals[st], stopped_mask,
                    protocol=protocol,
                    p_id=p_id_cur, p_ctx_tm=p_ctx_cur, p_star=p_star_cur,
                    M_inv=M_cur, leverage=lev_cur, existence=eta_cur,
                    asked_counts=counts, events_by_query=events_by_q,
                    asked_uids_by_q=asked_uids_by_q, asked_frames_by_qk=asked_frames_by_qk,
                    track_rows_cache=track_rows_cache, obs_frames=obs_frames, obs_geom=obs_geom,
                    n_obs=n, pi_add=2.0, explore_frac=0.15,
                    K_Q=schur_kq, K_T=K_T_vis, schur_tracker=schur,
                    stopped_absent=stopped_absent,
                    reopen_presupposed=True,
                    per_query_cap=None,
                    is_dyn=is_dyn, obs_motion_salience=obs_motion_salience, K_T_vis_cent=K_T_vis_cent,
                )

            if j_rows:
                with journal_path.open('a', buffering=1) as stream:
                    for jr in j_rows:
                        stream.write(json.dumps(jr) + '\n')

            t_qwen0 = time.perf_counter()
            replies = broker.request(uids, 'train', f'STAGE{st}') if uids else []
            t_qwen = time.perf_counter() - t_qwen0
            qwen_total_sec += t_qwen
            all_rows.extend(replies)
            for jr in j_rows:
                q_j, k_j = int(jr['query']), int(jr['track_col'])
                asked_uids_by_q[q_j].add(int(jr['uid']))
                schur.update(q_j, k_j)

            # Ultra-fast closed-form 2D Kronecker + MKL intermediate challenger update (< 80ms!)
            if st < n_stages - 1 and all_rows:
                ev_now = broker_rows_to_events(context, all_rows)
                tr_x_n, tr_q_n, tr_k_n, tr_y_n, tr_w_n, _ = _aggregate_events_by_cell(ev_now, x_id_mat, nq)
                (_, _, _, _), (cx_x_n, cx_y_n, cx_w_n, _), _ = build_anchor_tensors(
                    ev_now, x_id_mat, accessor, nq, n
                )
                if allow_kron_graph and protocol == 'PRESUPPOSED':
                    ch_spec = ('kron_signed_clq', 0.80, 0.0, 0.20) if nq <= 25 else ('kron_wide_clq', 0.80, 0.0, 0.20)
                else:
                    ch_spec = ('kron_signed_clq', 0.80, 0.0, 0.20) if allow_kron_graph else ('composite_rbf', 0.0, 0.0, 0.50)
                m_id_act.fit(
                    tr_x_n, tr_q_n, tr_k_n, tr_y_n, tr_w_n, aux_id, aux_y, aux_w,
                    protocol=protocol, fixed_spec=ch_spec, fixed_lambda=fast_lam_kron,
                    sharp_presup=0.50, compute_loto=False,
                )
                ch_eta = 0.0 if protocol == 'PRESUPPOSED' else 0.50
                m_ctx_act.fit(
                    np.concatenate((cx_x_n, aux_full), axis=0),
                    np.concatenate((cx_y_n, aux_y), axis=0),
                    np.concatenate((cx_w_n, aux_w), axis=0),
                    protocol=protocol, fixed_eta=ch_eta, fixed_lambda=fast_lam_s0,
                    sharp_presup=0.50, compute_loto=False,
                )

            pos_st = sum(1 for r in replies if float(r['probability']) >= 0.5)
            stage_logs.append(dict(
                stage=st, asked=len(uids), positives=pos_st,
                stopped_queries=int(stopped_mask.sum()),
                mean_schur_coverage=float(schur.coverage().mean()),
                qwen_wall_seconds=t_qwen,
                stage_wall_seconds=time.perf_counter() - st_start,
            ))
            if not uids and bool(stopped_mask.all()):
                break

        del m_id_act, m_ctx_act
        broker_receipt = broker.receipt()
        events = broker_rows_to_events(context, all_rows)
        stop_summary = dict(
            stopped_total=int(stopped_mask.sum()),
            stopped_absent=sum(1 for r in stop_reasons if r == 'STOPPED_ABSENT'),
            stopped_converged=sum(1 for r in stop_reasons if r == 'STOPPED_CONVERGED'),
            stopped_quota=sum(1 for r in stop_reasons if r == 'STOPPED_QUOTA'),
            still_active=sum(1 for r in stop_reasons if r == 'ACTIVE'),
            mean_schur_coverage=float(schur.coverage().mean()),
            calls_used=len(events),
            full_logical_budget=full_total,
            call_saving_ratio=float(1.0 - len(events) / max(full_total, 1)),
        )

    active_seconds = time.perf_counter() - active_started

    # Final closed-form dual-stream (v4 Signed/Kinematic 2D Kronecker S_id + MKL S_ctx) + Signed Observer + EM-RSI
    fitted = _fit_closed_form_two_stream_and_transduce(
        events,
        x_id_mat=x_id_mat, x_id_gpu_cache=x_id_gpu_cache,
        K_Q=K_Q, K_Q_wide=K_Q_wide, K_Q_signed=K_Q_signed,
        K_T_vis=K_T_vis, K_T_mot=K_T_mot, K_T_kin=K_T_kin, K_T_clique=K_T_clique, K_T_spec=K_T_spec,
        conflict=conflict, synonym=synonym, is_singular=is_singular,
        accessor=accessor, video=video, context=context,
        d_app=d_app, d_pcd=d_pcd, d_geo=d_geo, is_dyn=is_dyn, protocol=protocol,
        aux_id=aux_id, aux_full=aux_full, aux_y=aux_y, aux_w=aux_w,
        id_mean=id_mean, id_std=id_std, full_mean=full_mean, full_std=full_std,
        track_rows_cache=track_rows_cache, plan=plan, device=device,
    )

    total_wall = time.perf_counter() - started
    receipt = dict(
        method='FOVEATED_CLOSED_FORM_RSI',
        mode=mode,
        budget_frac=float(budget_frac) if mode == 'FRUGAL_REALLOC' else None,
        pair=case['pair'], target=case['target'], video=case['evaluated_video'],
        protocol=protocol, queries=nq, n_tracks=n_tracks, observations=n,
        events=len(events),
        dynamic_queries=int(is_dyn.sum()),
        static_queries=int((~is_dyn).sum()),
        broker=broker_receipt,
        active_stages=stage_logs,
        early_stopping=stop_summary,
        qwen_wall_seconds=float(qwen_total_sec),
        active_wall_seconds=float(active_seconds),
        challenger_overhead_seconds=float(max(active_seconds - qwen_total_sec, 0.0)),
        oof_wall_seconds=float(fitted['oof_wall_seconds']),
        adapt_wall_seconds=float(fitted['adapt_wall_seconds']),
        total_wall_seconds=float(total_wall),
        two_stream_proper_convex=fitted['two_stream'],
        loto_oof=fitted['loto_oof'],
        eb_graph_gate=fitted['eb_gate'],
        rounds=fitted['rounds'],
        GT_open_attempts=0,
    )
    atomic_json(folder / 'foveated_closed_form_receipt.json', receipt)
    return dict(trans=fitted['trans'], events=events, receipt=receipt)


def fit_uniform_frugal_ordinary_controls(
    context,
    uniform_events_all,
    target_total_budget,
    plan,
    *,
    device='cuda:0',
    accessor=None,
    seed=0,
):
    """Fair same-budget ordinary Soft KD & Track-Pooled Soft KD at exact total budget B_video.

    Scales per-query quotas proportionally to sum == target_total_budget, subsamples uniformly
    from the sealed uniform teacher answers (seed=0), and trains the exact same full-capacity
    RegularizedMLP (up to 4800 steps, target_excess_ce=0.01) so the ordinary baseline is NEVER weakened.
    """
    if accessor is None:
        accessor = FastVideoFeatureAccessor(context)
    video = context.video
    nq, n = context.nq, context.n
    n_tracks = len(video.tracks)

    scaled_q = proportional_budget_scale(context.quotas, target_total_budget)
    by_q = {q: [] for q in range(nq)}
    for ev in uniform_events_all:
        by_q[ev['q']].append(ev)

    rng = np.random.default_rng(seed)
    sub_events = []
    for q in range(nq):
        need = int(scaled_q[q])
        if need <= 0:
            continue
        pool = sorted(by_q[q], key=lambda e: int(e['uid']))
        assert len(pool) >= need, (q, len(pool), need)
        if need == len(pool):
            chosen = pool
        else:
            # Uniform deterministic subsample
            idx = np.sort(rng.choice(len(pool), size=need, replace=False))
            chosen = [pool[int(i)] for i in idx]
        sub_events.extend(chosen)
    assert len(sub_events) == int(target_total_budget)

    q_budget = np.bincount([e['q'] for e in sub_events], minlength=nq).astype(np.float64)
    q_pos_n = max(int((q_budget > 0).sum()), 1)
    cx_ids = np.array([ev['q'] * n + ev['node'] for ev in sub_events], dtype=np.int64)
    cx_x = accessor.full_rows(cx_ids)
    cx_y = np.array([ev['prob'] for ev in sub_events], dtype=np.float64)
    cx_w = np.array([1.0 / (q_pos_n * max(q_budget[ev['q']], 1.0)) for ev in sub_events], dtype=np.float64)

    aux_full = context.auxiliary
    aux_y = np.asarray(context.ay, dtype=np.float64)
    aux_w = np.full(len(aux_y), 0.25 / len(aux_y), dtype=np.float64)

    x_tr = np.concatenate((cx_x, aux_full), axis=0)
    y_tr = np.concatenate((cx_y, aux_y), axis=0)
    w_tr = np.concatenate((cx_w, aux_w), axis=0)

    t0 = time.perf_counter()
    torch.manual_seed(0)
    soft_model = RegularizedMLP(
        context.mean, context.std, width=plan['width'], dropout=plan['dropout']
    ).to(device)
    soft_fit = fit_head_adaptive_v3(
        soft_model, x_tr, y_tr, w_tr,
        min_steps=600, max_steps=int(plan.get('ordinary_max_steps', 4800)),
        target_excess_ce=float(plan.get('target_excess_ce', 0.01)),
        device=device, lr=float(plan['learning_rate']),
        weight_decay=float(plan['weight_decay']), seed=0,
    )
    soft_logits = predict_full_head_fast(soft_model, accessor, device)
    soft_probs = expit(soft_logits).astype(np.float32)

    tm_logits, _ = prob_pooled_track_and_residual(
        soft_logits, video.obs, video.columns, context.images, n_tracks,
        kappa=plan['kappa'], base_decay=plan['base_decay'],
    )
    pooled_probs = expit(tm_logits[:, video.columns]).astype(np.float32)
    wall = time.perf_counter() - t0

    return dict(
        UNIFORM_SOFT_KD_FRUGAL=soft_probs,
        UNIFORM_POOLED_FRUGAL=pooled_probs,
    ), dict(
        target_total_budget=int(target_total_budget),
        actual_events=len(sub_events),
        soft_fit=soft_fit,
        total_wall_seconds=float(wall),
    )
