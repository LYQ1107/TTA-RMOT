"""CPU Synthetic Mathematical Contract for FOVEATED_CLOSED_FORM_RSI (0 GT, 0 GPU, 0 real videos).

Verifies 8 strict mathematical & algorithmic invariants before any GPU benchmark or 148-video run:
1. Exact Dual Newton-IRLS KKT global optimality (< 1e-6) on composite Linear+RBF and Linear kernels.
2. Exact Dual-to-Primal Collapse equivalence (< 1e-5) for linear multi-block kernel.
3. Exact Analytic Block-Woodbury LOTO (both training and arbitrary test points) vs brute-force refit.
4. Exact Primal-Shift Track-LOTO equivalence (< 1e-5) for fast full-frame S_ctx scoring.
5. Auto-Lambda Analytic Block-LOTO regularization selection strictly beats under-regularized fit on N << D data.
6. Primal L-BFGS large-N fallback matches exact Dual Cholesky optimum (< 1e-3).
7. Foveated Early-Stopping gates: CHECKLIST absence stop, PRESUPPOSED recall guard, converged stop.
8. Budget conservation, zero-duplicate UID selection, and cross-query reallocation invariants.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.active.foveated_closed_form_core import (
    AdaptiveKroneckerRKHSModel,
    AdaptiveLinearMKLModel,
    ClosedFormKernelLogisticModel,
    Schur2DVarianceTracker,
    _solve_dual_irls_from_gram,
    build_kronecker_query_track_kernels,
    build_v3_multiscale_kronecker_kernels,
    compute_analytic_block_loto_from_chol,
    compute_analytic_block_loto_test_predictions,
    compute_composite_kernel_matrix,
    compute_exact_cell_loo_from_chol,
    evaluate_foveated_early_stop,
    proportional_budget_scale,
    select_foveated_early_stop_stage_uids,
    select_foveated_global_budget_uids,
    solve_dual_irls_warm,
)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    results = {}

    # Synthetic multi-block high-dim N << D dataset
    d = 128
    blocks = ((0, 48), (48, 80), (80, 128))
    n_tracks = 10
    n_tr_per_track = 3
    n_aux = 8
    n_tr = n_tracks * n_tr_per_track + n_aux

    w_true = rng.normal(0.0, 0.35, size=d).astype(np.float32)
    X_tr = rng.normal(0.0, 1.0, size=(n_tr, d)).astype(np.float32)
    # Give each physical track a shared latent direction so within-track points correlate strongly
    track_vecs = rng.normal(0.0, 0.9, size=(n_tracks, d)).astype(np.float32)
    groups = np.full(n_tr, -1, dtype=np.int64)
    for k in range(n_tracks):
        s0, s1 = k * n_tr_per_track, (k + 1) * n_tr_per_track
        X_tr[s0:s1] = track_vecs[k][None, :] + 0.35 * rng.normal(size=(n_tr_per_track, d)).astype(np.float32)
        groups[s0:s1] = k

    logits_true = X_tr @ w_true
    y_tr = np.clip(expit(logits_true) + rng.normal(0.0, 0.08, size=n_tr), 0.02, 0.98)
    w_tr = rng.uniform(0.5, 2.0, size=n_tr)
    w_tr = w_tr / w_tr.sum()

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 0.1).astype(np.float32)

    # 1. Exact Dual Newton-IRLS KKT Optimality
    for name, alpha_rbf in (('composite_rbf', 0.5), ('linear_only', 0.0)):
        m = ClosedFormKernelLogisticModel(
            mean, std, blocks, alpha_rbf=alpha_rbf, gamma_rbf=1.0, bias_c=1.0, device='cpu'
        )
        phi = m.transform(X_tr)
        K = compute_composite_kernel_matrix(phi, phi, alpha_rbf=alpha_rbf, gamma_rbf=1.0, bias_c=1.0).to(torch.float64)
        y_t = torch.as_tensor(y_tr, dtype=torch.float64)
        w_t = torch.as_tensor(w_tr, dtype=torch.float64)
        lam = 1e-2
        alpha, f, L, s, obj, n_iter = _solve_dual_irls_from_gram(K, y_t, w_t, lam)
        # KKT condition: alpha + (1/lam) * w * (sigmoid(f) - y) == 0
        kkt_res = float(torch.max(torch.abs(alpha + (w_t * (torch.sigmoid(f) - y_t)) / lam)).item())
        assert kkt_res < 1e-6, (name, kkt_res)
        results[f'contract1_kkt_{name}'] = dict(max_kkt_residual=kkt_res, iters=n_iter, passed=True)

    # 2. Exact Dual-to-Primal Equivalence (alpha_rbf = 0.0)
    m_lin = ClosedFormKernelLogisticModel(mean, std, blocks, alpha_rbf=0.0, bias_c=1.0, device='cpu')
    m_lin.fit(X_tr, y_tr, w_tr, group_ids=groups, fixed_lambda=1e-2, compute_loto=True)
    X_te = rng.normal(0.0, 1.0, size=(25, d)).astype(np.float32)
    phi_te = m_lin.transform(X_te)
    K_te = compute_composite_kernel_matrix(phi_te, m_lin.phi_train, alpha_rbf=0.0, bias_c=1.0).to(torch.float64)
    z_dual = torch.clamp(K_te @ m_lin.alpha, -6.0, 6.0).numpy()
    z_primal = m_lin.predict_logits(X_te)
    max_dp_err = float(np.max(np.abs(z_dual - z_primal)))
    assert max_dp_err < 1e-5, max_dp_err
    results['contract2_dual_primal_equiv'] = dict(max_abs_err=max_dp_err, passed=True)

    # 3. Exact Analytic Block-Woodbury LOTO vs Brute-Force Refit (Composite RBF + Linear)
    for name, alpha_rbf in (('composite_rbf', 0.5), ('linear_only', 0.0)):
        m = ClosedFormKernelLogisticModel(mean, std, blocks, alpha_rbf=alpha_rbf, bias_c=1.0, device='cpu')
        f_full, f_loto_an = m.fit(X_tr, y_tr, w_tr, group_ids=groups, fixed_lambda=2e-2, compute_loto=True)
        # Brute-force refit with each track k deleted (keeping same unnormalized weight scale!)
        f_loto_bf = f_full.copy()
        phi_all = m.transform(X_tr)
        K_all = compute_composite_kernel_matrix(phi_all, phi_all, alpha_rbf=alpha_rbf, bias_c=1.0).to(torch.float64)
        for k in range(n_tracks):
            keep = np.flatnonzero(groups != k)
            held = np.flatnonzero(groups == k)
            K_sub = K_all[np.ix_(keep, keep)]
            # Keep exact same absolute weight scale w_tr[keep] and lam=2e-2 (matching Woodbury deletion)
            a_sub, _, _, _, _, _ = _solve_dual_irls_from_gram(
                K_sub, torch.as_tensor(y_tr[keep], dtype=torch.float64),
                torch.as_tensor(w_tr[keep], dtype=torch.float64), 2e-2
            )
            f_held = torch.clamp(K_all[np.ix_(held, keep)] @ a_sub, -6.0, 6.0).numpy()
            f_loto_bf[held] = f_held

        mask_k = groups >= 0
        # Compare analytic one-step Newton Block-LOTO vs exact brute-force multi-step refit
        err_loto = np.abs(f_loto_an[mask_k] - f_loto_bf[mask_k])
        corr = float(np.corrcoef(f_loto_an[mask_k], f_loto_bf[mask_k])[0, 1])
        # Also verify exact self-consistency: train-point formula == test-point formula at X_tr!
        f_loto_test_self = m.predict_block_loto_logits(X_tr, groups)
        self_diff = float(np.max(np.abs(f_loto_test_self - f_loto_an)))
        # Verify unasked test group (-1 or 999) equals full prediction identically
        unasked_g = np.full(len(X_te), 999, dtype=np.int64)
        unasked_diff = float(np.max(np.abs(m.predict_block_loto_logits(X_te, unasked_g) - m.predict_logits(X_te))))
        assert corr > 0.995 and float(err_loto.max()) < 0.05, (name, corr, float(err_loto.max()))
        assert self_diff < 1e-5 and unasked_diff < 1e-6, (self_diff, unasked_diff)
        results[f'contract3_block_loto_{name}'] = dict(
            corr_vs_bruteforce=corr,
            max_abs_err_vs_bruteforce=float(err_loto.max()),
            mean_abs_err_vs_bruteforce=float(err_loto.mean()),
            train_vs_test_formula_diff=self_diff,
            unasked_group_diff=unasked_diff,
            passed=True,
        )

    # 4. Exact Primal-Shift Track-LOTO Equivalence for Linear S_ctx
    m_ctx = ClosedFormKernelLogisticModel(mean, std, blocks, alpha_rbf=0.0, bias_c=1.0, device='cpu')
    m_ctx.fit(X_tr, y_tr, w_tr, group_ids=groups, fixed_lambda=2e-2, compute_loto=True)
    # New test points belonging to track k=3
    X_te_k3 = track_vecs[3][None, :] + 0.3 * rng.normal(size=(7, d)).astype(np.float32)
    g_te_k3 = np.full(7, 3, dtype=np.int64)
    f_dual_loto_k3 = m_ctx.predict_block_loto_logits(X_te_k3, g_te_k3)
    # Primal shift formula
    tr_idx = torch.as_tensor(np.flatnonzero(groups == 3), dtype=torch.long)
    sqrt_s = torch.sqrt(m_ctx.s)
    beta = m_ctx.alpha / torch.clamp(sqrt_s, min=1e-10)
    C_gg = m_ctx.B_inv.index_select(0, tr_idx).index_select(1, tr_idx)
    C_gg = 0.5 * (C_gg + C_gg.T)
    C_gg.diagonal().add_(1e-10)
    v_g = torch.linalg.solve(C_gg, beta.index_select(0, tr_idx).unsqueeze(1))
    delta_alpha = -sqrt_s * (m_ctx.B_inv.index_select(1, tr_idx) @ v_g).squeeze(1)
    w_k3 = m_ctx.primal_w + (m_ctx.phi_train.T @ delta_alpha.to(torch.float32))
    b_k3 = m_ctx.primal_b + float((m_ctx.bias_c * delta_alpha.sum()).item())
    f_primal_loto_k3 = torch.clamp(m_ctx.transform(X_te_k3) @ w_k3 + b_k3, -6.0, 6.0).numpy()
    primal_shift_err = float(np.max(np.abs(f_dual_loto_k3 - f_primal_loto_k3)))
    assert primal_shift_err < 1e-5, primal_shift_err
    results['contract4_primal_shift_loto_equiv'] = dict(max_abs_err=primal_shift_err, passed=True)

    # 5. Auto-Lambda Block-LOTO Selection on Noisy Small-Sample N << D Data
    d_hi = 400
    blks_hi = ((0, 200), (200, 400))
    w_hi = np.zeros(d_hi, dtype=np.float32)
    w_hi[:15] = 0.9
    X_hi_tr = rng.normal(0.0, 1.0, size=(36, d_hi)).astype(np.float32)
    g_hi = np.repeat(np.arange(12, dtype=np.int64), 3)
    p_hi_tr = expit(X_hi_tr @ w_hi)
    y_hi_tr = (rng.uniform(size=36) < p_hi_tr).astype(np.float64)
    # Inject 20% label flip noise (simulating noisy teacher answers)
    flip = rng.uniform(size=36) < 0.20
    y_hi_tr = np.where(flip, 1.0 - y_hi_tr, y_hi_tr)
    w_hi_u = np.full(36, 1.0 / 36.0)
    X_hi_te = rng.normal(0.0, 1.0, size=(300, d_hi)).astype(np.float32)
    y_hi_te = expit(X_hi_te @ w_hi)

    m_hi_mean = X_hi_tr.mean(axis=0).astype(np.float32)
    m_hi_std = np.maximum(X_hi_tr.std(axis=0), 0.1).astype(np.float32)
    m_auto = ClosedFormKernelLogisticModel(m_hi_mean, m_hi_std, blks_hi, alpha_rbf=0.5, device='cpu')
    m_auto.fit(X_hi_tr, y_hi_tr, w_hi_u, group_ids=g_hi, compute_loto=True)
    m_over = ClosedFormKernelLogisticModel(m_hi_mean, m_hi_std, blks_hi, alpha_rbf=0.5, device='cpu')
    m_over.fit(X_hi_tr, y_hi_tr, w_hi_u, group_ids=g_hi, fixed_lambda=1e-4, compute_loto=False)

    z_auto = m_auto.predict_logits(X_hi_te)
    z_over = m_over.predict_logits(X_hi_te)
    ce_auto = float(np.mean(np.logaddexp(0.0, z_auto) - y_hi_te * z_auto))
    ce_over = float(np.mean(np.logaddexp(0.0, z_over) - y_hi_te * z_over))
    assert ce_auto < ce_over, (ce_auto, ce_over, m_auto.chosen_lambda)
    results['contract5_auto_lambda_n_lt_d'] = dict(
        chosen_lambda=m_auto.chosen_lambda, test_ce_auto=ce_auto, test_ce_underreg=ce_over, passed=True
    )

    # 6. Primal L-BFGS Large-N Fallback Equivalence
    m_dual = ClosedFormKernelLogisticModel(mean, std, blocks, alpha_rbf=0.0, max_dual_n=1000, device='cpu')
    m_dual.fit(X_tr, y_tr, w_tr, group_ids=groups, fixed_lambda=1e-2, compute_loto=False)
    m_prim = ClosedFormKernelLogisticModel(mean, std, blocks, alpha_rbf=0.0, max_dual_n=5, device='cpu')
    m_prim.fit(X_tr, y_tr, w_tr, group_ids=groups, fixed_lambda=1e-2, compute_loto=True)
    assert m_prim.mode == 'primal'
    fb_err = float(np.max(np.abs(m_dual.predict_logits(X_te) - m_prim.predict_logits(X_te))))
    assert fb_err < 1e-3, fb_err
    results['contract6_primal_lbfgs_fallback'] = dict(max_abs_err=fb_err, passed=True)

    # 7. Foveated Early-Stopping Gates
    nq, nk = 4, 6
    p_id = np.full((nq, nk), 0.15)
    p_ctx = np.full((nq, nk), 0.15)
    p_star = np.full((nq, nk), 0.15)
    lev = np.full((nq, nk), 0.55)
    eta = np.array([0.10, 0.85, 0.90, 0.12])
    counts = np.zeros((nq, nk), dtype=np.int64)
    counts[0, :2] = 1   # q0: 2 negative checks, low eta -> CHECKLIST STOPPED_ABSENT
    counts[1, :3] = 1   # q1: 3 checks, 1 pos, low surprise, high lev -> STOPPED_CONVERGED
    counts[2, :2] = 1   # q2: 2 checks, 0 pos -> PRESUPPOSED must NOT stop early!
    counts[3, :5] = 1   # q3: quota=5 reached -> STOPPED_QUOTA
    p_id[1, 0] = p_ctx[1, 0] = p_star[1, 0] = 0.96
    p_id[1, 1:] = p_ctx[1, 1:] = p_star[1, 1:] = 0.04
    p_id[2, :] = 0.45; p_ctx[2, :] = 0.55; p_star[2, :] = 0.50
    ev_by_q = [
        [dict(prob=0.05), dict(prob=0.08)],
        [dict(prob=0.95), dict(prob=0.05), dict(prob=0.05)],
        [dict(prob=0.10), dict(prob=0.15)],
        [dict(prob=0.05)] * 5,
    ]
    quotas = {0: 6, 1: 6, 2: 10, 3: 5}
    st_chk = evaluate_foveated_early_stop(
        protocol='CHECKLIST', p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star,
        leverage=lev, existence=eta, asked_counts=counts, events_by_query=ev_by_q, full_quotas=quotas
    )
    assert st_chk['reasons'][0] == 'STOPPED_ABSENT', st_chk['reasons']
    assert st_chk['reasons'][1] == 'STOPPED_CONVERGED', st_chk['reasons']
    assert st_chk['reasons'][2] == 'ACTIVE', st_chk['reasons']
    assert st_chk['reasons'][3] == 'STOPPED_QUOTA', st_chk['reasons']

    st_pre = evaluate_foveated_early_stop(
        protocol='PRESUPPOSED', p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star,
        leverage=lev, existence=np.ones(nq), asked_counts=counts, events_by_query=ev_by_q, full_quotas=quotas
    )
    # q0 has 0 positives and only 2 checks (< fallback 5) -> MUST STAY ACTIVE under PRESUPPOSED!
    assert st_pre['reasons'][0] == 'ACTIVE', st_pre['reasons']
    assert st_pre['reasons'][1] == 'STOPPED_CONVERGED', st_pre['reasons']
    assert st_pre['reasons'][2] == 'ACTIVE', st_pre['reasons']
    assert st_pre['reasons'][3] == 'STOPPED_QUOTA', st_pre['reasons']
    results['contract7_early_stop_gates'] = dict(
        checklist_reasons=st_chk['reasons'], presupposed_reasons=st_pre['reasons'], passed=True
    )

    # 8. Budget Conservation, Zero-Duplicate Selection & Cross-Query Reallocation
    full_q = {0: 5, 1: 12, 2: 3, 3: 20}
    sc = proportional_budget_scale(full_q, 10)
    assert sum(sc.values()) == 10 and all(0 <= sc[q] <= full_q[q] for q in full_q)

    n_obs = 60
    track_rows = {k: np.arange(k * 10, (k + 1) * 10, dtype=np.int64) for k in range(nk)}
    obs_frames = np.arange(n_obs, dtype=np.int64)
    obs_geom = np.tile(np.array([[0.5, 0.5, 0.2, 0.2]]), (n_obs, 1))
    M_inv = np.tile(np.eye(nk)[None, :, :], (nq, 1, 1))
    stopped = np.array([True, True, False, True])  # ONLY q=2 is active!
    uids_es, _ = select_foveated_early_stop_stage_uids(
        1, {0: [2, 2], 1: [2, 2], 2: [2, 2], 3: [2, 2]}, stopped,
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev,
        asked_counts=np.zeros((nq, nk), dtype=np.int64),
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
    )
    assert len(uids_es) == 2 and all(int(u) // n_obs == 2 for u in uids_es)

    uids_gl, _ = select_foveated_global_budget_uids(
        1, 6, stopped, protocol='CHECKLIST',
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev, existence=eta,
        asked_counts=np.zeros((nq, nk), dtype=np.int64), events_by_query=ev_by_q,
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
    )
    assert len(uids_gl) == 6 and len(set(uids_gl)) == 6 and all(int(u) // n_obs == 2 for u in uids_gl)
    results['contract8_budget_and_reallocation'] = dict(
        scaled_10=sc, early_stop_selected=len(uids_es), global_realloc_selected=len(uids_gl), passed=True
    )

    # 9. 2D Multi-Task Kronecker RKHS: PSD Kernels, Exact Matrix Scoring & Exact Cell-LOO Equivalence
    nq_k, nk_k, d_k = 6, 5, 40
    pcd_sp = 24
    blks_k = ((0, 12), (12, 24), (24, 32), (32, 40))
    q_texts = ['white car moving left', 'white cars on left', 'black car parked', 'black vehicle stopped', 'person walking', 'pedestrian on right']
    coarse_pcd_syn = rng.normal(size=(nq_k, nk_k, 16)).astype(np.float32)
    dino_syn = rng.normal(size=(nk_k, 16)).astype(np.float32)
    d_geo_syn = np.abs(rng.normal(size=(nk_k, nk_k)))
    d_geo_syn = 0.5 * (d_geo_syn + d_geo_syn.T)
    np.fill_diagonal(d_geo_syn, 0.0)
    KQ, KT_v, KT_m = build_kronecker_query_track_kernels(q_texts, coarse_pcd_syn, d_geo_syn, dino_syn)
    min_eig_q = float(np.linalg.eigvalsh(KQ).min())
    min_eig_tv = float(np.linalg.eigvalsh(KT_v).min())
    assert min_eig_q >= -1e-10 and min_eig_tv >= -1e-10, (min_eig_q, min_eig_tv)

    x_grid = rng.normal(size=(nq_k, nk_k, d_k)).astype(np.float32)
    m_grid = x_grid.reshape(-1, d_k).mean(axis=0).astype(np.float32)
    s_grid = np.maximum(x_grid.reshape(-1, d_k).std(axis=0), 0.1).astype(np.float32)
    q_tr_k = np.array([0, 0, 1, 2, 3, 4, 5, 1, 2, 3], dtype=np.int64)
    k_tr_k = np.array([0, 2, 0, 1, 1, 3, 4, 2, 3, 4], dtype=np.int64)
    x_vid_k = x_grid[q_tr_k, k_tr_k]
    y_vid_k = np.clip(rng.uniform(0.05, 0.95, size=len(q_tr_k)), 0.02, 0.98)
    w_vid_k = np.full(len(q_tr_k), 1.0 / len(q_tr_k))
    aux_x_k = rng.normal(size=(4, d_k)).astype(np.float32)
    aux_y_k = np.array([0.2, 0.8, 0.3, 0.7])
    aux_w_k = np.full(4, 0.25 / 4.0)

    mk = AdaptiveKroneckerRKHSModel(
        m_grid, s_grid, pcd_split=pcd_sp, blocks=blks_k,
        K_Q=KQ, K_T_vis=KT_v, K_T_mot=KT_m, device='cpu',
    )
    f_tr_k, fl_tr_k = mk.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='CHECKLIST', fixed_spec=('kron_vis', 0.80, 0.0, 0.20), fixed_lambda=1e-2, compute_loto=True,
    )
    # Verify O(nq^2 K + nq K^2) grid prediction == exact training f_tr_k at (q_tr_k, k_tr_k)
    f_grid_pred = mk.predict_grid_logits(x_grid, use_loto_alpha=True)
    kron_pred_err = float(np.max(np.abs(f_grid_pred[q_tr_k, k_tr_k] - f_tr_k)))
    # Verify fast triangular scalar Cell-LOO == full Block-LOTO with singleton groups!
    K_chk = mk._build_train_gram(('kron_vis', 0.80, 0.0, 0.20), len(q_tr_k), mk.q_train, mk.k_train, mk.phi_blk_train, mk.zp_train, mk.zd_train, torch.float64)
    y_chk = torch.as_tensor(np.concatenate((y_vid_k, aux_y_k)), dtype=torch.float64)
    w_chk = np.concatenate((w_vid_k, aux_w_k))
    w_chk = torch.as_tensor(w_chk / w_chk.sum(), dtype=torch.float64)
    a_c, f_c, L_c, s_c, _, _ = solve_dual_irls_warm(K_chk, y_chk, w_chk, 1e-2)
    fl_fast = compute_exact_cell_loo_from_chol(a_c, f_c, L_c, s_c, 1e-2)[:len(q_tr_k)].numpy()
    fl_full, _ = compute_analytic_block_loto_from_chol(
        a_c, f_c, L_c, s_c, 1e-2, np.concatenate((np.arange(len(q_tr_k)), np.full(4, -1)))
    )
    cell_loo_err = float(np.max(np.abs(fl_fast - fl_full[:len(q_tr_k)].numpy())))
    assert kron_pred_err < 1e-5 and cell_loo_err < 1e-6, (kron_pred_err, cell_loo_err)
    results['contract9_kronecker_rkhs_and_cell_loo'] = dict(
        min_eig_KQ=min_eig_q, min_eig_KT=min_eig_tv,
        kron_grid_vs_train_err=kron_pred_err, cell_loo_vs_block_err=cell_loo_err, passed=True,
    )

    # 10. AdaptiveLinearMKL Dual-to-Primal Equivalence + 2D Kronecker Coverage Saccade Selection
    mkl = AdaptiveLinearMKLModel(m_grid, s_grid, pcd_split=pcd_sp, device='cpu')
    f_mkl_tr, _ = mkl.fit(
        np.concatenate((x_vid_k, aux_x_k), axis=0),
        np.concatenate((y_vid_k, aux_y_k)),
        np.concatenate((w_vid_k, aux_w_k)),
        protocol='CHECKLIST', fixed_eta=0.25, fixed_lambda=1e-2, compute_loto=False,
    )
    z_test = torch.clamp((torch.as_tensor(x_vid_k, dtype=torch.float32) - mkl.mean) / mkl.std, -8.0, 8.0)
    f_mkl_primal = torch.clamp((z_test @ mkl.primal_w + mkl.primal_b).to(torch.float64), -6.0, 6.0).numpy()
    mkl_dp_err = float(np.max(np.abs(f_mkl_primal - f_mkl_tr[:len(q_tr_k)])))
    assert mkl_dp_err < 1e-5, mkl_dp_err
    uids_gl_2d, _ = select_foveated_global_budget_uids(
        1, 6, stopped, protocol='CHECKLIST',
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev, existence=eta,
        asked_counts=np.zeros((nq, nk), dtype=np.int64), events_by_query=ev_by_q,
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
        K_Q=np.eye(nq), K_T=np.eye(nk), cov_2d=np.zeros((nq, nk)),
    )
    assert len(uids_gl_2d) == 6 and len(set(uids_gl_2d)) == 6
    results['contract10_mkl_primal_and_2d_saccades'] = dict(
        mkl_dual_primal_err=mkl_dp_err, saccade_2d_selected=len(uids_gl_2d), passed=True,
    )

    # 11. Route 1 v3: Exact Rank-1 Schur-Complement 2D GP Variance + Multiscale Kernels + Reopen/Cap Invariants
    KQ_s, KQ_w, KT_v3, KT_m3, KT_c3 = build_v3_multiscale_kronecker_kernels(
        q_texts, coarse_pcd_syn, d_geo_syn, dino_syn
    )
    min_eig_qw = float(np.linalg.eigvalsh(KQ_w).min())
    min_eig_tc = float(np.linalg.eigvalsh(KT_c3).min())
    assert min_eig_qw >= -1e-10 and min_eig_tc >= -1e-10, (min_eig_qw, min_eig_tc)

    noise_var = 0.15
    schur = Schur2DVarianceTracker(KQ_s, KT_v3, noise_var=noise_var)
    asked_pairs = [(0, 1), (2, 3), (0, 4), (3, 0), (5, 2), (1, 1), (4, 3)]
    for qi, ki in asked_pairs:
        schur.update(qi, ki)
    # Exact brute-force 2D GP posterior variance: 1 - k^T (K_AA + noise*I)^{-1} k
    K_2d_full = np.kron(KQ_s, KT_v3)
    idx_a = np.array([qi * nk_k + ki for qi, ki in asked_pairs], dtype=np.int64)
    K_aa = K_2d_full[np.ix_(idx_a, idx_a)] + noise_var * np.eye(len(idx_a))
    K_all_a = K_2d_full[:, idx_a]
    var_brute = np.diag(K_2d_full) - np.sum(K_all_a * np.linalg.solve(K_aa, K_all_a.T).T, axis=1)
    var_brute = var_brute.reshape(nq_k, nk_k)
    schur_err = float(np.max(np.abs(schur.var_2d - var_brute)))
    assert schur_err < 1e-10, schur_err

    # Verify kron_wide_clq exact grid scoring + allow_kronecker=False ablation switch
    mk_v3 = AdaptiveKroneckerRKHSModel(
        m_grid, s_grid, pcd_split=pcd_sp, blocks=blks_k,
        K_Q=KQ_s, K_Q_wide=KQ_w, K_T_vis=KT_v3, K_T_mot=KT_m3, K_T_clique=KT_c3,
        allow_kronecker=True, device='cpu',
    )
    f_wc_tr, _ = mk_v3.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='PRESUPPOSED', fixed_spec=('kron_wide_clq', 0.80, 0.0, 0.20), fixed_lambda=1e-2, compute_loto=True,
    )
    wc_pred_err = float(np.max(np.abs(mk_v3.predict_grid_logits(x_grid, use_loto_alpha=True)[q_tr_k, k_tr_k] - f_wc_tr)))
    assert wc_pred_err < 1e-5, wc_pred_err

    mk_abl = AdaptiveKroneckerRKHSModel(
        m_grid, s_grid, pcd_split=pcd_sp, blocks=blks_k,
        K_Q=KQ_s, K_Q_wide=KQ_w, K_T_vis=KT_v3, K_T_mot=KT_m3, K_T_clique=KT_c3,
        allow_kronecker=False, device='cpu',
    )
    mk_abl.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='PRESUPPOSED', compute_loto=True,
    )
    assert mk_abl.chosen_spec[0] in ('composite_rbf', 'pcd_mkl'), mk_abl.chosen_spec

    # Verify reopen_presupposed=True utilizes full budget when soft-stopped, while stopped_absent stays closed
    all_stopped = np.ones(nq, dtype=bool)
    schur_s = Schur2DVarianceTracker(np.eye(nq), np.eye(nk), noise_var=0.15)
    uids_reopen, _ = select_foveated_global_budget_uids(
        1, 5, all_stopped, protocol='PRESUPPOSED',
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev, existence=eta,
        asked_counts=np.zeros((nq, nk), dtype=np.int64), events_by_query=ev_by_q,
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
        schur_tracker=schur_s, reopen_presupposed=True,
    )
    assert len(uids_reopen) == 5, len(uids_reopen)
    uids_abs_lock, _ = select_foveated_global_budget_uids(
        1, 5, all_stopped, protocol='CHECKLIST',
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev, existence=eta,
        asked_counts=np.zeros((nq, nk), dtype=np.int64), events_by_query=ev_by_q,
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
        schur_tracker=schur_s, stopped_absent=all_stopped, reopen_presupposed=True,
    )
    assert len(uids_abs_lock) == 0, len(uids_abs_lock)
    # Verify per_query_cap strictly enforced
    q_cap_test = {q: 1 for q in range(nq)}
    uids_cap, j_cap = select_foveated_global_budget_uids(
        1, 10, np.zeros(nq, dtype=bool), protocol='PRESUPPOSED',
        p_id=p_id, p_ctx_tm=p_ctx, p_star=p_star, M_inv=M_inv, leverage=lev, existence=eta,
        asked_counts=np.zeros((nq, nk), dtype=np.int64), events_by_query=ev_by_q,
        asked_uids_by_q={q: set() for q in range(nq)}, asked_frames_by_qk={},
        track_rows_cache=track_rows, obs_frames=obs_frames, obs_geom=obs_geom, n_obs=n_obs,
        schur_tracker=schur_s, reopen_presupposed=False, per_query_cap=q_cap_test,
    )
    assert len(uids_cap) == nq and max(sum(1 for jr in j_cap if jr['query'] == q) for q in range(nq)) <= 1
    results['contract11_v3_schur_2d_and_invariants'] = dict(
        min_eig_KQ_wide=min_eig_qw, min_eig_KT_clique=min_eig_tc,
        schur_vs_brute_err=schur_err, kron_wide_clq_pred_err=wc_pred_err,
        ablation_no_kron_chosen=mk_abl.chosen_spec[0],
        reopen_selected=len(uids_reopen), absent_locked=len(uids_abs_lock),
        capped_selected=len(uids_cap), passed=True,
    )

    # 12. Route 1 v3.1: Unbiased Video-Level EM-RSI Existence Recursion (0 GT)
    from flex_uda.active.dual_transduct_v3 import TransductiveObserverV3Params
    from flex_uda.active.foveated_closed_form_runtime import apply_unbiased_em_rsi_existence
    p_em = TransductiveObserverV3Params()
    p_tr_em = np.full((10, 4), 0.30, dtype=np.float64)
    p_tr_em[0, 0] = 0.92
    p_tr_em[0, 1] = 0.90
    # Query 0 has strong positive evidence on 2 tracks, queries 1..4 have negative evidence, queries 5..9 are unasked
    evs_em = [dict(q=0, track_col=0, view=0, prob=0.95), dict(q=0, track_col=1, view=1, prob=0.92)]
    for qi in range(1, 5):
        evs_em.append(dict(q=qi, track_col=0, view=0, prob=0.05))
    qb_em = np.array([2, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float64)
    eta_init = np.array([0.92, 0.28, 0.28, 0.28, 0.28, 0.50, 0.50, 0.50, 0.50, 0.50], dtype=np.float64)
    tr_in = dict(
        transduced_track_prob=p_tr_em,
        existence=eta_init,
        frame_prob=eta_init[:, None] * np.full((10, 8), 0.80, dtype=np.float64),
    )
    tr_out, em_info = apply_unbiased_em_rsi_existence(tr_in, evs_em, qb_em, p_em, protocol='CHECKLIST', n_em_steps=3)
    assert em_info['applied'] is True and 0.05 <= em_info['pi_em'] <= 0.45
    assert tr_out['existence'][0] > 0.60 and tr_out['existence'][0] > 4.0 * tr_out['existence'][5], tr_out['existence'][0]
    assert tr_out['existence'][5] < 0.30 and tr_out['existence'][1] < tr_in['existence'][1]
    tr_pre, em_pre = apply_unbiased_em_rsi_existence(tr_in, evs_em, qb_em, p_em, protocol='PRESUPPOSED', n_em_steps=3)
    assert em_pre['applied'] is False and np.allclose(tr_pre['frame_prob'], tr_in['frame_prob'])
    results['contract12_v31_em_rsi_existence'] = dict(
        pi_trace=em_info['pi_trace'],
        present_q0_eta=round(float(tr_out['existence'][0]), 4),
        unasked_q5_eta=round(float(tr_out['existence'][5]), 4),
        passed=True,
    )

    # 13. Route 1 v4: Strictly-PD Signed Semantic Kernel + Kinematic Track Kernel + kron_kin/kron_signed_clq Equivalence
    from flex_uda.active.foveated_closed_form_core import (
        build_v4_kinematic_track_kernel_and_motion,
        build_v4_signed_query_kernel,
        pick_motion_aware_keyframe,
    )
    q_v4 = [
        'automobiles on the left side',
        'cars positioned on the left',
        'automobiles on the right side',
        'the white car moving on the left',
        'black cars parked on the right',
        'pedestrians walking on the right',
    ]
    KQ_sig, conf_m, syn_m, is_sing_v4 = build_v4_signed_query_kernel(q_v4, coarse_pcd_syn)
    min_eig_sig = float(np.linalg.eigvalsh(KQ_sig).min())
    assert min_eig_sig >= 0.19, min_eig_sig
    assert KQ_sig[0, 1] > 0.45 and KQ_sig[0, 2] < 0.0 and syn_m[0, 1] > 0.40, (KQ_sig[0, 1], KQ_sig[0, 2], syn_m[0, 1])
    assert conf_m[0, 2] and conf_m[3, 4] and conf_m[0, 5] and (not conf_m[0, 1])
    assert bool(is_sing_v4[3]) and (not bool(is_sing_v4[0]))

    # Synthetic kinematic trajectories: 5 tracks x 10 frames
    obs_f_v4 = np.tile(np.arange(10, dtype=np.int64), 5)
    obs_c_v4 = np.repeat(np.arange(5, dtype=np.int64), 10)
    obs_g_v4 = np.zeros((50, 4), dtype=np.float64)
    for k_i in range(5):
        sl = slice(k_i * 10, (k_i + 1) * 10)
        obs_g_v4[sl, 0] = 0.2 + 0.12 * k_i + (0.02 * np.arange(10) if k_i < 2 else 0.0)
        obs_g_v4[sl, 1] = 0.5
        obs_g_v4[sl, 2] = 0.08
        obs_g_v4[sl, 3] = 0.12
    # Add a sharp motion peak at frame 7 of track 0
    obs_g_v4[7, 0] += 0.15
    KT_kin, mot_sal = build_v4_kinematic_track_kernel_and_motion(obs_f_v4, obs_c_v4, obs_g_v4, 5)
    min_eig_kin = float(np.linalg.eigvalsh(KT_kin).min())
    assert min_eig_kin >= 0.19 and float(mot_sal.min()) >= 0.0 and float(mot_sal.max()) <= 1.0 + 1e-12
    # Verify pick_motion_aware_keyframe picks the motion-peak frame for dynamic query
    oi_dyn = pick_motion_aware_keyframe(
        np.arange(10, dtype=np.int64), obs_f_v4, obs_g_v4, set(), set(), 0, 50,
        is_dyn_q=True, obs_motion_salience=mot_sal,
    )
    assert oi_dyn in (6, 7, 8), oi_dyn

    mk_v4 = AdaptiveKroneckerRKHSModel(
        m_grid, s_grid, pcd_split=pcd_sp, blocks=blks_k,
        K_Q=KQ_s, K_Q_wide=KQ_w, K_Q_signed=KQ_sig,
        K_T_vis=KT_v3, K_T_mot=KT_m3, K_T_kin=KT_kin, K_T_clique=KT_c3,
        allow_kronecker=True, device='cpu',
    )
    f_kin_tr, _ = mk_v4.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='PRESUPPOSED', fixed_spec=('kron_kin', 0.0, 0.80, 0.20), fixed_lambda=1e-2, compute_loto=True,
    )
    kin_pred_err = float(np.max(np.abs(mk_v4.predict_grid_logits(x_grid, use_loto_alpha=True)[q_tr_k, k_tr_k] - f_kin_tr)))
    f_sclq_tr, _ = mk_v4.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='PRESUPPOSED', fixed_spec=('kron_signed_clq', 0.80, 0.0, 0.20), fixed_lambda=1e-2, compute_loto=True,
    )
    sclq_pred_err = float(np.max(np.abs(mk_v4.predict_grid_logits(x_grid, use_loto_alpha=True)[q_tr_k, k_tr_k] - f_sclq_tr)))
    assert kin_pred_err < 1e-5 and sclq_pred_err < 1e-5, (kin_pred_err, sclq_pred_err)
    results['contract13_v4_signed_and_kinematic_kernels'] = dict(
        min_eig_KQ_signed=round(min_eig_sig, 4),
        min_eig_KT_kin=round(min_eig_kin, 4),
        synonym_sim=round(float(KQ_sig[0, 1]), 4),
        conflict_count=int(conf_m.sum() // 2),
        dyn_peak_frame=int(oi_dyn),
        kron_kin_err=kin_pred_err,
        kron_signed_clq_err=sclq_pred_err,
        passed=True,
    )

    # 14. Route 1 v4: Cross-Query Signed Observer + Factor-Graph Mutual Exclusion Boundedness & Non-Degradation
    from flex_uda.active.foveated_closed_form_runtime import infer_cross_query_signed_observer
    p_id_s = np.clip(rng.uniform(0.2, 0.8, size=(6, 5)), 0.05, 0.95)
    p_cx_s = np.clip(rng.uniform(0.2, 0.8, size=(6, 5)), 0.05, 0.95)
    laps_s = np.zeros((6, 5, 5), dtype=np.float64)
    evs_s = [
        dict(q=0, track_col=0, view=0, prob=0.95), dict(q=0, track_col=1, view=1, prob=0.05),
        dict(q=1, track_col=0, view=0, prob=0.90), dict(q=2, track_col=0, view=0, prob=0.05),
        dict(q=2, track_col=2, view=1, prob=0.92), dict(q=3, track_col=0, view=0, prob=0.88),
        dict(q=4, track_col=0, view=0, prob=0.08), dict(q=5, track_col=0, view=0, prob=0.05),
        dict(q=3, track_col=1, view=1, prob=0.10), dict(q=4, track_col=3, view=0, prob=0.90),
    ]
    tr_v4 = infer_cross_query_signed_observer(
        p_id_s, p_cx_s, np.zeros((6, 50)), laps_s, np.array([False, False, False, True, True, True]),
        evs_s, obs_c_v4, p_em, np.full(6, 0.3), protocol='PRESUPPOSED',
        conflict=conf_m, synonym=syn_m, is_singular=is_sing_v4,
    )
    assert float(tr_v4['frame_prob'].min()) >= 0.0 and float(tr_v4['frame_prob'].max()) <= 1.0
    assert tr_v4['transduced_track_prob'][0, 0] > tr_v4['transduced_track_prob'][2, 0]
    results['contract14_v4_signed_observer_and_exclusion'] = dict(
        cross_query_cfg=tr_v4['cross_query_cfg'],
        q0_vs_q2_track0=(round(float(tr_v4['transduced_track_prob'][0, 0]), 4), round(float(tr_v4['transduced_track_prob'][2, 0]), 4)),
        passed=True,
    )

    # 15. Route 1 v5: Cortical Routing, Strict Causality, Classical Ego-Motion Compensation & Synonym/Antonym Fix
    from types import SimpleNamespace
    from flex_uda.teacher.peripheral_foveal_views import (
        _needs_peripheral_context,
        _causal_history,
        classify_ego_compensated_motion,
    )
    assert _needs_peripheral_context('KITTI-V2', 'parked autos', 'CROP') == 'DRIVING_EGO'
    assert _needs_peripheral_context('SportsMOT', 'dark-side team player', 'FRAME_BOX') == 'SPORTS_DUAL'
    assert _needs_peripheral_context('SportsMOT', 'basketball player in white clothes', 'CROP') == 'FOVEAL_CLEAN'
    assert _needs_peripheral_context('Dance', 'dancing person dressed all in black', 'CROP') == 'FOVEAL_CLEAN'

    # Strict causality: _causal_history must NEVER return observations with frame_id > t
    synth_track = [SimpleNamespace(frame_id=f, bbox_xyxy=(100.0 + f, 100.0, 160.0 + f, 160.0)) for f in range(0, 30, 2)]
    hist_t10 = _causal_history(synth_track, 10, delta=2)
    assert all(o.frame_id <= 10 for o in hist_t10) and hist_t10[-1].frame_id == 10

    # Classical Ego-Compensated Homography motion separation (parked roadside vs moving oncoming vs same-dir pace)
    # Pure ego translation H shifts static background +30px right, scale 1.05x
    H_ego = np.array([[1.05, 0.0, -35.0], [0.0, 1.05, -8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Roadside parked car on left (cx~0.18): moves exactly according to H_ego
    p_prev = SimpleNamespace(frame_id=10, bbox_xyxy=(220.0, 180.0, 280.0, 240.0))
    c_prev_pts = np.array([[220, 180, 1], [280, 240, 1]], dtype=np.float64)
    c_warped = (H_ego @ c_prev_pts.T).T
    p_cur = SimpleNamespace(frame_id=16, bbox_xyxy=(float(c_warped[0, 0]), float(c_warped[0, 1]), float(c_warped[1, 0]), float(c_warped[1, 1])))
    ego_parked = classify_ego_compensated_motion(p_cur, p_prev, H_ego, bg_med=25.0, img_w=1242, img_h=375)
    assert ego_parked['motion_state'] == 'parked_stationary' and not ego_parked['is_world_moving'], ego_parked

    # Oncoming car growing rapidly beyond ego homography -> moving_approaching
    m_prev = SimpleNamespace(frame_id=10, bbox_xyxy=(300.0, 170.0, 360.0, 230.0))
    m_cur = SimpleNamespace(frame_id=16, bbox_xyxy=(210.0, 150.0, 340.0, 270.0))
    ego_moving = classify_ego_compensated_motion(m_cur, m_prev, H_ego, bg_med=25.0, img_w=1242, img_h=375)
    assert ego_moving['is_world_moving'] and ego_moving['motion_state'] in ('moving_approaching', 'moving_world'), ego_moving

    # Verify fixed v5 synonym/antonym parsing ('cars in motion' <-> 'moving cars', 'opposite direction of ours' <-> 'same direction')
    q_v5 = [
        'cars in motion',
        'moving autos',
        'automobiles moving in the opposite direction of our own',
        'cars in the same direction of ours',
        'cars which are parked',
    ]
    KQ_v5, conf_v5, syn_v5, _ = build_v4_signed_query_kernel(q_v5, np.ones((5, 2, 4), dtype=np.float64))
    assert float(syn_v5[0, 1]) > 0.45 and not bool(conf_v5[0, 1]), (syn_v5[0, 1], conf_v5[0, 1])
    assert bool(conf_v5[2, 3]) and bool(conf_v5[0, 4]), (conf_v5[2, 3], conf_v5[0, 4])
    results['contract15_v5_cortical_routing_ego_motion_and_synonyms'] = dict(
        parked_state=ego_parked['motion_state'],
        moving_state=ego_moving['motion_state'],
        motion_synonym_w=round(float(syn_v5[0, 1]), 4),
        opp_vs_same_conflict=bool(conf_v5[2, 3]),
        motion_vs_parked_conflict=bool(conf_v5[0, 4]),
        passed=True,
    )

    # 16. FACE-v6: Strictly-PD Spectral Community Kernel (Bochner RBF), kron_signed_spec,
    #     Zero-Dataset-Hardcoding Semantic Cortical Routing & Universal Agent Ego-Motion
    from flex_uda.active.foveated_closed_form_core import build_v6_spectral_community_kernel
    from flex_uda.teacher.peripheral_foveal_views import (
        classify_semantic_cortical_route,
        classify_universal_agent_ego_motion,
    )
    # 2-team block affinity graph (10 tracks: 5 team A + 5 team B)
    block_vis = np.full((10, 10), 0.08, dtype=np.float64)
    block_vis[:5, :5] = 0.85
    block_vis[5:, 5:] = 0.85
    np.fill_diagonal(block_vis, 1.0)
    K_spec_blk = build_v6_spectral_community_kernel(block_vis)
    min_eig_spec_blk = float(np.linalg.eigvalsh(K_spec_blk).min())
    assert min_eig_spec_blk >= 0.149, min_eig_spec_blk
    assert np.allclose(np.diag(K_spec_blk), 1.0) and np.allclose(K_spec_blk, K_spec_blk.T)
    assert float(K_spec_blk[:5, :5].mean()) > float(K_spec_blk[:5, 5:].mean()) + 0.40

    # Random dense graph strict PD check + kron_signed_spec exact training/grid equivalence
    KT_spec_syn = build_v6_spectral_community_kernel(KT_v3)
    min_eig_spec_syn = float(np.linalg.eigvalsh(KT_spec_syn).min())
    assert min_eig_spec_syn >= 0.149, min_eig_spec_syn
    mk_v6 = AdaptiveKroneckerRKHSModel(
        m_grid, s_grid, pcd_split=pcd_sp, blocks=blks_k,
        K_Q=KQ_s, K_Q_wide=KQ_w, K_Q_signed=KQ_sig,
        K_T_vis=KT_v3, K_T_mot=KT_m3, K_T_kin=KT_kin, K_T_clique=KT_c3, K_T_spec=KT_spec_syn,
        allow_kronecker=True, device='cpu',
    )
    f_spec_tr, _ = mk_v6.fit(
        x_vid_k, q_tr_k, k_tr_k, y_vid_k, w_vid_k, aux_x_k, aux_y_k, aux_w_k,
        protocol='PRESUPPOSED', fixed_spec=('kron_signed_spec', 0.80, 0.0, 0.20), fixed_lambda=1e-2, compute_loto=True,
    )
    spec_pred_err = float(np.max(np.abs(mk_v6.predict_grid_logits(x_grid, use_loto_alpha=True)[q_tr_k, k_tr_k] - f_spec_tr)))
    assert spec_pred_err < 1e-5, spec_pred_err

    # Zero-dataset-hardcoding Semantic Cortical Routing (takes NO target/dataset argument!)
    r_car, a_car = classify_semantic_cortical_route('white cars', 'CROP')
    r_ped_app, a_ped_app = classify_semantic_cortical_route('pedestrians in white t-shirts and jeans', 'CROP')
    r_ped_pos, a_ped_pos = classify_semantic_cortical_route('pedestrians on the left side', 'CROP')
    # Whole-word matching: 'sporting' must NOT trigger spatial routing, 'backpack' must NOT match 'back'
    r_sporting, _ = classify_semantic_cortical_route('someone on foot is sporting a backpack', 'CROP')
    assert r_sporting == 'FOVEAL_CLEAN', r_sporting
    r_ped_mov, a_ped_mov = classify_semantic_cortical_route('pedestrians walking across the street', 'CROP')
    r_sport_side, _ = classify_semantic_cortical_route('dark-side team player', 'FRAME_BOX')
    r_dance_app, _ = classify_semantic_cortical_route('dancing person dressed all in black', 'CROP')
    assert r_car == 'DORSAL_EGO_KINEMATIC' and a_car['ent'] > 0
    assert r_ped_app == 'FOVEAL_CLEAN' and a_ped_app['ent'] < 0
    assert r_ped_pos == 'DORSAL_SPATIAL' and a_ped_pos['side'] > 0
    assert r_ped_mov == 'DORSAL_EGO_KINEMATIC' and a_ped_mov['ent'] < 0 and a_ped_mov['mot'] > 0
    assert r_sport_side == 'DORSAL_SPATIAL' and r_dance_app == 'FOVEAL_CLEAN'

    # Universal non-vehicle agent ego-motion emits ZERO vehicle/road jargon
    agent_stat = classify_universal_agent_ego_motion(p_cur, p_prev, H_ego, bg_med=25.0, img_w=1242, img_h=375)
    agent_mov = classify_universal_agent_ego_motion(m_cur, m_prev, H_ego, bg_med=25.0, img_w=1242, img_h=375)
    for bad_tok in ('parked', 'headlights', 'taillights', 'lane'):
        assert bad_tok not in agent_stat['text'].lower() and bad_tok not in agent_mov['text'].lower()
    assert (not agent_stat['is_world_moving']) and agent_mov['is_world_moving']

    results['contract16_face_v6_spectral_community_and_semantic_routing'] = dict(
        min_eig_spec_block=round(min_eig_spec_blk, 4),
        min_eig_spec_syn=round(min_eig_spec_syn, 4),
        intra_vs_inter_block=(round(float(K_spec_blk[:5, :5].mean()), 4), round(float(K_spec_blk[:5, 5:].mean()), 4)),
        kron_signed_spec_err=spec_pred_err,
        routes=dict(car=r_car, ped_app=r_ped_app, ped_pos=r_ped_pos, ped_mov=r_ped_mov, sport_side=r_sport_side, dance_app=r_dance_app),
        passed=True,
    )

    out_dir = ROOT / 'a100_runs/visual_classical_20261121/supervisor/foveated_closed_form_contract_20261129'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        status='PASS_FOVEATED_CLOSED_FORM_RSI_MATHEMATICAL_CONTRACT',
        contracts_passed=len(results),
        results=results,
        GT_open_attempts=0,
    )
    atomic_json(out_dir / 'result.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
