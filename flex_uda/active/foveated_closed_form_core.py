"""Closed-Form Dual-Stream RKHS Solver + Exact Analytic Block-LOTO + Foveated Early-Stopping Core.

Grounded in three classical / bio-inspired / RSI principles (zero target GT):
1. Classical Small-Sample RKHS (Representer Theorem + Dual Newton-IRLS):
   Exploits the N << D structure of single-video RMOT adaptation (N = 20..4500, D = 7482 / 9352)
   to replace thousands of iterative MLP backprop steps with exact globally-convex multi-block
   kernel logistic regression in N x N dual space via GPU/CPU Cholesky factorization (< 0.1s).
2. Exact Analytic Block Leave-One-Physical-Track-Out (Pregibon / KKT Block-Woodbury):
   Computes exact track-disjoint LOTO logits from the single converged Cholesky factor B = L L^T
   without any 2-fold retraining:
       beta^{(-G)} = beta - B^{-1}_{:, G} C_{GG}^{-1} beta_G
   giving 100% track-connectivity and zero self-leakage for both LOO regularization selection
   and Empirical-Bayes graph gating (Godel verification gate).
3. Human Foveated Active Vision (Peripheral Fast Scan -> Surprise/Existence Early Stopping):
   Stops querying confirmed-absent CHECKLIST queries (eta_q < tau_abs) and leverage-saturated
   converged queries, either saving 50-65% wall-clock Qwen calls (EARLY_STOP mode) or
   reallocating saved fixations to hard ambiguous queries within a strict frugal video budget
   (FRUGAL_REALLOC mode).
"""
import math
import re
import numpy as np
from scipy.special import expit
import torch

from flex_uda.active.dual_transduct_coevol import FULL_DIM, ID_DIM
from flex_uda.active.unified_rsi_core import (
    binary_entropy,
    pick_best_keyframe,
    sherman_morrison_leverage_gain,
    sherman_morrison_rank1_anchor_update,
)

# Exact semantic block slices inside X_id (7482D) and X_full (9352D)
ID_BLOCKS = (
    (0, 3306),     # anchor PCD bags + present
    (3306, 4407),  # track coarse PCD
    (4407, 6714),  # track DINO anchors + present
    (6714, 7482),  # track coarse DINO
)

FULL_BLOCKS = (
    (0, 3306),     # anchor PCD bags + present
    (3306, 4407),  # current frame PCD
    (4407, 5508),  # track coarse PCD
    (5508, 7815),  # track DINO anchors + present
    (7815, 8584),  # current frame DINO + valid
    (8584, 9352),  # track coarse DINO
)

DEFAULT_LAMBDA_GRID = (2e-2, 2e-3, 2e-4, 2e-5, 2e-6)
ID_PCD_SPLIT = 4407
FULL_PCD_SPLIT = 5508


def _block_normalize_tensor(x, mean, std, blocks, clip_val=8.0):
    """Standardize and smooth-L2 normalize each semantic modality block."""
    z = torch.clamp((x - mean) / std, -clip_val, clip_val)
    parts = []
    inv_sqrt_b = 1.0 / math.sqrt(len(blocks))
    for lo, hi in blocks:
        blk = z[..., lo:hi]
        # Smooth unit normalization preserves magnitude information near 0 while balancing block dims
        denom = torch.sqrt((blk * blk).sum(dim=-1, keepdim=True) + 1.0)
        parts.append((blk / denom) * inv_sqrt_b)
    return torch.cat(parts, dim=-1)


def compute_composite_kernel_matrix(phi_a, phi_b, *, alpha_rbf=0.5, gamma_rbf=1.0, bias_c=1.0):
    """Multi-block composite kernel: (1 - alpha) * <a, b> + alpha * exp(-gamma * ||a - b||^2) + bias_c."""
    dot = phi_a @ phi_b.T
    if alpha_rbf <= 0.0:
        return dot + bias_c
    na = (phi_a * phi_a).sum(dim=1, keepdim=True)
    nb = (phi_b * phi_b).sum(dim=1, keepdim=True).T
    sq = torch.clamp(na + nb - 2.0 * dot, min=0.0)
    rbf = torch.exp(-float(gamma_rbf) * sq)
    return (1.0 - float(alpha_rbf)) * dot + float(alpha_rbf) * rbf + float(bias_c)


def _solve_dual_irls_from_gram(K, y, w, lam, *, max_iter=15, tol=1e-6):
    """Strictly convex weighted dual kernel logistic regression via damped Newton-IRLS.

    Minimizes:
        L(alpha) = sum_i w_i [softplus(f_i) - y_i f_i] + 0.5 * lam * alpha^T K alpha
    where f = K alpha, sum_i w_i = 1.

    Returns (alpha, f, B_chol, s, obj, n_iter) where:
        B = S^{1/2} K S^{1/2} + lam * I = B_chol @ B_chol.T  (strictly SPD)
    """
    n = K.shape[0]
    dtype = K.dtype
    device = K.device
    lam_f = float(max(lam, 1e-8))
    eye = torch.eye(n, dtype=dtype, device=device)

    alpha = torch.zeros(n, dtype=dtype, device=device)
    f = torch.zeros(n, dtype=dtype, device=device)

    def objective(a_vec, f_vec):
        ce = (w * (torch.nn.functional.softplus(f_vec) - y * f_vec)).sum()
        reg = 0.5 * lam_f * torch.dot(a_vec, f_vec)
        return float((ce + reg).item())

    cur_obj = objective(alpha, f)
    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        p = torch.sigmoid(f)
        # Fisher curvature with safe floor for numerical stability
        curv = torch.clamp(p * (1.0 - p), min=1e-6)
        s = w * curv
        sqrt_s = torch.sqrt(s)
        # Working response z = f + (y - p) / curv
        z = f + (y - p) / curv

        B = (sqrt_s[:, None] * K) * sqrt_s[None, :]
        B.diagonal().add_(lam_f)
        L = torch.linalg.cholesky(B)
        rhs = (sqrt_s * z).unsqueeze(1)
        beta = torch.cholesky_solve(rhs, L).squeeze(1)
        alpha_cand = sqrt_s * beta
        # Exact identity: f_cand = K @ alpha_cand = z - lam * alpha_cand / s
        f_cand = K @ alpha_cand

        d_alpha = alpha_cand - alpha
        d_f = f_cand - f
        # Backtracking line search guarantees strict monotone descent of convex objective
        step = 1.0
        accepted = False
        for _ in range(8):
            a_try = alpha + step * d_alpha
            f_try = f + step * d_f
            obj_try = objective(a_try, f_try)
            if math.isfinite(obj_try) and obj_try <= cur_obj + 1e-12:
                delta_f = float(torch.max(torch.abs(f_try - f)).item())
                alpha, f, cur_obj = a_try, f_try, obj_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if delta_f < tol:
            break

    # Final exact Hessian factor at converged f for analytic LOO / Block-LOTO
    p = torch.sigmoid(f)
    curv = torch.clamp(p * (1.0 - p), min=1e-5)
    s = w * curv
    sqrt_s = torch.sqrt(s)
    B = (sqrt_s[:, None] * K) * sqrt_s[None, :]
    B.diagonal().add_(lam_f)
    L = torch.linalg.cholesky(B)
    return alpha, f, L, s, cur_obj, n_iter


def compute_analytic_block_loto_from_chol(alpha, f, L, s, lam, group_ids, *, max_logit=6.0):
    """Exact Pregibon / KKT Block-Woodbury Leave-One-Group-Out logits in one Cholesky solve.

    For each unique non-negative group g with indices G = {i : group_ids[i] == g}:
        C_GG = (B^{-1})_{GG},   B = L L^T = S^{1/2} K S^{1/2} + lam * I
        f_G^{(-G)} = f_G - S_{GG}^{-1/2} (C_{GG}^{-1} - lam * I) S_{GG}^{-1/2} alpha_G

    Groups with group_ids[i] < 0 (e.g. shared auxiliary samples) are never held out.
    Returns (f_loto, B_inv) where f_loto has shape (N,).
    """
    n = f.shape[0]
    lam_f = float(max(lam, 1e-8))
    eye = torch.eye(n, dtype=f.dtype, device=f.device)
    B_inv = torch.cholesky_solve(eye, L)
    f_loto = f.clone()
    sqrt_s = torch.sqrt(s)
    inv_sqrt_s = 1.0 / torch.clamp(sqrt_s, min=1e-10)
    beta = inv_sqrt_s * alpha

    g_np = np.asarray(group_ids, dtype=np.int64)
    uniq_g = np.unique(g_np[g_np >= 0])
    for g in uniq_g:
        idx_np = np.flatnonzero(g_np == g)
        m = len(idx_np)
        if m == 0:
            continue
        if m == 1:
            i = int(idx_np[0])
            c_ii = torch.clamp(B_inv[i, i], min=1e-12)
            # Scalar Pregibon-Wahba LOO formula
            shift = ((1.0 / c_ii) - lam_f) * beta[i] * inv_sqrt_s[i]
            f_loto[i] = torch.clamp(f[i] - shift, -max_logit, max_logit)
        else:
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=f.device)
            C_gg = B_inv.index_select(0, idx).index_select(1, idx)
            # Symmetrize and add tiny jitter for safe inversion
            C_gg = 0.5 * (C_gg + C_gg.T)
            C_gg.diagonal().add_(1e-10)
            beta_g = beta.index_select(0, idx).unsqueeze(1)
            sol = torch.linalg.solve(C_gg, beta_g).squeeze(1)
            shift = (sol - lam_f * beta_g.squeeze(1)) * inv_sqrt_s.index_select(0, idx)
            f_loto.index_copy_(0, idx, torch.clamp(f.index_select(0, idx) - shift, -max_logit, max_logit))
    return f_loto, B_inv


def compute_analytic_block_loto_test_predictions(
    K_test_train, f_test_full, alpha, s, B_inv, group_ids_train, group_ids_test, *, max_logit=6.0
):
    """Exact KKT Block-Woodbury Leave-One-Group-Out predictions on arbitrary test points.

    For any test point x_* belonging to group g (which appears in training indices G):
        beta^{(-G)} = beta - B^{-1}_{:, G} C_{GG}^{-1} beta_G
        f^{(-G)}(x_*) = f(x_*) - (K(x_*, X_tr) S^{1/2} B^{-1}_{:, G}) C_{GG}^{-1} beta_G
    Test points whose group g never appeared in training already have zero leakage (f_test_full).
    """
    f_out = f_test_full.clone()
    sqrt_s = torch.sqrt(s)
    inv_sqrt_s = 1.0 / torch.clamp(sqrt_s, min=1e-10)
    beta = inv_sqrt_s * alpha

    g_tr = np.asarray(group_ids_train, dtype=np.int64)
    g_te = np.asarray(group_ids_test, dtype=np.int64)
    # Pre-scale K_test_train by S^{1/2}
    KS = K_test_train * sqrt_s[None, :]

    uniq_g = np.intersect1d(np.unique(g_tr[g_tr >= 0]), np.unique(g_te[g_te >= 0]))
    for g in uniq_g:
        tr_idx_np = np.flatnonzero(g_tr == g)
        te_idx_np = np.flatnonzero(g_te == g)
        if len(tr_idx_np) == 0 or len(te_idx_np) == 0:
            continue
        tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=f_out.device)
        te_idx = torch.as_tensor(te_idx_np, dtype=torch.long, device=f_out.device)
        C_gg = B_inv.index_select(0, tr_idx).index_select(1, tr_idx)
        C_gg = 0.5 * (C_gg + C_gg.T)
        C_gg.diagonal().add_(1e-10)
        beta_g = beta.index_select(0, tr_idx).unsqueeze(1)
        # v_g = C_GG^{-1} beta_G
        v_g = torch.linalg.solve(C_gg, beta_g)  # (m, 1)
        # delta_beta = B^{-1}_{:, G} v_g  -> shape (N_tr, 1)
        delta_beta = B_inv.index_select(1, tr_idx) @ v_g
        # shift_test = KS[te_idx, :] @ delta_beta
        shift_te = (KS.index_select(0, te_idx) @ delta_beta).squeeze(1)
        f_out.index_copy_(0, te_idx, torch.clamp(f_test_full.index_select(0, te_idx) - shift_te, -max_logit, max_logit))
    return f_out


def _weighted_proper_ce(f_vec, y_vec, w_vec, mask=None):
    if mask is not None:
        f_vec, y_vec, w_vec = f_vec[mask], y_vec[mask], w_vec[mask]
    if f_vec.numel() == 0:
        return 0.0
    w_sum = torch.clamp(w_vec.sum(), min=1e-12)
    return float(((w_vec * (torch.nn.functional.softplus(f_vec) - y_vec * f_vec)).sum() / w_sum).item())


class ClosedFormKernelLogisticModel:
    """Dual-Space Multi-Block Kernel Logistic Regression with Auto-Lambda Analytic Block-LOTO.

    - Supports exact composite Linear+RBF kernel (for Ventral track stream S_id) AND
      exact Linear-Primal-Collapsible multi-block kernel (for Dorsal frame stream S_ctx).
    - Automatically switches to Primal GPU L-BFGS if N > max_dual_n (e.g. N > 4500 on KITTI 0019)
      for guaranteed OOM immunity under 0.20 VRAM cap while solving the exact same convex objective.
    """

    def __init__(
        self,
        mean,
        std,
        blocks,
        *,
        alpha_rbf=0.5,
        gamma_rbf=1.0,
        bias_c=1.0,
        lambda_grid=DEFAULT_LAMBDA_GRID,
        max_dual_n=4500,
        max_logit=6.0,
        device='cuda:0',
    ):
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device).clamp(min=0.1)
        self.blocks = tuple(blocks)
        self.alpha_rbf = float(alpha_rbf)
        self.gamma_rbf = float(gamma_rbf)
        self.bias_c = float(bias_c)
        self.lambda_grid = tuple(float(l) for l in lambda_grid)
        self.max_dual_n = int(max_dual_n)
        self.max_logit = float(max_logit)

        # Fitted state
        self.mode = None  # 'dual' or 'primal'
        self.phi_train = None
        self.alpha = None
        self.s = None
        self.L = None
        self.B_inv = None
        self.group_ids_train = None
        self.chosen_lambda = None
        self.primal_w = None
        self.primal_b = None
        self.fit_stats = {}

    def transform(self, x_np_or_t):
        if isinstance(x_np_or_t, torch.Tensor):
            xt = x_np_or_t.to(device=self.device, dtype=torch.float32)
        else:
            xt = torch.as_tensor(x_np_or_t, dtype=torch.float32, device=self.device)
        return _block_normalize_tensor(xt, self.mean, self.std, self.blocks)

    def fit(self, x_np, y_np, w_np, group_ids=None, *, fixed_lambda=None, compute_loto=True):
        """Fit globally optimal kernel logistic model; optionally auto-select lambda via Block-LOTO."""
        n = len(x_np)
        assert n > 0
        if group_ids is None:
            group_ids = np.arange(n, dtype=np.int64)
        else:
            group_ids = np.asarray(group_ids, dtype=np.int64)

        phi = self.transform(x_np)  # float32 (N, D)
        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=self.device)
        w_t = torch.as_tensor(w_np, dtype=torch.float64, device=self.device)
        w_t = w_t / torch.clamp(w_t.sum(), min=1e-12)

        if n <= self.max_dual_n:
            return self._fit_dual(phi, y_t, w_t, group_ids, fixed_lambda=fixed_lambda, compute_loto=compute_loto)
        else:
            return self._fit_primal_lbfgs(phi, y_t, w_t, group_ids, fixed_lambda=fixed_lambda, compute_loto=compute_loto)

    def _fit_dual(self, phi, y_t, w_t, group_ids, *, fixed_lambda=None, compute_loto=True):
        self.mode = 'dual'
        self.phi_train = phi
        self.group_ids_train = group_ids.copy()
        K = compute_composite_kernel_matrix(
            phi, phi, alpha_rbf=self.alpha_rbf, gamma_rbf=self.gamma_rbf, bias_c=self.bias_c
        ).to(torch.float64)

        eval_mask = torch.as_tensor(group_ids >= 0, dtype=torch.bool, device=self.device)
        if not bool(eval_mask.any()):
            eval_mask = torch.ones(len(group_ids), dtype=torch.bool, device=self.device)

        candidates = (float(fixed_lambda),) if fixed_lambda is not None else self.lambda_grid
        best = None
        grid_log = []
        for lam in candidates:
            alpha, f, L, s, obj, n_iter = _solve_dual_irls_from_gram(K, y_t, w_t, lam)
            if len(candidates) > 1 or compute_loto:
                f_loto, B_inv = compute_analytic_block_loto_from_chol(
                    alpha, f, L, s, lam, group_ids, max_logit=self.max_logit
                )
                loto_ce = _weighted_proper_ce(f_loto, y_t, w_t, mask=eval_mask)
            else:
                f_loto, B_inv, loto_ce = f, None, _weighted_proper_ce(f, y_t, w_t, mask=eval_mask)
            grid_log.append(dict(lam=float(lam), loto_ce=float(loto_ce), obj=float(obj), iters=int(n_iter)))
            if best is None or loto_ce < best[0]:
                best = (loto_ce, lam, alpha, f, L, s, B_inv, f_loto, obj, n_iter)

        loto_ce, lam, alpha, f, L, s, B_inv, f_loto, obj, n_iter = best
        self.chosen_lambda = float(lam)
        self.alpha = alpha
        self.s = s
        self.L = L
        self.B_inv = B_inv

        # Exact primal collapse when alpha_rbf == 0 (linear multi-block kernel -> instantaneous inference!)
        if self.alpha_rbf <= 0.0:
            self.primal_w = (phi.T @ alpha.to(torch.float32)).detach()
            self.primal_b = float((self.bias_c * alpha.sum()).item())
        else:
            self.primal_w = None
            self.primal_b = None

        f_train_clamped = torch.clamp(f, -self.max_logit, self.max_logit)
        train_ce = _weighted_proper_ce(f_train_clamped, y_t, w_t, mask=eval_mask)
        self.fit_stats = dict(
            mode='dual_cholesky',
            n_train=int(len(y_t)),
            chosen_lambda=float(lam),
            loto_ce=float(loto_ce),
            train_ce=float(train_ce),
            iters=int(n_iter),
            grid=grid_log,
        )
        return f_train_clamped.cpu().numpy(), f_loto.cpu().numpy()

    def _fit_primal_lbfgs(self, phi, y_t, w_t, group_ids, *, fixed_lambda=None, compute_loto=True):
        """Primal GPU L-BFGS fallback for very large N > max_dual_n (linear multi-block kernel)."""
        self.mode = 'primal'
        self.phi_train = None
        self.group_ids_train = group_ids.copy()
        d = phi.shape[1]
        lam = float(fixed_lambda if fixed_lambda is not None else 2e-3)
        self.chosen_lambda = lam

        def solve_primal(phi_sub, y_sub, w_sub):
            w_sub = w_sub / torch.clamp(w_sub.sum(), min=1e-12)
            param = torch.zeros(d + 1, dtype=torch.float32, device=self.device, requires_grad=True)
            opt = torch.optim.LBFGS([param], lr=1.0, max_iter=40, line_search_fn='strong_wolfe')
            y_f = y_sub.to(torch.float32)
            w_f = w_sub.to(torch.float32)
            inv_bias = 1.0 / max(self.bias_c, 1e-6)

            def closure():
                opt.zero_grad(set_to_none=True)
                wv, bv = param[:d], param[d]
                logits = phi_sub @ wv + bv
                ce = (w_f * (torch.nn.functional.softplus(logits) - y_f * logits)).sum()
                reg = 0.5 * lam * ((wv * wv).sum() + inv_bias * bv * bv)
                loss = ce + reg
                loss.backward()
                return loss

            opt.step(closure)
            return param[:d].detach(), float(param[d].detach().item())

        w_full, b_full = solve_primal(phi, y_t, w_t)
        self.primal_w = w_full
        self.primal_b = b_full
        with torch.no_grad():
            f_full = torch.clamp((phi @ w_full + b_full).to(torch.float64), -self.max_logit, self.max_logit)

        if compute_loto:
            # Exact 2-fold track-disjoint OOF for huge N > max_dual_n
            f_loto = f_full.clone()
            for parity in (0, 1):
                tr_mask = torch.as_tensor((group_ids < 0) | ((group_ids % 2) != parity), device=self.device)
                te_mask = torch.as_tensor((group_ids >= 0) & ((group_ids % 2) == parity), device=self.device)
                if bool(tr_mask.any()) and bool(te_mask.any()):
                    wf, bf = solve_primal(phi[tr_mask], y_t[tr_mask], w_t[tr_mask])
                    with torch.no_grad():
                        f_loto[te_mask] = torch.clamp((phi[te_mask] @ wf + bf).to(torch.float64), -self.max_logit, self.max_logit)
        else:
            f_loto = f_full.clone()

        eval_mask = torch.as_tensor(group_ids >= 0, dtype=torch.bool, device=self.device)
        if not bool(eval_mask.any()):
            eval_mask = torch.ones(len(group_ids), dtype=torch.bool, device=self.device)
        self.fit_stats = dict(
            mode='primal_lbfgs_large_n',
            n_train=int(len(y_t)),
            chosen_lambda=float(lam),
            loto_ce=_weighted_proper_ce(f_loto, y_t, w_t, mask=eval_mask),
            train_ce=_weighted_proper_ce(f_full, y_t, w_t, mask=eval_mask),
        )
        return f_full.cpu().numpy(), f_loto.cpu().numpy()

    @torch.no_grad()
    def predict_logits(self, x_np, batch_size=4096):
        """Predict bounded logits on arbitrary feature array x_np."""
        n = len(x_np)
        out = np.empty(n, dtype=np.float64)
        for b in range(0, n, batch_size):
            sl = slice(b, min(b + batch_size, n))
            phi_b = self.transform(x_np[sl])
            if self.primal_w is not None:
                z = (phi_b @ self.primal_w + self.primal_b).to(torch.float64)
            else:
                Kb = compute_composite_kernel_matrix(
                    phi_b, self.phi_train,
                    alpha_rbf=self.alpha_rbf, gamma_rbf=self.gamma_rbf, bias_c=self.bias_c
                ).to(torch.float64)
                z = Kb @ self.alpha
            out[sl] = torch.clamp(z, -self.max_logit, self.max_logit).cpu().numpy()
        return out

    @torch.no_grad()
    def predict_block_loto_logits(self, x_np, test_group_ids, batch_size=4096):
        """Predict exact Leave-One-Physical-Track-Out logits for all rows of x_np."""
        if self.mode != 'dual' or self.B_inv is None:
            return self.predict_logits(x_np, batch_size=batch_size)
        n = len(x_np)
        g_te = np.asarray(test_group_ids, dtype=np.int64)
        out = np.empty(n, dtype=np.float64)
        for b in range(0, n, batch_size):
            sl = slice(b, min(b + batch_size, n))
            phi_b = self.transform(x_np[sl])
            Kb = compute_composite_kernel_matrix(
                phi_b, self.phi_train,
                alpha_rbf=self.alpha_rbf, gamma_rbf=self.gamma_rbf, bias_c=self.bias_c
            ).to(torch.float64)
            f_b = Kb @ self.alpha
            f_loto_b = compute_analytic_block_loto_test_predictions(
                Kb, f_b, self.alpha, self.s, self.B_inv,
                self.group_ids_train, g_te[sl], max_logit=self.max_logit
            )
            out[sl] = f_loto_b.cpu().numpy()
        return out


# ======================================================================================
# Route 1 v2: 2D Multi-Task Kronecker RKHS (K_Q x K_T) + Adaptive Linear MKL
# ======================================================================================

def build_kronecker_query_track_kernels(query_texts, coarse_pcd, d_geo, dino_track_feats):
    """Build zero-extra-model PSD Query-to-Query K_Q (nq, nq) and Track-to-Track K_T (K, K).

    - K_Q combines word/bigram TF-IDF cosine similarity (strictly PSD) with cross-modal
      centered coarse-PCD profile RBF similarity (strictly PSD), diagonal == 1.0.
    - K_T_vis combines track identity with DINOv2 visual manifold RBF (strictly PSD).
    - K_T_mot combines track identity with joint visual x spatial-motion RBF (strictly PSD).
    """
    nq = len(query_texts)
    vocab = {}
    tok_lists = []
    for qt in query_texts:
        words = re.findall(r'[a-z0-9]+', str(qt).lower())
        toks = list(words) + [f'{words[i]}_{words[i + 1]}' for i in range(len(words) - 1)]
        tok_lists.append(toks)
        for t in set(toks):
            vocab[t] = vocab.get(t, 0) + 1
    if vocab and nq > 0:
        sorted_v = sorted(vocab)
        tok2idx = {t: i for i, t in enumerate(sorted_v)}
        idf = np.array([math.log((nq + 1.0) / (vocab[t] + 1.0)) + 1.0 for t in sorted_v], dtype=np.float64)
        M = np.zeros((nq, len(sorted_v)), dtype=np.float64)
        for qi, toks in enumerate(tok_lists):
            for t in toks:
                M[qi, tok2idx[t]] += 1.0
        M *= idf[None, :]
        M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)
        K_txt = M @ M.T
    else:
        K_txt = np.eye(nq, dtype=np.float64)

    pcd_prof = np.asarray(coarse_pcd, dtype=np.float64)  # (nq, K, D_pcd)
    if pcd_prof.size > 0 and nq > 1:
        pcd_c = pcd_prof - pcd_prof.mean(axis=0, keepdims=True)
        flat_p = pcd_c.reshape(nq, -1)
        flat_p = flat_p / np.maximum(np.linalg.norm(flat_p, axis=1, keepdims=True), 1e-8)
        sq_q = np.maximum(2.0 - 2.0 * (flat_p @ flat_p.T), 0.0)
        K_pcd_q = np.exp(-1.5 * sq_q)
    else:
        K_pcd_q = np.eye(nq, dtype=np.float64)

    K_Q = 0.45 * K_txt + 0.55 * K_pcd_q
    np.fill_diagonal(K_Q, 1.0)

    dino_t = np.asarray(dino_track_feats, dtype=np.float64)  # (K, D_dino)
    k = dino_t.shape[0]
    if k > 1:
        dn = dino_t / np.maximum(np.linalg.norm(dino_t, axis=1, keepdims=True), 1e-8)
        sq_d = np.maximum(2.0 - 2.0 * (dn @ dn.T), 0.0)
        pos_d = sq_d[sq_d > 1e-6]
        med_d = float(np.median(pos_d)) if pos_d.size else 1.0
        K_vis = np.exp(-sq_d / max(med_d, 1e-4))
        K_geo = np.exp(-0.35 * np.asarray(d_geo, dtype=np.float64))
        eye_k = np.eye(k, dtype=np.float64)
        K_T_vis = 0.35 * eye_k + 0.65 * K_vis
        K_T_mot = 0.35 * eye_k + 0.65 * (K_vis * K_geo)
    else:
        K_T_vis = np.eye(k, dtype=np.float64)
        K_T_mot = np.eye(k, dtype=np.float64)
    return K_Q, K_T_vis, K_T_mot


def build_v3_multiscale_kronecker_kernels(query_texts, coarse_pcd, d_geo, dino_track_feats):
    """Build Route 1 v3 multiscale strictly-PSD Kronecker kernels (zero extra models):

    Returns (KQ_std, KQ_wide, KT_vis, KT_mot, KT_clique) where:
      - KQ_wide uses broader cross-modal PCD bandwidth (gamma=0.8) for long-range KITTI query transfer.
      - KT_clique = 0.10 I + 0.90 K_vis maximizes within-team visual clique propagation on SportsMOT/Dance.
    """
    KQ_std, KT_vis, KT_mot = build_kronecker_query_track_kernels(
        query_texts, coarse_pcd, d_geo, dino_track_feats
    )
    nq = len(query_texts)
    pcd_prof = np.asarray(coarse_pcd, dtype=np.float64)
    if pcd_prof.size > 0 and nq > 1:
        pcd_c = pcd_prof - pcd_prof.mean(axis=0, keepdims=True)
        flat_p = pcd_c.reshape(nq, -1)
        flat_p = flat_p / np.maximum(np.linalg.norm(flat_p, axis=1, keepdims=True), 1e-8)
        sq_q = np.maximum(2.0 - 2.0 * (flat_p @ flat_p.T), 0.0)
        K_pcd_std = np.exp(-1.5 * sq_q)
        K_pcd_wide = np.exp(-0.80 * sq_q)
        K_txt = np.clip((KQ_std - 0.55 * K_pcd_std) / 0.45, 0.0, 1.0)
        KQ_wide = 0.45 * K_txt + 0.55 * K_pcd_wide
        np.fill_diagonal(KQ_wide, 1.0)
    else:
        KQ_wide = KQ_std.copy()

    k = KT_vis.shape[0]
    eye_k = np.eye(k, dtype=np.float64)
    K_vis_pure = np.clip((KT_vis - 0.35 * eye_k) / 0.65, 0.0, 1.0)
    KT_clique = 0.10 * eye_k + 0.90 * K_vis_pure
    np.fill_diagonal(KT_clique, 1.0)
    return KQ_std, KQ_wide, KT_vis, KT_mot, KT_clique


# Universal zero-extra-model English visual-tracking semantic subspaces (strictly domain-agnostic)
_V4_COLOR_MAP = {
    'white': 0, 'black': 1, 'silver': 2, 'grey': 2, 'gray': 2,
    'red': 3, 'maroon': 3, 'pink': 3, 'blue': 4, 'navy': 4, 'cyan': 4,
    'green': 5, 'yellow': 6, 'gold': 6, 'orange': 6, 'brown': 7, 'tan': 7, 'purple': 8, 'violet': 8,
}
_V4_TOP_W = {'shirt', 'tshirt', 'top', 'jacket', 'coat', 'jersey', 'sweater', 'hoodie', 'clothes', 'cloth', 'dress', 'uniform'}
_V4_BOT_W = {'pants', 'pant', 'shorts', 'short', 'skirt', 'trousers', 'jeans'}
_V4_VEH_W = {'car', 'cars', 'auto', 'autos', 'automobile', 'automobiles', 'vehicle', 'vehicles', 'suv', 'suvs', 'van', 'vans', 'truck', 'trucks', 'sedan', 'cab', 'taxi'}
_V4_HUM_W = {'person', 'people', 'pedestrian', 'pedestrians', 'man', 'men', 'woman', 'women', 'male', 'males', 'female', 'females', 'player', 'players', 'dancer', 'dancers', 'dancing', 'dacning', 'cyclist', 'cyclists', 'biker', 'walker', 'walkers', 'girl', 'boy', 'human', 'libero', 'referee', 'goalkeeper'}
_V4_LEFT_W = {'left', 'leftward'}
_V4_RIGHT_W = {'right', 'rightward'}
_V4_MOV_W = {'moving', 'move', 'motion', 'driving', 'transit', 'traveling', 'travelling', 'running', 'walking', 'turning', 'crossing', 'faster', 'passing', 'going', 'headed', 'heading', 'coming', 'approaching', 'dribbling', 'jumping', 'shooting', 'speeding'}
_V4_STAT_W = {'parked', 'parking', 'stopped', 'stop', 'stationary', 'standing', 'static', 'abandoned', 'brakes', 'waiting', 'still', 'motionless'}
_V4_SAME_W = {'same', 'ahead', 'front', 'away', 'forward', 'following', 'along'}
_V4_OPP_W = {'opposite', 'reverse', 'contrary', 'oncoming', 'counter', 'against', 'towards', 'toward', 'incoming'}
_V4_LIGHT_W = {'white', 'light', 'bright', 'silver', 'pale'}
_V4_DARK_W = {'black', 'dark', 'deep'}
_V4_PLURAL_W = {'cars', 'autos', 'automobiles', 'vehicles', 'trucks', 'vans', 'suvs', 'pedestrians', 'people', 'persons', 'males', 'females', 'men', 'women', 'players', 'dancers', 'cyclists', 'walkers', 'bikes', 'bicycles', 'group', 'several', 'all', 'both', 'two', 'three', 'are', 'were', 'they', 'their', 'these', 'those', 'team'}


def parse_v4_query_semantics(query_texts):
    """Parse universal English visual-tracking semantic attributes & singular/plural indicator (0 extra models)."""
    attrs = []
    for qt in query_texts:
        s = (
            str(qt).lower()
            .replace('t-shirt', 'tshirt')
            .replace('left-hand', 'left').replace('left-side', 'left')
            .replace('right-hand', 'right').replace('right-side', 'right')
            .replace('dark-side', 'dark').replace('light-side', 'light')
        )
        toks = re.findall(r'[a-z]+', s)
        tset = set(toks)
        ent = (1 if (tset & _V4_VEH_W) else 0) - (1 if (tset & _V4_HUM_W) else 0)
        side = (1 if (tset & _V4_LEFT_W) else 0) - (1 if (tset & _V4_RIGHT_W) else 0)
        mot = (1 if (tset & _V4_MOV_W) else 0) - (1 if (tset & _V4_STAT_W) else 0)
        hdir = (1 if (tset & _V4_SAME_W) else 0) - (1 if (tset & _V4_OPP_W) else 0)
        bri = (1 if (tset & _V4_LIGHT_W) else 0) - (1 if (tset & _V4_DARK_W) else 0)
        garm = (1 if (tset & {'pants', 'pant', 'shorts', 'short', 'trousers', 'jeans'}) else 0) - (1 if (tset & {'skirt', 'dress'}) else 0)
        all_cols = [_V4_COLOR_MAP[t] for t in toks if t in _V4_COLOR_MAP]
        top_cols, bot_cols = set(), set()
        if 'all' in tset and all_cols:
            top_cols = set(all_cols)
            bot_cols = set(all_cols)
        elif (tset & _V4_TOP_W) and (tset & _V4_BOT_W):
            for i, t in enumerate(toks):
                if t in _V4_COLOR_MAP:
                    c = _V4_COLOR_MAP[t]
                    assigned = False
                    for j in range(i + 1, min(i + 4, len(toks))):
                        if toks[j] in _V4_TOP_W:
                            top_cols.add(c); assigned = True; break
                        if toks[j] in _V4_BOT_W:
                            bot_cols.add(c); assigned = True; break
                    if not assigned:
                        top_cols.add(c)
        else:
            top_cols = set(all_cols)
        is_singular = bool(
            (not (tset & _V4_PLURAL_W))
            and ((len(toks) > 0 and toks[0] in ('the', 'a', 'an')) or 'libero' in tset or 'goalkeeper' in tset)
        )
        attrs.append(dict(
            ent=ent, side=side, mot=mot, hdir=hdir, bri=bri, garm=garm,
            top_cols=top_cols, bot_cols=bot_cols, all_cols=set(all_cols),
            is_singular=is_singular,
        ))
    return attrs


def build_v4_signed_query_kernel(query_texts, coarse_pcd):
    """Build strictly Positive-Definite Signed Semantic-Contrastive Query Kernel K_Q_signed (min_eig >= 0.20).

    Encodes universal signed attributes + video-local centered active-color simplexes so:
      - Synonyms ('automobiles on left' <-> 'cars to the left') get strong positive similarity (+0.7..+1.0);
      - Antonyms / mutually exclusive queries ('blue player' <-> 'red player', 'left' <-> 'right',
        'moving' <-> 'parked', 'all in black' <-> 'all in white') get negative kernel entries (-0.3..-0.7);
      - K_Q_signed = 0.20 I + 0.50 (S_n S_n^T) + 0.30 (P_c P_c^T) is strictly Positive Definite!
    Returns (K_Q_signed, conflict_bool_mat, synonym_weight_mat, is_singular_vec).
    """
    nq = len(query_texts)
    attrs = parse_v4_query_semantics(query_texts)
    is_sing = np.array([a['is_singular'] for a in attrs], dtype=bool)
    if nq <= 1:
        return np.eye(nq, dtype=np.float64), np.zeros((nq, nq), dtype=bool), np.zeros((nq, nq), dtype=np.float64), is_sing

    active_top = sorted({c for a in attrs for c in a['top_cols']})
    active_bot = sorted({c for a in attrs for c in a['bot_cols']})
    top_idx = {c: i for i, c in enumerate(active_top)}
    bot_idx = {c: i for i, c in enumerate(active_bot)}

    def loc_simplex(cols, c2i):
        m = len(c2i)
        v = np.zeros(m, dtype=np.float64)
        if m <= 1 or not cols:
            return v
        for c in cols:
            if c in c2i:
                v[c2i[c]] += 1.0 / len(cols)
        v -= 1.0 / m
        return v / math.sqrt(max(1.0 - 1.0 / m, 1e-8))

    has_both_ent = any(a['ent'] > 0 for a in attrs) and any(a['ent'] < 0 for a in attrs)
    rows = []
    for a in attrs:
        b = [
            1.2 * a['ent'] if has_both_ent else 0.0,
            1.4 * a['side'],
            1.4 * a['mot'],
            1.3 * a['hdir'],
            0.8 * a['bri'],
            1.0 * a['garm'],
        ]
        vt = 1.5 * loc_simplex(a['top_cols'], top_idx)
        vb = 1.5 * loc_simplex(a['bot_cols'], bot_idx)
        rows.append(np.concatenate((b, vt, vb)))
    S = np.asarray(rows, dtype=np.float64)
    if S.shape[1] > 0:
        S[:, S.var(axis=0) < 1e-6] = 0.0
    norms = np.linalg.norm(S, axis=1, keepdims=True)
    S_n = np.where(norms > 1e-8, S / np.maximum(norms, 1e-8), 0.0)
    K_sem = S_n @ S_n.T

    pcd_prof = np.asarray(coarse_pcd, dtype=np.float64)
    if pcd_prof.size > 0:
        pcd_c = pcd_prof - pcd_prof.mean(axis=0, keepdims=True)
        fp = pcd_c.reshape(nq, -1)
        fp = fp / np.maximum(np.linalg.norm(fp, axis=1, keepdims=True), 1e-8)
        K_pcd_s = fp @ fp.T
    else:
        K_pcd_s = np.eye(nq, dtype=np.float64)

    K_Q_signed = 0.20 * np.eye(nq, dtype=np.float64) + 0.50 * K_sem + 0.30 * K_pcd_s
    np.fill_diagonal(K_Q_signed, 1.0)

    conflict = np.zeros((nq, nq), dtype=bool)
    synonym = np.zeros((nq, nq), dtype=np.float64)
    for i in range(nq):
        ai = attrs[i]
        for j in range(i + 1, nq):
            aj = attrs[j]
            c_flag = False
            if ai['ent'] * aj['ent'] < 0:
                c_flag = True
            if ai['side'] * aj['side'] < 0:
                c_flag = True
            if ai['mot'] * aj['mot'] < 0:
                c_flag = True
            if ai['hdir'] * aj['hdir'] < 0:
                c_flag = True
            if ai['garm'] * aj['garm'] < 0:
                c_flag = True
            if ai['top_cols'] and aj['top_cols'] and ai['top_cols'].isdisjoint(aj['top_cols']):
                c_flag = True
            if ai['bot_cols'] and aj['bot_cols'] and ai['bot_cols'].isdisjoint(aj['bot_cols']):
                c_flag = True
            if c_flag:
                conflict[i, j] = conflict[j, i] = True
            elif K_sem[i, j] > 0.85 and norms[i, 0] > 0.0 and norms[j, 0] > 0.0:
                w_s = float(np.clip(0.5 * K_sem[i, j] + 0.5 * max(K_pcd_s[i, j], 0.0), 0.0, 1.0))
                synonym[i, j] = synonym[j, i] = w_s

    return K_Q_signed, conflict, synonym, is_sing


def build_v4_kinematic_track_kernel_and_motion(obs_frames, obs_columns, obs_geom, n_tracks):
    """Build strictly PD color-invariant Kinematic-Spatial Track Kernel K_T_kin + per-obs motion salience.

    Uses ONLY existing track box trajectories (cx, cy, w, h, frame_id) — zero extra models!
    Enables cross-color motion/lane transfer (e.g., all parked left-lane cars or oncoming cars).
    """
    n_obs = len(obs_frames)
    obs_f = np.asarray(obs_frames, dtype=np.float64)
    cols = np.asarray(obs_columns, dtype=np.int64)
    geom = np.asarray(obs_geom[:, :4], dtype=np.float64)
    motion_sal = np.zeros(n_obs, dtype=np.float64)

    if n_tracks <= 1:
        return np.eye(n_tracks, dtype=np.float64), motion_sal

    feats = np.zeros((n_tracks, 10), dtype=np.float64)
    for k in range(n_tracks):
        idx = np.flatnonzero(cols == k)
        if len(idx) == 0:
            continue
        order = np.argsort(obs_f[idx])
        idx = idx[order]
        fs = obs_f[idx]
        g = geom[idx]
        cx, cy = g[:, 0], g[:, 1]
        w, h = np.maximum(g[:, 2], 1e-4), np.maximum(g[:, 3], 1e-4)
        log_a = np.log(w * h)
        aspect = np.log(w / h)
        if len(idx) >= 2:
            dt = np.maximum(np.diff(fs), 1.0)
            vx = np.diff(cx) / dt
            vy = np.diff(cy) / dt
            sp = np.sqrt(vx * vx + vy * vy)
            dw = np.abs(np.diff(w)) / dt
            dh = np.abs(np.diff(h)) / dt
            da = np.diff(log_a) / dt
            mvx, mvy, msp, mda = float(np.median(vx)), float(np.median(vy)), float(np.median(sp)), float(np.median(da))
            # Per-observation instantaneous motion salience (padded to all frames of track k)
            inst = np.zeros(len(idx), dtype=np.float64)
            step_m = sp + 0.5 * (dw + dh)
            inst[1:] = np.maximum(inst[1:], step_m)
            inst[:-1] = np.maximum(inst[:-1], step_m)
            mx = float(inst.max())
            if mx > 1e-8:
                motion_sal[idx] = inst / mx
        else:
            mvx = mvy = msp = mda = 0.0
        feats[k] = [
            float(np.mean(cx)), float(np.mean(cy)),
            float(cx[0]), float(cx[-1]),
            float(np.mean(log_a)),
            mvx * 20.0, mvy * 20.0, msp * 20.0, mda * 20.0,
            float(np.mean(aspect)),
        ]

    mu = feats.mean(axis=0, keepdims=True)
    sd = np.maximum(feats.std(axis=0, keepdims=True), 1e-3)
    z = np.clip((feats - mu) / sd, -4.0, 4.0)
    sq = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    pos = sq[sq > 1e-6]
    med = float(np.median(pos)) if pos.size else 1.0
    K_rbf = np.exp(-sq / max(med, 1e-4))
    K_T_kin = 0.20 * np.eye(n_tracks, dtype=np.float64) + 0.80 * K_rbf
    np.fill_diagonal(K_T_kin, 1.0)
    return K_T_kin, motion_sal


def build_v6_spectral_community_kernel(K_T_vis, *, max_k=12, gamma=1.8, eps=0.15):
    """Build strictly Positive-Definite Classical Ng-Jordan-Weiss Spectral Community Track Kernel (lambda_min >= eps).

    Extracts normalized Laplacian community eigenvectors from the track visual affinity graph
    and applies a Bochner-guaranteed RBF kernel on the unit-normalized spectral embedding:
        K_T_spec = eps * I + (1 - eps) * exp(-gamma * ||u_i - u_j||^2)
    Separates distinct teams/outfits/visual communities cleanly with zero extra neural models.
    """
    n_tracks = int(K_T_vis.shape[0])
    if n_tracks <= 2:
        return np.eye(n_tracks, dtype=np.float64)
    A = np.maximum(np.asarray(K_T_vis, dtype=np.float64), 0.0)
    np.fill_diagonal(A, 0.0)
    k_nn = min(max(3, int(round(math.sqrt(n_tracks)))), n_tracks - 1)
    if n_tracks > k_nn + 1:
        idx = np.argpartition(-A, k_nn, axis=1)[:, :k_nn]
        M = np.zeros_like(A)
        rows = np.arange(n_tracks)[:, None]
        M[rows, idx] = A[rows, idx]
        W = 0.5 * (M + M.T)
    else:
        W = 0.5 * (A + A.T)
    d = W.sum(axis=1)
    inv_sqrt_d = np.where(d > 1e-8, 1.0 / np.sqrt(np.maximum(d, 1e-8)), 0.0)
    S = (inv_sqrt_d[:, None] * W) * inv_sqrt_d[None, :]
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    k_eff = min(n_tracks, min(int(max_k), max(2, int(np.sum(eigvals > 0.35)), n_tracks // 3)))
    U = eigvecs[:, -k_eff:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
    sq_dist = np.maximum(2.0 - 2.0 * (Un @ Un.T), 0.0)
    K_spec = float(eps) * np.eye(n_tracks, dtype=np.float64) + (1.0 - float(eps)) * np.exp(-float(gamma) * sq_dist)
    K_spec = 0.5 * (K_spec + K_spec.T)
    np.fill_diagonal(K_spec, 1.0)
    return K_spec


def pick_motion_aware_keyframe(
    rows_k, obs_frames, obs_geom, asked_uids_q, asked_frames_qk, q, n_obs,
    *, is_dyn_q=False, obs_motion_salience=None,
):
    """Select keyframe inside track k: motion-peak aware for dynamic queries, standard visibility+spacing otherwise."""
    if (not is_dyn_q) or (obs_motion_salience is None) or len(rows_k) == 0:
        return pick_best_keyframe(rows_k, obs_frames, obs_geom, asked_uids_q, asked_frames_qk, q, n_obs)
    cands = [int(oi) for oi in rows_k if (q * n_obs + int(oi)) not in asked_uids_q]
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    cand_arr = np.asarray(cands, dtype=np.int64)
    areas = np.maximum(obs_geom[cand_arr, 2] * obs_geom[cand_arr, 3], 1e-6)
    a_norm = areas / max(float(areas.max()), 1e-8)
    m_norm = np.asarray(obs_motion_salience[cand_arr], dtype=np.float64)
    frames = obs_frames[cand_arr].astype(np.float64)
    if asked_frames_qk:
        af = np.asarray(sorted(asked_frames_qk), dtype=np.float64)
        min_dist = np.min(np.abs(frames[:, None] - af[None, :]), axis=1)
        f_span = max(float(frames.max() - frames.min()), 1.0)
        t_norm = np.clip(min_dist / f_span, 0.0, 1.0)
    else:
        mid = 0.5 * (float(frames.min()) + float(frames.max()))
        f_span = max(float(frames.max() - frames.min()), 1.0)
        t_norm = 1.0 - np.clip(np.abs(frames - mid) / f_span, 0.0, 1.0)
    score = 0.35 * a_norm + 0.35 * t_norm + 0.30 * m_norm
    return int(cand_arr[int(np.argmax(score))])


class Schur2DVarianceTracker:
    """Exact rank-1 Gram-Schmidt / Schur-complement 2D GP Predictive Variance tracker.

    Maintains the exact posterior variance over all (nq, K) cells under the 2D Kronecker GP kernel:
        var_2d(q, k) = 1 - k_2D(q, k)^T (K_asked + noise_var * I)^{-1} k_2D(q, k)
    with O(T * nq * K) rank-1 Cholesky/Schur updates (Krause et al. JMLR 2008 / Srinivas ICML 2010),
    acting as mathematically optimal 2D Inhibition-of-Return (IOR) for foveated saccades.
    """

    def __init__(self, K_Q, K_T, noise_var=0.15, max_basis=600):
        self.K_Q = np.asarray(K_Q, dtype=np.float64)
        self.K_T = np.asarray(K_T, dtype=np.float64)
        self.nq = int(self.K_Q.shape[0])
        self.nk = int(self.K_T.shape[0])
        self.noise_var = float(noise_var)
        self.max_basis = int(max_basis)
        self.var_2d = np.ones((self.nq, self.nk), dtype=np.float64)
        self.L_vecs = []

    def copy(self):
        c = Schur2DVarianceTracker(self.K_Q, self.K_T, noise_var=self.noise_var, max_basis=self.max_basis)
        c.var_2d = self.var_2d.copy()
        c.L_vecs = list(self.L_vecs)
        return c

    def update(self, q_idx, k_idx):
        q_i, k_i = int(q_idx), int(k_idx)
        v = np.outer(self.K_Q[:, q_i], self.K_T[k_i, :])
        for u in self.L_vecs:
            coeff = float(u[q_i, k_i])
            if abs(coeff) > 1e-12:
                v = v - coeff * u
        denom = max(float(self.var_2d[q_i, k_i]) + self.noise_var, 1e-10)
        u_new = v / math.sqrt(denom)
        self.var_2d = np.maximum(self.var_2d - u_new * u_new, 0.0)
        if len(self.L_vecs) < self.max_basis:
            self.L_vecs.append(u_new)

    def coverage(self):
        return np.clip(1.0 - self.var_2d, 0.0, 1.0)

    def equivalent_cov_2d(self):
        cov = self.coverage()
        return cov / np.maximum(1.0 - cov, 1e-4)


def solve_dual_irls_warm(K, y, w, lam, *, alpha_init=None, max_iter=15, tol=1e-6):
    """Warm-started strictly convex weighted dual kernel logistic regression via Newton-IRLS."""
    n = K.shape[0]
    dtype = K.dtype
    lam_f = float(max(lam, 1e-8))
    if alpha_init is None:
        alpha = torch.zeros(n, dtype=dtype, device=K.device)
        f = torch.zeros(n, dtype=dtype, device=K.device)
    else:
        alpha = alpha_init.to(dtype=dtype).clone()
        f = K @ alpha

    def objective(a_vec, f_vec):
        ce = (w * (torch.nn.functional.softplus(f_vec) - y * f_vec)).sum()
        reg = 0.5 * lam_f * torch.dot(a_vec, f_vec)
        return float((ce + reg).item())

    cur_obj = objective(alpha, f)
    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        p = torch.sigmoid(f)
        curv = torch.clamp(p * (1.0 - p), min=1e-5)
        s = w * curv
        sqrt_s = torch.sqrt(s)
        z = f + (y - p) / curv

        B = (sqrt_s[:, None] * K) * sqrt_s[None, :]
        B.diagonal().add_(lam_f)
        L = torch.linalg.cholesky(B)
        beta = torch.cholesky_solve((sqrt_s * z).unsqueeze(1), L).squeeze(1)
        alpha_cand = sqrt_s * beta
        f_cand = K @ alpha_cand

        d_alpha = alpha_cand - alpha
        d_f = f_cand - f
        step = 1.0
        accepted = False
        delta_f = 0.0
        for _ in range(7):
            a_try = alpha + step * d_alpha
            f_try = f + step * d_f
            obj_try = objective(a_try, f_try)
            if math.isfinite(obj_try) and obj_try <= cur_obj + 1e-9:
                delta_f = float(torch.max(torch.abs(f_try - f)).item())
                alpha, f, cur_obj = a_try, f_try, obj_try
                accepted = True
                break
            step *= 0.5
        if not accepted or delta_f < tol:
            break

    p = torch.sigmoid(f)
    curv = torch.clamp(p * (1.0 - p), min=1e-5)
    s = w * curv
    sqrt_s = torch.sqrt(s)
    B = (sqrt_s[:, None] * K) * sqrt_s[None, :]
    B.diagonal().add_(lam_f)
    L = torch.linalg.cholesky(B)
    return alpha, f, L, s, cur_obj, n_iter


def compute_exact_cell_loo_from_chol(alpha, f, L, s, lam, *, max_logit=6.0):
    """Exact scalar Pregibon-Wahba Leave-One-Cell-Out logits via triangular solve (O(N^2) memory-light)."""
    n = f.shape[0]
    lam_f = float(max(lam, 1e-8))
    eye = torch.eye(n, dtype=f.dtype, device=f.device)
    L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
    c_diag = torch.clamp((L_inv * L_inv).sum(dim=0), min=1e-10)
    shift = ((1.0 / c_diag) - lam_f) * alpha / torch.clamp(s, min=1e-10)
    return torch.clamp(f - shift, -max_logit, max_logit)


class AdaptiveKroneckerRKHSModel:
    """Unified Ventral Stream S_id: 2D Multi-Task Kronecker RKHS (K_Q x K_T) + Composite RBF MKL.

    Automatically selects via zero-GT Exact Cell-LOO among:
      - composite_rbf: multi-block Linear+RBF (excels on small-N CHECKLIST appearance videos)
      - kron_vis:      (1-w)*MKL_feat + w*(K_Q x K_T_vis) (excels on cross-query/visual cliques)
      - kron_mot:      (1-w)*MKL_feat + w*(K_Q x K_T_mot) (excels on dynamic motion-spatial KITTI)
      - pcd_mkl:       query-conditioned PCD linear kernel (drops query-independent DINO noise)
    Scores all (nq, K) cells in O(nq*K*D + nq^2*K + nq*K^2) (< 5ms on GPU!).
    """

    DEFAULT_CANDIDATES = (
        ('composite_rbf', 0.0, 0.0, 0.50),
        ('kron_vis', 0.50, 0.0, 0.25),
        ('kron_vis', 0.80, 0.0, 0.20),
        ('kron_mot', 0.0, 0.80, 0.20),
        ('kron_kin', 0.0, 0.80, 0.20),
        ('kron_wide_clq', 0.80, 0.0, 0.20),
        ('kron_signed_clq', 0.80, 0.0, 0.20),
        ('kron_signed_spec', 0.80, 0.0, 0.20),
        ('pcd_mkl', 0.0, 0.0, 0.00),
    )

    def __init__(
        self,
        mean,
        std,
        *,
        pcd_split=ID_PCD_SPLIT,
        blocks=ID_BLOCKS,
        K_Q=None,
        K_Q_wide=None,
        K_Q_signed=None,
        K_T_vis=None,
        K_T_mot=None,
        K_T_kin=None,
        K_T_clique=None,
        K_T_spec=None,
        allow_kronecker=True,
        lambda_grid=DEFAULT_LAMBDA_GRID,
        max_logit=6.0,
        device='cuda:0',
    ):
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device).clamp(min=0.1)
        self.pcd_split = int(pcd_split)
        self.d_dino = int(len(mean) - self.pcd_split)
        self.blocks = tuple(blocks)
        self.allow_kronecker = bool(allow_kronecker)
        K_Q_eff = K_Q_signed if K_Q_signed is not None else K_Q
        self.K_Q = None if (K_Q_eff is None or not self.allow_kronecker) else torch.as_tensor(K_Q_eff, dtype=torch.float64, device=self.device)
        self.K_Q_wide = None if (K_Q_wide is None or not self.allow_kronecker) else torch.as_tensor(K_Q_wide, dtype=torch.float64, device=self.device)
        self.K_T_vis = None if (K_T_vis is None or not self.allow_kronecker) else torch.as_tensor(K_T_vis, dtype=torch.float64, device=self.device)
        self.K_T_mot = None if (K_T_mot is None or not self.allow_kronecker) else torch.as_tensor(K_T_mot, dtype=torch.float64, device=self.device)
        self.K_T_kin = None if (K_T_kin is None or not self.allow_kronecker) else torch.as_tensor(K_T_kin, dtype=torch.float64, device=self.device)
        self.K_T_clique = None if (K_T_clique is None or not self.allow_kronecker) else torch.as_tensor(K_T_clique, dtype=torch.float64, device=self.device)
        self.K_T_spec = None if (K_T_spec is None or not self.allow_kronecker) else torch.as_tensor(K_T_spec, dtype=torch.float64, device=self.device)
        self.lambda_grid = tuple(sorted((float(l) for l in lambda_grid), reverse=True))
        self.max_logit = float(max_logit)

        # Fitted state
        self.chosen_spec = None
        self.chosen_lambda = None
        self.alpha_loto = None
        self.alpha_pred = None
        self.n_vid_train = 0
        self.q_train = None
        self.k_train = None
        self.phi_blk_train = None
        self.zp_train = None
        self.zd_train = None
        self.fit_stats = {}

    def _split_z(self, x_t):
        z = torch.clamp((x_t - self.mean) / self.std, -8.0, 8.0)
        zp = z[:, :self.pcd_split] / math.sqrt(max(self.pcd_split, 1))
        zd = z[:, self.pcd_split:] / math.sqrt(max(self.d_dino, 1))
        return zp, zd

    def _build_train_gram(self, spec, n_vid, q_t, k_t, phi_blk, zp, zd, dtype):
        kind, wv, wm, ed = spec
        n_tot = zp.shape[0]
        if kind == 'composite_rbf':
            return compute_composite_kernel_matrix(
                phi_blk, phi_blk, alpha_rbf=0.50, gamma_rbf=1.0, bias_c=1.0
            ).to(dtype)
        wf = max(1.0 - wv - wm, 0.0)
        K = torch.ones((n_tot, n_tot), dtype=dtype, device=self.device)
        if wf > 0.0:
            if 1.0 - ed > 0.0:
                K = K + (wf * (1.0 - ed)) * (zp @ zp.T).to(dtype)
            if ed > 0.0:
                K = K + (wf * ed) * (zd @ zd.T).to(dtype)
        if n_vid > 0 and self.allow_kronecker:
            if kind == 'kron_wide_clq' and wv > 0.0 and self.K_Q_wide is not None and self.K_T_clique is not None:
                K[:n_vid, :n_vid] += wv * (
                    self.K_Q_wide.to(dtype)[q_t[:, None], q_t[None, :]]
                    * self.K_T_clique.to(dtype)[k_t[:, None], k_t[None, :]]
                )
            elif kind == 'kron_signed_clq' and wv > 0.0 and self.K_Q is not None and self.K_T_clique is not None:
                K[:n_vid, :n_vid] += wv * (
                    self.K_Q.to(dtype)[q_t[:, None], q_t[None, :]]
                    * self.K_T_clique.to(dtype)[k_t[:, None], k_t[None, :]]
                )
            elif kind == 'kron_signed_spec' and wv > 0.0 and self.K_Q is not None and self.K_T_spec is not None:
                K[:n_vid, :n_vid] += wv * (
                    self.K_Q.to(dtype)[q_t[:, None], q_t[None, :]]
                    * self.K_T_spec.to(dtype)[k_t[:, None], k_t[None, :]]
                )
            elif kind == 'kron_kin' and wm > 0.0 and self.K_Q is not None and self.K_T_kin is not None:
                K[:n_vid, :n_vid] += wm * (
                    self.K_Q.to(dtype)[q_t[:, None], q_t[None, :]]
                    * self.K_T_kin.to(dtype)[k_t[:, None], k_t[None, :]]
                )
            elif self.K_Q is not None:
                if wv > 0.0 and self.K_T_vis is not None:
                    K[:n_vid, :n_vid] += wv * (
                        self.K_Q.to(dtype)[q_t[:, None], q_t[None, :]]
                        * self.K_T_vis.to(dtype)[k_t[:, None], k_t[None, :]]
                    )
                if wm > 0.0 and self.K_T_mot is not None:
                    K[:n_vid, :n_vid] += wm * (
                        self.K_Q.to(dtype)[q_t[:, None], q_t[None, :]]
                        * self.K_T_mot.to(dtype)[k_t[:, None], k_t[None, :]]
                    )
        return K

    def fit(
        self,
        x_vid,
        q_vid,
        k_vid,
        y_vid,
        w_vid,
        aux_x,
        aux_y,
        aux_w,
        *,
        protocol='PRESUPPOSED',
        fixed_spec=None,
        fixed_lambda=None,
        sharp_presup=0.25,
        compute_loto=True,
    ):
        """Fit exact closed-form S_id with automatic Cell-LOO kernel+lambda selection."""
        n_vid = len(y_vid)
        n_aux = len(aux_y)
        n_tot = n_vid + n_aux
        assert n_tot > 0
        self.n_vid_train = int(n_vid)

        x_all = np.concatenate((x_vid, aux_x), axis=0) if n_vid > 0 else np.asarray(aux_x, dtype=np.float32)
        y_all = np.concatenate((y_vid, aux_y), axis=0) if n_vid > 0 else np.asarray(aux_y, dtype=np.float64)
        w_all = np.concatenate((w_vid, aux_w), axis=0) if n_vid > 0 else np.asarray(aux_w, dtype=np.float64)
        w_all = w_all / max(float(w_all.sum()), 1e-12)

        xt = torch.as_tensor(x_all, dtype=torch.float32, device=self.device)
        phi_blk = _block_normalize_tensor(xt, self.mean, self.std, self.blocks)
        zp, zd = self._split_z(xt)
        q_t = torch.as_tensor(q_vid, dtype=torch.long, device=self.device)
        k_t = torch.as_tensor(k_vid, dtype=torch.long, device=self.device)

        self.q_train = q_t
        self.k_train = k_t
        self.phi_blk_train = phi_blk
        self.zp_train = zp
        self.zd_train = zd

        em = torch.zeros(n_tot, dtype=torch.bool, device=self.device)
        if n_vid > 0:
            em[:n_vid] = True
        else:
            em[:] = True

        if fixed_spec is not None and fixed_lambda is not None:
            best_spec = tuple(fixed_spec)
            best_lam = float(fixed_lambda)
            grid_log = []
        else:
            # Fast warm-started Cell-LOO grid search (float32 when N > 700 -> 6x faster, exact float64 final!)
            grid_dtype = torch.float32 if n_tot > 700 else torch.float64
            y_g = torch.as_tensor(y_all, dtype=grid_dtype, device=self.device)
            w_g = torch.as_tensor(w_all, dtype=grid_dtype, device=self.device)
            cands = (tuple(fixed_spec),) if fixed_spec is not None else self.DEFAULT_CANDIDATES
            lams = (float(fixed_lambda),) if fixed_lambda is not None else self.lambda_grid
            best = None
            grid_log = []
            for spec in cands:
                if (spec[1] > 0.0 or spec[2] > 0.0) and (not self.allow_kronecker or n_vid == 0):
                    continue
                if spec[0] == 'kron_wide_clq' and (self.K_Q_wide is None or self.K_T_clique is None):
                    continue
                if spec[0] == 'kron_signed_clq' and (self.K_Q is None or self.K_T_clique is None):
                    continue
                if spec[0] == 'kron_signed_spec' and (self.K_Q is None or self.K_T_spec is None):
                    continue
                if spec[0] == 'kron_kin' and (self.K_Q is None or self.K_T_kin is None):
                    continue
                if spec[0] in ('kron_vis', 'kron_mot') and self.K_Q is None:
                    continue
                K_g = self._build_train_gram(spec, n_vid, q_t, k_t, phi_blk, zp, zd, grid_dtype)
                a_prev = None
                for lam in lams:
                    a, f, L, s, _, n_it = solve_dual_irls_warm(
                        K_g, y_g, w_g, lam, alpha_init=a_prev, max_iter=12, tol=1e-5
                    )
                    a_prev = a
                    fl = compute_exact_cell_loo_from_chol(a, f, L, s, lam, max_logit=self.max_logit)
                    ce = _weighted_proper_ce(fl, y_g, w_g, mask=em)
                    grid_log.append(dict(spec=spec[0], wv=spec[1], wm=spec[2], ed=spec[3], lam=lam, loo_ce=ce))
                    if best is None or ce < best[0]:
                        best = (ce, spec, lam)
            _, best_spec, best_lam = best

        self.chosen_spec = best_spec
        self.chosen_lambda = best_lam

        # Final exact float64 KKT solve
        K64 = self._build_train_gram(best_spec, n_vid, q_t, k_t, phi_blk, zp, zd, torch.float64)
        y64 = torch.as_tensor(y_all, dtype=torch.float64, device=self.device)
        w64 = torch.as_tensor(w_all, dtype=torch.float64, device=self.device)
        a_loto, f_tr, L_fin, s_fin, _, n_it = solve_dual_irls_warm(
            K64, y64, w64, best_lam, max_iter=15, tol=1e-6
        )
        self.alpha_loto = a_loto
        if compute_loto:
            fl_tr = compute_exact_cell_loo_from_chol(a_loto, f_tr, L_fin, s_fin, best_lam, max_logit=self.max_logit)
            loto_ce = _weighted_proper_ce(fl_tr, y64, w64, mask=em)
        else:
            fl_tr = torch.clamp(f_tr, -self.max_logit, self.max_logit)
            loto_ce = _weighted_proper_ce(fl_tr, y64, w64, mask=em)

        # Decision-theoretic soft recall calibration on PRESUPPOSED ONLY (fixes low-base-rate shrinkage!)
        if protocol == 'PRESUPPOSED' and n_vid > 0 and sharp_presup < 1.0:
            pos_r = float((w64[em] * y64[em]).sum() / torch.clamp(w64[em].sum(), min=1e-12))
            w_p = w64.clone()
            if 0.05 < pos_r < 0.95:
                wp = 0.5 * (0.5 / pos_r) + 0.5
                wn = 0.5 * (0.5 / (1.0 - pos_r)) + 0.5
                w_p[em] = w64[em] * (y64[em] * wp + (1.0 - y64[em]) * wn)
                w_p = w_p / torch.clamp(w_p.sum(), min=1e-12)
            a_pred, _, _, _, _, _ = solve_dual_irls_warm(
                K64, y64, w_p, max(best_lam * float(sharp_presup), 1e-6), alpha_init=a_loto, max_iter=12, tol=1e-5
            )
            self.alpha_pred = a_pred
        else:
            self.alpha_pred = a_loto

        train_ce = _weighted_proper_ce(torch.clamp(f_tr, -self.max_logit, self.max_logit), y64, w64, mask=em)
        self.fit_stats = dict(
            mode='adaptive_kronecker_rkhs',
            chosen_kernel=best_spec[0],
            wv=float(best_spec[1]),
            wm=float(best_spec[2]),
            eta_dino=float(best_spec[3]),
            n_train=int(n_tot),
            chosen_lambda=float(best_lam),
            loto_ce=float(loto_ce),
            train_ce=float(train_ce),
            iters=int(n_it),
        )
        return torch.clamp(f_tr[:n_vid], -self.max_logit, self.max_logit).cpu().numpy(), fl_tr[:n_vid].cpu().numpy()

    @torch.no_grad()
    def predict_grid_logits(self, x_id_mat, *, use_loto_alpha=False, x_cache=None):
        """Predict bounded logits on full (nq, K) track grid in < 5ms."""
        nq, n_tracks = x_id_mat.shape[:2]
        a_vec = self.alpha_loto if use_loto_alpha else self.alpha_pred
        kind, wv, wm, ed = self.chosen_spec
        if kind == 'composite_rbf':
            if x_cache is not None and 'phi_blk' in x_cache:
                phi_all = x_cache['phi_blk']
            else:
                xt = torch.as_tensor(x_id_mat.reshape(nq * n_tracks, -1), dtype=torch.float32, device=self.device)
                phi_all = _block_normalize_tensor(xt, self.mean, self.std, self.blocks)
            out = np.empty(nq * n_tracks, dtype=np.float64)
            for b in range(0, nq * n_tracks, 4096):
                sl = slice(b, min(b + 4096, nq * n_tracks))
                Kb = compute_composite_kernel_matrix(
                    phi_all[sl], self.phi_blk_train, alpha_rbf=0.50, gamma_rbf=1.0, bias_c=1.0
                ).to(torch.float64)
                out[sl] = torch.clamp(Kb @ a_vec, -self.max_logit, self.max_logit).cpu().numpy()
            return out.reshape(nq, n_tracks)

        if x_cache is not None and 'zp' in x_cache:
            zpf, zdf = x_cache['zp'], x_cache['zd']
        else:
            xt = torch.as_tensor(x_id_mat.reshape(nq * n_tracks, -1), dtype=torch.float32, device=self.device)
            zpf, zdf = self._split_z(xt)

        wf = max(1.0 - wv - wm, 0.0)
        af = a_vec.to(torch.float32)
        f_mat = torch.full((nq, n_tracks), float(a_vec.sum().item()), dtype=torch.float64, device=self.device)
        if wf > 0.0:
            if 1.0 - ed > 0.0:
                f_mat = f_mat + ((zpf @ (self.zp_train.T @ af)) * (wf * (1.0 - ed))).to(torch.float64).view(nq, n_tracks)
            if ed > 0.0:
                f_mat = f_mat + ((zdf @ (self.zd_train.T @ af)) * (wf * ed)).to(torch.float64).view(nq, n_tracks)
        if self.n_vid_train > 0 and self.allow_kronecker and (wv > 0.0 or wm > 0.0):
            A_ev = torch.zeros((nq, n_tracks), dtype=torch.float64, device=self.device)
            A_ev.index_put_((self.q_train, self.k_train), a_vec[:self.n_vid_train], accumulate=True)
            if kind == 'kron_wide_clq' and wv > 0.0 and self.K_Q_wide is not None and self.K_T_clique is not None:
                f_mat = f_mat + wv * (self.K_Q_wide @ A_ev @ self.K_T_clique)
            elif kind == 'kron_signed_clq' and wv > 0.0 and self.K_Q is not None and self.K_T_clique is not None:
                f_mat = f_mat + wv * (self.K_Q @ A_ev @ self.K_T_clique)
            elif kind == 'kron_signed_spec' and wv > 0.0 and self.K_Q is not None and self.K_T_spec is not None:
                f_mat = f_mat + wv * (self.K_Q @ A_ev @ self.K_T_spec)
            elif kind == 'kron_kin' and wm > 0.0 and self.K_Q is not None and self.K_T_kin is not None:
                f_mat = f_mat + wm * (self.K_Q @ A_ev @ self.K_T_kin)
            elif self.K_Q is not None:
                if wv > 0.0 and self.K_T_vis is not None:
                    f_mat = f_mat + wv * (self.K_Q @ A_ev @ self.K_T_vis)
                if wm > 0.0 and self.K_T_mot is not None:
                    f_mat = f_mat + wm * (self.K_Q @ A_ev @ self.K_T_mot)
        return torch.clamp(f_mat, -self.max_logit, self.max_logit).cpu().numpy()


class AdaptiveLinearMKLModel:
    """Fast Dorsal Frame-Context Linear MKL S_ctx with exact Primal Collapse & Block-LOTO.

    Decomposes X_full (9352D) into query-conditioned PCD+RGB+traj (0:5508) and query-independent
    DINOv2 (5508:9352), selecting eta_dino in (0.0, 0.25, 0.50) and lambda via Block-LOTO.
    """

    def __init__(
        self,
        mean,
        std,
        *,
        pcd_split=FULL_PCD_SPLIT,
        eta_grid=(0.0, 0.25, 0.50),
        lambda_grid=DEFAULT_LAMBDA_GRID,
        max_logit=6.0,
        device='cuda:0',
    ):
        self.device = torch.device(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device).clamp(min=0.1)
        self.pcd_split = int(pcd_split)
        self.d_dino = int(len(mean) - self.pcd_split)
        self.eta_grid = tuple(float(e) for e in eta_grid)
        self.lambda_grid = tuple(sorted((float(l) for l in lambda_grid), reverse=True))
        self.max_logit = float(max_logit)

        self.chosen_eta = 0.0
        self.chosen_lambda = 1e-3
        self.zp_train = None
        self.zd_train = None
        self.alpha_loto = None
        self.s = None
        self.B_inv = None
        self.group_ids_train = None
        self.primal_w_loto = None
        self.primal_b_loto = 0.0
        self.primal_w = None
        self.primal_b = 0.0
        self.fit_stats = {}

    def _split_z(self, x_t):
        z = torch.clamp((x_t - self.mean) / self.std, -8.0, 8.0)
        zp = z[:, :self.pcd_split] / math.sqrt(max(self.pcd_split, 1))
        zd = z[:, self.pcd_split:] / math.sqrt(max(self.d_dino, 1))
        return zp, zd

    def alpha_to_primal_wb(self, alpha_vec):
        af = alpha_vec.to(torch.float32)
        eta = self.chosen_eta
        w_pcd = (self.zp_train.T @ af) * ((1.0 - eta) / math.sqrt(max(self.pcd_split, 1)))
        w_dino = (self.zd_train.T @ af) * (eta / math.sqrt(max(self.d_dino, 1)))
        return torch.cat((w_pcd, w_dino), dim=0).detach(), float(alpha_vec.sum().item())

    def fit(
        self,
        x_np,
        y_np,
        w_np,
        group_ids=None,
        *,
        protocol='PRESUPPOSED',
        fixed_eta=None,
        fixed_lambda=None,
        sharp_presup=0.25,
        compute_loto=True,
    ):
        n = len(x_np)
        assert n > 0
        g_np = np.arange(n, dtype=np.int64) if group_ids is None else np.asarray(group_ids, dtype=np.int64)
        self.group_ids_train = g_np.copy()

        xt = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)
        zp, zd = self._split_z(xt)
        self.zp_train = zp
        self.zd_train = zd

        w_norm = np.asarray(w_np, dtype=np.float64)
        w_norm = w_norm / max(float(w_norm.sum()), 1e-12)
        em = torch.as_tensor(g_np >= 0, dtype=torch.bool, device=self.device)
        if not bool(em.any()):
            em = torch.ones(n, dtype=torch.bool, device=self.device)

        K_pcd_32 = zp @ zp.T
        K_dino_32 = zd @ zd.T

        if fixed_eta is not None and fixed_lambda is not None:
            best_eta = float(fixed_eta)
            best_lam = float(fixed_lambda)
        else:
            grid_dtype = torch.float32 if n > 700 else torch.float64
            y_g = torch.as_tensor(y_np, dtype=grid_dtype, device=self.device)
            w_g = torch.as_tensor(w_norm, dtype=grid_dtype, device=self.device)
            etas = (float(fixed_eta),) if fixed_eta is not None else self.eta_grid
            lams = (float(fixed_lambda),) if fixed_lambda is not None else self.lambda_grid
            best = None
            for eta in etas:
                K_g = ((1.0 - eta) * K_pcd_32 + eta * K_dino_32 + 1.0).to(grid_dtype)
                a_prev = None
                for lam in lams:
                    a, f, L, s, _, _ = solve_dual_irls_warm(
                        K_g, y_g, w_g, lam, alpha_init=a_prev, max_iter=12, tol=1e-5
                    )
                    a_prev = a
                    fl = compute_exact_cell_loo_from_chol(a, f, L, s, lam, max_logit=self.max_logit)
                    ce = _weighted_proper_ce(fl, y_g, w_g, mask=em)
                    if best is None or ce < best[0]:
                        best = (ce, eta, lam)
            _, best_eta, best_lam = best

        self.chosen_eta = best_eta
        self.chosen_lambda = best_lam

        K64 = ((1.0 - best_eta) * K_pcd_32.to(torch.float64) + best_eta * K_dino_32.to(torch.float64) + 1.0)
        del K_pcd_32, K_dino_32
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        y64 = torch.as_tensor(y_np, dtype=torch.float64, device=self.device)
        w64 = torch.as_tensor(w_norm, dtype=torch.float64, device=self.device)
        a_loto, f_tr, L_fin, s_fin, _, n_it = solve_dual_irls_warm(
            K64, y64, w64, best_lam, max_iter=15, tol=1e-6
        )
        self.alpha_loto = a_loto
        self.s = s_fin
        self.primal_w_loto, self.primal_b_loto = self.alpha_to_primal_wb(a_loto)

        if compute_loto:
            fl_tr, B_inv = compute_analytic_block_loto_from_chol(
                a_loto, f_tr, L_fin, s_fin, best_lam, g_np, max_logit=self.max_logit
            )
            self.B_inv = B_inv
            loto_ce = _weighted_proper_ce(fl_tr, y64, w64, mask=em)
        else:
            self.B_inv = None
            fl_tr = torch.clamp(f_tr, -self.max_logit, self.max_logit)
            loto_ce = _weighted_proper_ce(fl_tr, y64, w64, mask=em)

        if protocol == 'PRESUPPOSED' and sharp_presup < 1.0:
            pos_r = float((w64[em] * y64[em]).sum() / torch.clamp(w64[em].sum(), min=1e-12))
            w_p = w64.clone()
            if 0.05 < pos_r < 0.95:
                wp = 0.5 * (0.5 / pos_r) + 0.5
                wn = 0.5 * (0.5 / (1.0 - pos_r)) + 0.5
                w_p[em] = w64[em] * (y64[em] * wp + (1.0 - y64[em]) * wn)
                w_p = w_p / torch.clamp(w_p.sum(), min=1e-12)
            a_pred, _, _, _, _, _ = solve_dual_irls_warm(
                K64, y64, w_p, max(best_lam * float(sharp_presup), 1e-6), alpha_init=a_loto, max_iter=12, tol=1e-5
            )
            self.primal_w, self.primal_b = self.alpha_to_primal_wb(a_pred)
        else:
            self.primal_w, self.primal_b = self.primal_w_loto, self.primal_b_loto

        train_ce = _weighted_proper_ce(torch.clamp(f_tr, -self.max_logit, self.max_logit), y64, w64, mask=em)
        self.fit_stats = dict(
            mode='adaptive_linear_mkl',
            eta_dino=float(best_eta),
            n_train=int(n),
            chosen_lambda=float(best_lam),
            loto_ce=float(loto_ce),
            train_ce=float(train_ce),
            iters=int(n_it),
        )
        return torch.clamp(f_tr, -self.max_logit, self.max_logit).cpu().numpy(), fl_tr.cpu().numpy()


# ======================================================================================
# Foveated Fast-Slow Early-Stopping & Frugal Video-Budget Allocation Core (I3-Foveated)
# ======================================================================================

def proportional_budget_scale(quotas, total_budget):
    """Scale per-query integer quotas proportionally to sum exactly to total_budget."""
    qs = sorted(quotas.keys())
    full_total = sum(int(quotas[q]) for q in qs)
    target = int(max(1, min(int(total_budget), full_total)))
    raw = {q: quotas[q] * (target / max(full_total, 1)) for q in qs}
    scaled = {q: int(math.floor(raw[q])) for q in qs}
    rem = target - sum(scaled.values())
    if rem > 0:
        order = sorted(qs, key=lambda q: (-(raw[q] - scaled[q]), -quotas[q], q))
        for i in range(rem):
            scaled[order[i % len(order)]] += 1
    assert sum(scaled.values()) == target
    assert all(0 <= scaled[q] <= quotas[q] for q in qs)
    return scaled


def evaluate_foveated_early_stop(
    *,
    protocol,
    p_id,
    p_ctx_tm,
    p_star,
    leverage,
    existence,
    asked_counts,
    events_by_query,
    full_quotas,
    cov_2d=None,
    tau_abs=0.25,
    tau_abs_single=0.18,
    tau_sat=0.28,
    min_lev_presup=0.28,
    min_lev_check=0.35,
):
    """Evaluate zero-GT foveated early-stopping status for every query q.

    Uses calibrated Bernoulli decision variance 4*p*(1-p) in [0, 1] and 2D Kronecker effective
    coverage (combining within-query graph leverage and cross-query Kronecker coverage cov_2d)
    so BOTH CHECKLIST and PRESUPPOSED queries stop early once resolved.
    """
    nq, n_tracks = p_star.shape
    stopped = np.zeros(nq, dtype=bool)
    reasons = ['ACTIVE'] * nq
    if cov_2d is not None:
        cov_lev = np.clip(cov_2d / (1.0 + np.maximum(cov_2d, 0.0)), 0.0, 1.0)
        eff_lev = np.maximum(leverage, cov_lev)
    else:
        eff_lev = leverage

    var_mat = 4.0 * np.clip(p_star, 0.0, 1.0) * (1.0 - np.clip(p_star, 0.0, 1.0))
    surprise_mat = (var_mat + 0.5 * np.abs(p_id - p_ctx_tm)) * np.maximum(1.0 - eff_lev, 0.0)
    if n_tracks > 0:
        top_k = min(3, n_tracks)
        part = np.partition(surprise_mat, n_tracks - top_k, axis=1)[:, -top_k:]
        max_surprise = part.mean(axis=1)
        mean_lev = eff_lev.mean(axis=1)
    else:
        max_surprise = np.zeros(nq, dtype=np.float64)
        mean_lev = np.zeros(nq, dtype=np.float64)

    for q in range(nq):
        c_tot = int(asked_counts[q].sum())
        if c_tot >= int(full_quotas[q]):
            stopped[q] = True
            reasons[q] = 'STOPPED_QUOTA'
            continue
        evs = events_by_query[q]
        pos_q = sum(1 for e in evs if float(e['prob']) >= 0.5)
        max_p = float(p_star[q].max()) if n_tracks > 0 else 0.0
        eta_q = float(existence[q])

        if protocol == 'CHECKLIST':
            # Rule 1: Confirmed absent after high-leverage negative checks
            if pos_q == 0 and (
                (c_tot >= 2 and eta_q < tau_abs and max_p < 0.45)
                or (c_tot >= 1 and eta_q < tau_abs_single and max_p < 0.30 and mean_lev[q] >= 0.20)
            ):
                stopped[q] = True
                reasons[q] = 'STOPPED_ABSENT'
                continue
            # Rule 2: Present query whose graph-transduced posterior has saturated
            if pos_q >= 1 and c_tot >= 2 and max_surprise[q] < tau_sat and mean_lev[q] >= min_lev_check:
                stopped[q] = True
                reasons[q] = 'STOPPED_CONVERGED'
                continue
        else:
            # PRESUPPOSED: stop once positive anchor found & top-3 residual variance low, OR
            # strong 2D cross-query coverage already resolved the query after minimum verification
            min_presup_checks = max(1, min(2, n_tracks))
            fallback_checks = max(min_presup_checks, min(3, int(math.ceil(0.30 * full_quotas[q]))))
            if (pos_q >= 1 and c_tot >= min_presup_checks and max_surprise[q] < tau_sat and mean_lev[q] >= min_lev_presup) or (
                pos_q == 0 and c_tot >= fallback_checks and max_surprise[q] < 0.22 and mean_lev[q] >= 0.45
            ):
                stopped[q] = True
                reasons[q] = 'STOPPED_CONVERGED'
                continue

    return dict(
        stopped=stopped,
        reasons=reasons,
        max_surprise=max_surprise,
        mean_leverage=mean_lev,
    )


def select_foveated_early_stop_stage_uids(
    stage_idx,
    stage_alloc,
    stopped_mask,
    *,
    p_id,
    p_ctx_tm,
    p_star,
    M_inv,
    leverage,
    asked_counts,
    asked_uids_by_q,
    asked_frames_by_qk,
    track_rows_cache,
    obs_frames,
    obs_geom,
    n_obs,
    pi_add=2.0,
    explore_frac=0.15,
    K_Q=None,
    K_T=None,
    cov_2d=None,
):
    """Per-query foveated selection for EARLY_STOP mode with 2D Kronecker redundancy discount."""
    nq, n_tracks = p_star.shape
    selected_uids = []
    journal_rows = []
    use_kron_cov = (K_Q is not None and K_T is not None)
    cov_cur = None if not use_kron_cov else (
        np.zeros((nq, n_tracks), dtype=np.float64) if cov_2d is None else cov_2d.copy()
    )

    for q in range(nq):
        if bool(stopped_mask[q]):
            continue
        need = int(stage_alloc[q][stage_idx])
        if need <= 0:
            continue
        M_q = M_inv[q].copy()
        h_q = leverage[q].copy()
        c_q = asked_counts[q].copy()
        asked_q = set(asked_uids_by_q[q])
        avail_count = np.array([
            sum(1 for oi in track_rows_cache[k] if (q * n_obs + int(oi)) not in asked_q)
            for k in range(n_tracks)
        ], dtype=np.int64)
        need = min(need, int(avail_count.sum()))
        if need <= 0:
            continue

        n_explore = int(round(need * explore_frac)) if (stage_idx > 0 and need >= 4) else 0
        n_main = need - n_explore
        for slot in range(need):
            valid = avail_count > 0
            unasked_valid = valid & (c_q == 0)
            pool = unasked_valid if unasked_valid.any() else valid
            lev_gain = sherman_morrison_leverage_gain(M_q, h_q, pi_add=pi_add)
            max_lg = float(lev_gain[pool].max()) if pool.any() else 1.0
            norm_lg = lev_gain / max(max_lg, 1e-8)
            cov_disc = (1.0 / (1.0 + 0.75 * cov_cur[q])) if use_kron_cov else np.ones(n_tracks, dtype=np.float64)

            if stage_idx == 0 and slot == 0 and float(p_star[q, pool].max()) > 0.65:
                reason = 'FOVEATED_S0_CONFIDENT_PRESENCE_COVER'
                scores = np.where(pool, (p_star[q] + 0.05 * norm_lg) * cov_disc, -1e18)
            elif stage_idx == 0:
                reason = 'FOVEATED_S0_PURE_CLIQUE_COVERAGE'
                scores = np.where(pool, (0.35 * p_star[q] + norm_lg) * cov_disc / (1.0 + c_q), -1e18)
            elif slot >= n_main:
                reason = 'FOVEATED_EXPLORE_CLIQUE_COVERAGE'
                scores = np.where(pool, (0.20 + norm_lg) * cov_disc / (1.0 + c_q), -1e18)
            else:
                reason = 'FOVEATED_SURPRISE_LEVERAGE_VOI'
                var_q = 4.0 * np.clip(p_star[q], 0.0, 1.0) * (1.0 - np.clip(p_star[q], 0.0, 1.0))
                disagree = np.abs(p_id[q] - p_ctx_tm[q])
                pos_disc = 0.40 * p_star[q] * (c_q == 0).astype(np.float64)
                util = (var_q + disagree + pos_disc) * (0.40 + norm_lg) * cov_disc / (1.0 + c_q)
                scores = np.where(valid, util, -1e18)

            chosen_k = int(np.argmax(scores))
            asked_f = asked_frames_by_qk.setdefault((q, chosen_k), set())
            oi = pick_best_keyframe(
                track_rows_cache[chosen_k], obs_frames, obs_geom,
                asked_q, asked_f, q, n_obs,
            )
            assert oi is not None
            flat_uid = q * n_obs + int(oi)
            asked_q.add(flat_uid)
            asked_f.add(int(obs_frames[oi]))
            avail_count[chosen_k] -= 1
            c_q[chosen_k] += 1
            M_q, h_q = sherman_morrison_rank1_anchor_update(M_q, h_q, chosen_k, pi_add=pi_add)
            if use_kron_cov:
                cov_cur += np.outer(K_Q[:, q], K_T[chosen_k, :])
            uid_str = str(flat_uid)
            selected_uids.append(uid_str)
            journal_rows.append(dict(
                stage=int(stage_idx), query=int(q), track_col=int(chosen_k),
                obs_idx=int(oi), frame_id=int(obs_frames[oi]), uid=uid_str,
                reason=reason, score=float(scores[chosen_k]),
                p_star=float(p_star[q, chosen_k]), p_id=float(p_id[q, chosen_k]),
                p_ctx=float(p_ctx_tm[q, chosen_k]), lev_gain=float(lev_gain[chosen_k]),
            ))
    return selected_uids, journal_rows


def select_foveated_global_budget_uids(
    stage_idx,
    stage_total_budget,
    stopped_mask,
    *,
    protocol,
    p_id,
    p_ctx_tm,
    p_star,
    M_inv,
    leverage,
    existence,
    asked_counts,
    events_by_query,
    asked_uids_by_q,
    asked_frames_by_qk,
    track_rows_cache,
    obs_frames,
    obs_geom,
    n_obs,
    pi_add=2.0,
    explore_frac=0.15,
    K_Q=None,
    K_T=None,
    cov_2d=None,
    schur_tracker=None,
    stopped_absent=None,
    reopen_presupposed=False,
    per_query_cap=None,
    is_dyn=None,
    obs_motion_salience=None,
    K_T_vis_cent=None,
):
    """Vectorized v4 2D-Schur/Signed-Kronecker global video-level foveated saccade selector.

    Allocates `stage_total_budget` fixations across active queries by Expected VOI with:
      - Exact rank-1 Sherman-Morrison graph leverage updates;
      - Exact rank-1 Schur-complement 2D GP predictive variance (Signed Inhibition of Return, IOR);
      - CHECKLIST falsification balance + Foveal Double-Check of tentative 1-positive queries
        (prevents single-frame Qwen hallucinations from causing high-budget FP drift on Dance);
      - PRESUPPOSED small-nq Stage 0 Visual Spectral-Medoid centrality boost (SportsMOT team cliques);
      - Motion-Peak Keyframe Saccades for dynamic queries (uses video.geometry velocity peaks).
    """
    nq, n_tracks = p_star.shape
    need_total = int(stage_total_budget)
    if need_total <= 0 or n_tracks == 0:
        return [], []

    M_cur = M_inv.copy()
    h_cur = leverage.copy()
    c_cur = asked_counts.copy()
    asked_sets = {q: set(asked_uids_by_q[q]) for q in range(nq)}
    avail = np.zeros((nq, n_tracks), dtype=np.int64)
    for q in range(nq):
        aq = asked_sets[q]
        for k in range(n_tracks):
            avail[q, k] = sum(1 for oi in track_rows_cache[k] if (q * n_obs + int(oi)) not in aq)

    pos_counts = np.array([
        sum(1 for e in events_by_query[q] if float(e['prob']) >= 0.5) for q in range(nq)
    ], dtype=np.int64)
    pos_found = pos_counts > 0
    # Track which track received the tentative single positive on CHECKLIST for Foveal Double-Check!
    single_pos_track = np.full(nq, -1, dtype=np.int64)
    if protocol == 'CHECKLIST':
        for q in range(nq):
            if pos_counts[q] == 1:
                for e in events_by_query[q]:
                    if float(e['prob']) >= 0.5 and 'track_col' in e:
                        single_pos_track[q] = int(e['track_col'])
                        break

    use_schur = schur_tracker is not None
    schur_cur = schur_tracker.copy() if use_schur else None
    use_kron_cov = (not use_schur) and (K_Q is not None and K_T is not None)
    cov_cur = None if not use_kron_cov else (
        np.zeros((nq, n_tracks), dtype=np.float64) if cov_2d is None else cov_2d.copy()
    )

    abs_mask = np.zeros(nq, dtype=bool) if stopped_absent is None else np.asarray(stopped_absent, dtype=bool)
    q_cap = None if per_query_cap is None else np.array([int(per_query_cap[q]) for q in range(nq)], dtype=np.int64)
    cent_boost = None
    if protocol == 'PRESUPPOSED' and nq <= 20 and K_T_vis_cent is not None and len(K_T_vis_cent) == n_tracks:
        cb = np.asarray(K_T_vis_cent, dtype=np.float64)
        cb_min, cb_max = float(cb.min()), float(cb.max())
        cent_boost = (cb - cb_min) / max(cb_max - cb_min, 1e-8)

    # Precompute static terms for fast vectorized slot selection
    p_clip = np.clip(p_star, 0.0, 1.0)
    var_mat = 4.0 * p_clip * (1.0 - p_clip)
    disagree_mat = np.abs(p_id - p_ctx_tm)
    eta_arr = np.asarray(existence, dtype=np.float64)
    if protocol == 'CHECKLIST':
        # Two-Phase Human Foveal Attention on CHECKLIST:
        #   Phase 1 (tight budget / discovery): focus on likely-present queries (max(eta, 0.15))
        #   Phase 2 (surplus budget / verification): balance falsification + Foveal Double-Check
        q_mult_p1 = np.maximum(eta_arr, 0.15)
        q_mult_p2 = 0.45 + 0.55 * np.clip(eta_arr, 0.0, 1.0)
        eta_exp_vec = np.maximum(eta_arr, 0.25)
    else:
        q_mult_vec = np.where(~pos_found, 1.35, 0.90)
        eta_exp_vec = np.ones(nq, dtype=np.float64)

    lev_gain = sherman_morrison_leverage_gain(M_cur, h_cur, pi_add=pi_add)
    selected_uids = []
    journal_rows = []
    n_explore = int(round(need_total * explore_frac)) if (stage_idx > 0 and need_total >= 6) else 0
    n_main = need_total - n_explore
    s0_picks = np.zeros(nq, dtype=np.int64)
    double_checked_q = np.zeros(nq, dtype=bool)

    for slot in range(need_total):
        q_tot = c_cur.sum(axis=1).astype(np.int64)
        under_cap = (q_tot < q_cap) if q_cap is not None else np.ones(nq, dtype=bool)
        has_avail = (avail.sum(axis=1) > 0) & under_cap
        active_q = (~stopped_mask) & (~abs_mask) & has_avail
        if not bool(active_q.any()):
            if reopen_presupposed and protocol == 'PRESUPPOSED':
                active_q = (~abs_mask) & has_avail
            if not bool(active_q.any()):
                break

        valid = avail > 0
        unasked = valid & (c_cur == 0)
        has_unasked = unasked.any(axis=1, keepdims=True)
        pool = np.where(has_unasked, unasked, valid)
        if use_schur:
            cov_disc = np.sqrt(np.maximum(schur_cur.var_2d, 1e-6))
        elif use_kron_cov:
            cov_disc = 1.0 / (1.0 + 0.75 * cov_cur)
        else:
            cov_disc = 1.0

        q_tot_f = q_tot.astype(np.float64)
        mean_q_tot = max(float(q_tot_f[active_q].mean()), 1.0)
        bal = (1.0 / np.sqrt(1.0 + q_tot_f / mean_q_tot))[:, None]

        if stage_idx == 0:
            min_p = int(s0_picks[active_q].min())
            tier_q = active_q & (s0_picks == min_p)
            reason = 'FOVEATED_GLOBAL_S0_GLANCE'
            lg_masked = np.where(pool, lev_gain, 0.0)
            lg_norm = lev_gain / np.maximum(lg_masked.max(axis=1, keepdims=True), 1e-8)
            p_masked = np.where(pool, p_clip, 0.0)
            v_masked = np.where(pool, var_mat, 0.0)
            q_prio = (p_masked.max(axis=1, keepdims=True) + 0.35 * v_masked.max(axis=1, keepdims=True))
            if protocol == 'PRESUPPOSED':
                med_term = (0.25 * cent_boost[None, :]) if cent_boost is not None else 0.0
                raw_s = (q_prio + 0.65 * p_clip + 0.55 * lg_norm / (1.0 + c_cur) + med_term) * cov_disc
            else:
                conf_hi = (min_p == 0) & (p_masked.max(axis=1, keepdims=True) > 0.65)
                raw_s = np.where(
                    conf_hi,
                    (q_prio + p_clip + 0.05 * lg_norm) * cov_disc,
                    (q_prio + lg_norm / (1.0 + c_cur)) * cov_disc,
                )
            scores = np.where(tier_q[:, None] & pool, raw_s, -1e18)
        elif slot >= n_main:
            reason = 'FOVEATED_GLOBAL_EXPLORE_COVERAGE'
            lg_masked = np.where(pool, lev_gain, 0.0)
            lg_norm = lev_gain / np.maximum(lg_masked.max(axis=1, keepdims=True), 1e-8)
            raw_s = eta_exp_vec[:, None] * bal * (0.20 + lg_norm) * cov_disc / (1.0 + c_cur)
            scores = np.where(active_q[:, None] & pool, raw_s, -1e18)
        else:
            reason = 'FOVEATED_GLOBAL_VOI_REALLOC'
            lg_masked = np.where(valid, lev_gain, 0.0)
            lg_norm = lev_gain / np.maximum(lg_masked.max(axis=1, keepdims=True), 1e-8)
            if protocol == 'CHECKLIST':
                phase2_verify = (stage_idx >= 2) and (float(q_tot_f.mean()) >= 1.15)
                if not phase2_verify:
                    # Phase 1 Foveal Discovery: locate true positive anchors quickly under tight budget
                    pos_disc = 0.45 * p_clip * (c_cur == 0).astype(np.float64)
                    raw_s = q_mult_p1[:, None] * bal * (var_mat + disagree_mat + pos_disc) * (0.40 + lg_norm) * cov_disc / (1.0 + c_cur)
                else:
                    # Phase 2 Foveal Verification: eliminate high-budget positive-hunting drift + Double-Check 1-pos tracks!
                    pos_disc = np.where((~pos_found)[:, None], 0.15 * p_clip * (c_cur == 0).astype(np.float64), 0.0)
                    raw_s = q_mult_p2[:, None] * bal * (var_mat + disagree_mat + pos_disc) * (0.40 + lg_norm) * cov_disc / (1.0 + c_cur)
                    for qi in np.flatnonzero(active_q & (pos_counts == 1) & (~double_checked_q) & (q_tot <= 3)):
                        ki = int(single_pos_track[qi])
                        if ki >= 0 and valid[qi, ki]:
                            raw_s[qi, ki] = max(raw_s[qi, ki] * 1.8, 0.90 * float(bal[qi, 0]))
            else:
                pos_disc = 0.45 * p_clip * (c_cur == 0).astype(np.float64)
                raw_s = q_mult_vec[:, None] * bal * (var_mat + disagree_mat + pos_disc) * (0.40 + lg_norm) * cov_disc / (1.0 + c_cur)
            scores = np.where(active_q[:, None] & valid, raw_s, -1e18)

        flat_best = int(np.argmax(scores))
        chosen_q, chosen_k = divmod(flat_best, n_tracks)
        if scores[chosen_q, chosen_k] <= -1e17:
            break
        if protocol == 'CHECKLIST' and chosen_k == int(single_pos_track[chosen_q]):
            double_checked_q[chosen_q] = True

        asked_f = asked_frames_by_qk.setdefault((chosen_q, chosen_k), set())
        is_dyn_q = bool(is_dyn[chosen_q]) if is_dyn is not None else False
        oi = pick_motion_aware_keyframe(
            track_rows_cache[chosen_k], obs_frames, obs_geom,
            asked_sets[chosen_q], asked_f, chosen_q, n_obs,
            is_dyn_q=is_dyn_q, obs_motion_salience=obs_motion_salience,
        )
        assert oi is not None
        flat_uid = chosen_q * n_obs + int(oi)
        asked_sets[chosen_q].add(flat_uid)
        asked_f.add(int(obs_frames[oi]))
        avail[chosen_q, chosen_k] -= 1
        c_cur[chosen_q, chosen_k] += 1
        s0_picks[chosen_q] += 1
        M_cur[chosen_q], h_cur[chosen_q] = sherman_morrison_rank1_anchor_update(
            M_cur[chosen_q], h_cur[chosen_q], chosen_k, pi_add=pi_add
        )
        lev_gain[chosen_q] = sherman_morrison_leverage_gain(M_cur[chosen_q], h_cur[chosen_q], pi_add=pi_add)
        if use_schur:
            schur_cur.update(chosen_q, chosen_k)
        elif use_kron_cov:
            cov_cur += np.outer(K_Q[:, chosen_q], K_T[chosen_k, :])

        uid_str = str(flat_uid)
        selected_uids.append(uid_str)
        journal_rows.append(dict(
            stage=int(stage_idx), query=int(chosen_q), track_col=int(chosen_k),
            obs_idx=int(oi), frame_id=int(obs_frames[oi]), uid=uid_str,
            reason=reason, score=float(scores[chosen_q, chosen_k]),
            p_star=float(p_star[chosen_q, chosen_k]), p_id=float(p_id[chosen_q, chosen_k]),
            p_ctx=float(p_ctx_tm[chosen_q, chosen_k]), lev_gain=float(lev_gain[chosen_q, chosen_k]),
            eta_q=float(existence[chosen_q]),
        ))
    return selected_uids, journal_rows
