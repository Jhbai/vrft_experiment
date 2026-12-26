"""Closed-loop Instrumental-Variable Virtual Reference Feedback Tuning (IV-VRFT)
with Persistent Excitation (PE) segment detection, hard box constraints on
(Kp, Ki, Kd, Output High Limit), Integral ON/OFF switch (D always enabled),
and a directly importable `vrft_tune(y, u, bounds, ...)` API.

Uses numpy for vectorized PE scanning and exact 3D box-constrained QP solving.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import itertools
import math
from typing import Any

import numpy as np


DEFAULT_BOUNDS: list[list[float]] = [
    [0.0, 20.0],    # [kp_low, kp_high]
    [0.0, 5.0],     # [ki_low, ki_high]
    [0.0, 10.0],    # [kd_low, kd_high]
    [100.0, 35.0],  # [HighLimit_high, HighLimit_low]
]


@dataclass
class VRFTResult:
    """Optimized PID/PD parameters, Output High Limit, bounds, and diagnostics."""

    kp: float
    ki: float
    kd: float
    output_high_limit: float
    output_low_limit: float
    deriv_filter_alpha: float
    tau_m: float
    estimated_delay_steps: int
    estimated_delay_sec: float
    estimated_tau_sec: float
    estimated_dc_gain: float
    vrft_fit_r2: float
    u_ss_max: float
    target_max_sp: float
    used_iv: bool
    allow_integral: bool = True
    bounds_applied: list[list[float]] = field(default_factory=list)
    excitation: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_bounds(
    bounds: Sequence[Sequence[float]] | None,
) -> tuple[list[tuple[float, float]], list[list[float]]]:
    """Validate and normalize 4-row bounds schema.

    Accepted schema:
        bounds = [
            [kp_low, kp_limit],
            [ki_low, ki_limit],
            [kd_low, kd_limit],
            [HighLimit_high, HighLimit_low],  # order-agnostic
        ]

    Returns:
        norm_pairs: list of 4 (low, high) float tuples with low <= high.
        raw_echo: normalized list[list[float]] for diagnostics/serialization.
    """
    raw = DEFAULT_BOUNDS if bounds is None else bounds
    if len(raw) != 4:
        raise ValueError(
            "bounds must have 4 pairs: "
            "[[kp_low, kp_high], [ki_low, ki_high], [kd_low, kd_high], [HighLimit_high, HighLimit_low]]."
        )

    norm_pairs: list[tuple[float, float]] = []
    for idx, pair in enumerate(raw):
        if len(pair) != 2:
            raise ValueError(f"bounds[{idx}] must contain exactly 2 numbers.")
        a, b = float(pair[0]), float(pair[1])
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"bounds[{idx}] contains non-finite value: {pair}")
        lo, hi = (a, b) if a <= b else (b, a)
        norm_pairs.append((lo, hi))

    echo = [[round(lo, 6), round(hi, 6)] for lo, hi in norm_pairs]
    return norm_pairs, echo


def find_excited_segment(
    u: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    dt: float,
    r: np.ndarray | Sequence[float] | None = None,
    min_window_samples: int = 80,
    max_window_samples: int | None = None,
) -> dict[str, Any]:
    """Locate the most persistently exciting closed-loop segment using O(N) prefix sums.

    Trims quiet steady-state lead-in/tail/idle periods while preserving the richest
    multi-step excitation block (e.g., from an 8-hour plant historian log).
    """
    u_arr = np.asarray(u, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    n = int(len(y_arr))
    dt = max(float(dt), 1e-4)

    if len(u_arr) != n or n == 0:
        raise ValueError("u and y must be non-empty 1D arrays of equal length.")

    min_w = max(30, min(int(min_window_samples), n))
    if max_window_samples is None:
        max_w = min(n, max(600, int(round(5400.0 / dt))))
    else:
        max_w = min(n, max(min_w, int(max_window_samples)))

    # Robust measurement noise variance estimate via MAD of first differences
    if n >= 3:
        dy_diff = np.diff(y_arr)
        med_dy = float(np.median(dy_diff))
        mad_dy = float(np.median(np.abs(dy_diff - med_dy)))
        sigma_y = mad_dy / (math.sqrt(2.0) * 0.67448975)
        noise_var_y = max(sigma_y * sigma_y, 1e-6)
    else:
        noise_var_y = 1e-6

    du = np.zeros(n, dtype=float)
    if n > 1:
        du[1:] = np.diff(u_arr)
    du2 = du * du
    total_du2 = float(np.sum(du2))

    global_u_std = float(np.std(u_arr))
    move_thr = max(1e-4, 0.02 * global_u_std)
    act = (np.abs(du) > move_thr).astype(float)

    # Include setpoint move activity as mild tie-breaker if r is available
    if r is not None:
        r_arr = np.asarray(r, dtype=float).ravel()
        if len(r_arr) == n and n > 1:
            dr = np.zeros(n, dtype=float)
            dr[1:] = np.diff(r_arr)
            r_std = float(np.std(r_arr))
            r_thr = max(1e-4, 0.02 * r_std)
            act = np.maximum(act, (np.abs(dr) > r_thr).astype(float))

    # O(N) prefix sums (index i stores sum over [0, i))
    p_u = np.concatenate(([0.0], np.cumsum(u_arr)))
    p_u2 = np.concatenate(([0.0], np.cumsum(u_arr * u_arr)))
    p_y = np.concatenate(([0.0], np.cumsum(y_arr)))
    p_y2 = np.concatenate(([0.0], np.cumsum(y_arr * y_arr)))
    p_du2 = np.concatenate(([0.0], np.cumsum(du2)))
    p_act = np.concatenate(([0.0], np.cumsum(act)))

    # Candidate window lengths (multi-scale spanning [min_w, max_w])
    if n <= min_w:
        win_sizes = [n]
    else:
        raw_sizes = np.geomspace(min_w, max_w, num=20)
        win_sizes = sorted(
            {int(round(w)) for w in raw_sizes if min_w <= int(round(w)) <= max_w}
            | {min_w, max_w}
        )
        if n <= max_w:
            win_sizes.append(n)
            win_sizes = sorted(set(win_sizes))

    stride = max(4, min_w // 12)
    best_score = -1.0
    best_s = 0
    best_e = n
    best_stats = (global_u_std, float(np.std(y_arr)), 0.0, 0.0)

    for w in win_sizes:
        starts = np.arange(0, n - w + 1, stride, dtype=int)
        if len(starts) == 0 or starts[-1] != n - w:
            starts = np.append(starts, n - w)
        ends = starts + w

        sum_u = p_u[ends] - p_u[starts]
        sum_u2 = p_u2[ends] - p_u2[starts]
        var_u = np.maximum(sum_u2 / w - (sum_u / w) ** 2, 0.0)

        sum_y = p_y[ends] - p_y[starts]
        sum_y2 = p_y2[ends] - p_y2[starts]
        var_y = np.maximum(sum_y2 / w - (sum_y / w) ** 2, 0.0)

        sum_du2_w = p_du2[ends] - p_du2[starts]
        rms_du = np.sqrt(np.maximum(sum_du2_w / w, 0.0))
        active_ratio = (p_act[ends] - p_act[starts]) / w
        snr_y = var_y / noise_var_y

        energy_cov = (
            sum_du2_w / total_du2 if total_du2 > 1e-12 else np.full_like(sum_du2_w, 1.0)
        )
        density = (
            np.log1p(snr_y)
            * np.sqrt(np.sqrt(var_u) * rms_du)
            * (0.2 + 0.8 * active_ratio)
        )
        scores = density * np.power(np.maximum(energy_cov, 0.0), 0.35)

        idx = int(np.argmax(scores))
        sc = float(scores[idx])
        if sc > best_score:
            best_score = sc
            best_s = int(starts[idx])
            best_e = int(ends[idx])
            best_stats = (
                float(math.sqrt(var_u[idx])),
                float(math.sqrt(var_y[idx])),
                float(snr_y[idx]),
                float(active_ratio[idx]),
            )

    u_std, y_std, snr_y, act_ratio = best_stats
    is_sufficient = bool(snr_y >= 3.0 and u_std > 1e-3 and act_ratio >= 0.05)
    warning: str | None = None
    if not is_sufficient:
        warning = (
            f"Excitation may be weak (SNR={snr_y:.1f}, u_std={u_std:.3f}, "
            f"active={act_ratio * 100:.1f}%); results may be noisy."
        )

    return {
        "enabled": True,
        "selected_start": best_s,
        "selected_end": best_e,
        "selected_samples": best_e - best_s,
        "total_samples": n,
        "start_time": round(best_s * dt, 3),
        "end_time": round((best_e - 1) * dt, 3),
        "excitation_score": round(max(best_score, 0.0), 4),
        "u_std": round(u_std, 4),
        "y_std": round(y_std, 4),
        "snr_y": round(snr_y, 2),
        "active_ratio": round(act_ratio, 4),
        "is_sufficient": is_sufficient,
        "warning": warning,
    }


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve small A x = b via numpy with safe fallback."""
    a = np.asarray(matrix, dtype=float)
    b = np.asarray(rhs, dtype=float)
    try:
        sol = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular matrix in linear solver.") from exc
    if not np.all(np.isfinite(sol)):
        raise ValueError("Non-finite solution in linear solver.")
    return sol.tolist()


def _percentile(values: list[float] | np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, 100.0 * min(max(q, 0.0), 1.0)))


def _estimate_delay_and_arx(
    u: list[float], y: list[float], dt: float
) -> tuple[int, float, float, float]:
    """Estimate integer input-output delay, time constant, and DC gain.

    Uses variable-projection Output-Error (OE) identification exploiting the
    commutativity of the first-order filter and integer transport delay:
        f_a[k] = a * f_a[k - 1] + u[k]
        y[k]   = b * f_a[k - d] + c + noise
    """
    u_arr = np.asarray(u, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = int(len(y_arr))
    max_d = min(25, max(2, n // 8))
    common_start = max_d
    count = n - common_start
    if count < 20:
        return 4, 10.0, 1.0, 0.0

    y_slice = y_arr[common_start:]
    y_centered = y_slice - float(np.mean(y_slice))
    y_var = float(np.dot(y_centered, y_centered))
    if y_var <= 1e-12:
        return 4, 10.0, 1.0, 0.0

    def _filter_u(a: float) -> np.ndarray:
        f_prev = 0.0 if abs(float(y_arr[0])) < 2.0 else (float(u_arr[0]) / max(1.0 - a, 1e-4))
        f_a = np.empty(n, dtype=float)
        for k in range(n):
            f_prev = a * f_prev + float(u_arr[k])
            f_a[k] = f_prev
        return f_a

    def _eval_tau_for_delay(tau_cand: float, d: int) -> tuple[float, float, float]:
        a = math.exp(-dt / max(tau_cand, 1e-6))
        f_a = _filter_u(a)
        f_slice = f_a[common_start - d : n - d]
        df = f_slice - float(np.mean(f_slice))
        f_var = float(np.dot(df, df))
        cov = float(np.dot(df, y_centered))
        if f_var <= 1e-12 or cov <= 0.0:
            return float("inf"), a, 0.0
        b_hat = cov / f_var
        sse = max(0.0, y_var - (cov * cov) / f_var)
        return sse / float(count), a, b_hat

    # Coarse log-spaced grid over tau scaled smoothly for dt (handles 0.5s & 5s)
    best: tuple[float, int, float, float, float] | None = None
    n_grid = 30
    tau_lo_grid = max(2.0, 1.5 * dt)
    tau_hi_grid = max(28.0, 40.0 * dt)
    for tau in np.geomspace(tau_lo_grid, tau_hi_grid, num=n_grid):
        tau_f = float(tau)
        a = math.exp(-dt / max(tau_f, 1e-6))
        f_a = _filter_u(a)
        for d in range(1, max_d + 1):
            f_slice = f_a[common_start - d : n - d]
            df = f_slice - float(np.mean(f_slice))
            f_var = float(np.dot(df, df))
            cov = float(np.dot(df, y_centered))
            if f_var <= 1e-12 or cov <= 0.0:
                continue
            b_hat = cov / f_var
            sse = max(0.0, y_var - (cov * cov) / f_var)
            mse = sse / float(count)
            if best is None or mse < best[0]:
                best = (mse, d, a, b_hat, tau_f)

    if best is None:
        return 4, 10.0, 1.0, 0.0

    best_mse, d_hat, a_hat, b_hat, tau_best = best

    # 8 iterations of golden-section refinement on tau across neighbor delays
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    neighbor_delays = sorted(
        {d for d in (d_hat - 1, d_hat, d_hat + 1) if 1 <= d <= max_d}
    )
    refined_best = (best_mse, d_hat, a_hat, b_hat, tau_best)

    for d_cand in neighbor_delays:
        lo = max(dt, tau_best / 1.3)
        hi = max(lo + dt, min(max(60.0, 60.0 * dt), tau_best * 1.3))
        x1 = hi - inv_phi * (hi - lo)
        x2 = lo + inv_phi * (hi - lo)
        m1, a1, b1 = _eval_tau_for_delay(x1, d_cand)
        m2, a2, b2 = _eval_tau_for_delay(x2, d_cand)
        cand_best = (m1, d_cand, a1, b1, x1) if m1 < m2 else (m2, d_cand, a2, b2, x2)

        for _ in range(8):
            if m1 < m2:
                if m1 < cand_best[0]:
                    cand_best = (m1, d_cand, a1, b1, x1)
                hi = x2
                x2, m2, a2, b2 = x1, m1, a1, b1
                x1 = hi - inv_phi * (hi - lo)
                m1, a1, b1 = _eval_tau_for_delay(x1, d_cand)
            else:
                if m2 < cand_best[0]:
                    cand_best = (m2, d_cand, a2, b2, x2)
                lo = x1
                x1, m1, a1, b1 = x2, m2, a2, b2
                x2 = lo + inv_phi * (hi - lo)
                m2, a2, b2 = _eval_tau_for_delay(x2, d_cand)

        if cand_best[0] < refined_best[0]:
            refined_best = cand_best

    best_mse, d_hat, a_hat, b_hat, tau_best = refined_best

    a_safe = min(max(a_hat, 0.05), 0.998)
    tau_est = min(max(tau_best, dt), 500.0)
    k_oe = b_hat / (1.0 - a_safe) if (1.0 - a_safe) > 1e-4 else 1.0
    k_oe = min(max(k_oe, 0.05), 50.0)
    return int(d_hat), float(tau_est), float(k_oe), float(best_mse)


def _apply_M(x: list[float], d_hat: int, alpha: float) -> list[float]:
    """Causal reference model filter M(z) = (1 - alpha) z^-d / (1 - alpha z^-1)."""
    n = len(x)
    out = [0.0] * n
    if n == 0:
        return out
    one_m_a = 1.0 - alpha
    x0 = x[0]
    m_prev = x0
    for k in range(n):
        idx = k - d_hat
        xd = x[idx] if idx >= 0 else x0
        m_cur = alpha * m_prev + one_m_a * xd
        out[k] = m_cur
        m_prev = m_cur
    return out


def _apply_1_minus_M(x: list[float], d_hat: int, alpha: float) -> list[float]:
    m = _apply_M(x, d_hat, alpha)
    return [xk - mk for xk, mk in zip(x, m)]


def _apply_Qd(x: list[float], d_hat: int, alpha: float) -> list[float]:
    """Exact factorized causal filter Qd(z) = (1 - M(z)) / (1 - z^-1)."""
    n = len(x)
    out = [0.0] * n
    if n == 0:
        return out
    one_m_a = 1.0 - alpha
    x0 = x[0]
    q_prev = 0.0
    for k in range(n):
        acc = x[k]
        if d_hat > 1:
            delay_sum = 0.0
            for j in range(1, d_hat):
                idx = k - j
                delay_sum += x[idx] if idx >= 0 else x0
            acc += one_m_a * delay_sum
        q_cur = alpha * q_prev + acc
        out[k] = q_cur
        q_prev = q_cur
    return out


def _apply_D_basis(x: list[float], dt: float, gamma: float) -> list[float]:
    """Filtered backward-Euler derivative basis matched to PIDController."""
    n = len(x)
    out = [0.0] * n
    if n == 0:
        return out
    v_prev = 0.0
    one_m_g = 1.0 - gamma
    for k in range(1, n):
        raw_d = (x[k] - x[k - 1]) / dt
        v_cur = gamma * v_prev + one_m_g * raw_d
        out[k] = v_cur
        v_prev = v_cur
    return out


def _build_vrft_regressors(
    u: list[float],
    y: list[float],
    dt: float,
    d_hat: int,
    alpha: float,
    gamma: float,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Build filtered VRFT target u_L and PID regressors [phi_P, phi_I, phi_D]."""
    u_1m = _apply_1_minus_M(u, d_hat, alpha)
    u_L = _apply_M(u_1m, d_hat, alpha)

    w = _apply_1_minus_M(y, d_hat, alpha)
    e_L = _apply_1_minus_M(w, d_hat, alpha)

    phi_P = e_L
    phi_I = [dt * val for val in _apply_Qd(w, d_hat, alpha)]
    phi_D = _apply_D_basis(e_L, dt, gamma)
    return u_L, phi_P, phi_I, phi_D


def _build_iv_signal(
    r: list[float], y: list[float], dt: float, d_hat: int
) -> list[float] | None:
    """Predict noise-free plant output y_hat purely from setpoint r."""
    n = len(y)
    if len(r) != n or n < 30:
        return None
    r_arr = np.asarray(r, dtype=float)
    if float(np.var(r_arr)) < 1e-4:
        return None

    tau_grid = [
        1.0 * dt,
        2.5 * dt,
        6.0 * dt,
        15.0 * dt,
        35.0 * dt,
        80.0 * dt,
    ]
    m = 1 + len(tau_grid)
    feat_cols: list[np.ndarray] = [np.ones(n, dtype=float)]
    r0 = float(r_arr[0])

    for tj in tau_grid:
        a_j = math.exp(-dt / max(tj, 1e-6))
        one_m_aj = 1.0 - a_j
        col = np.empty(n, dtype=float)
        prev = r0
        for k in range(n):
            idx = k - d_hat
            rk = float(r_arr[idx]) if idx >= 0 else r0
            prev = a_j * prev + one_m_aj * rk
            col[k] = prev
        feat_cols.append(col)

    x_mat = np.column_stack(feat_cols)
    y_vec = np.asarray(y, dtype=float)
    xtx = x_mat.T @ x_mat + 1e-2 * np.eye(m)
    xty = x_mat.T @ y_vec
    try:
        weights = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return None

    y_hat = x_mat @ weights
    if not np.all(np.isfinite(y_hat)):
        return None
    return y_hat.tolist()


def _eval_residual_sse(
    phi_cols: list[list[float]],
    u_L: list[float],
    start: int,
    theta: list[float] | tuple[float, float, float],
) -> float:
    p_mat = np.column_stack(
        [phi_cols[0][start:], phi_cols[1][start:], phi_cols[2][start:]]
    )
    u_vec = np.asarray(u_L[start:], dtype=float)
    err = u_vec - p_mat @ np.asarray(theta, dtype=float)
    return float(np.dot(err, err))


def _solve_box_constrained_pid(
    phi_cols: list[list[float]],
    zeta_cols: list[list[float]],
    u_L: list[float],
    start: int,
    pid_bounds: list[tuple[float, float]],
    used_iv: bool,
    allow_integral: bool,
    d_hat: int,
    dt: float,
    apply_dead_time_d_cap: bool,
) -> tuple[float, float, float, list[str]]:
    """Exact 3D active-set box-constrained Optimal-IV / OLS QP solver."""
    notes: list[str] = []

    p_mat = np.column_stack(
        [phi_cols[0][start:], phi_cols[1][start:], phi_cols[2][start:]]
    )
    z_mat = np.column_stack(
        [zeta_cols[0][start:], zeta_cols[1][start:], zeta_cols[2][start:]]
    )
    u_vec = np.asarray(u_L[start:], dtype=float)

    lo = np.array([pid_bounds[0][0], pid_bounds[1][0], pid_bounds[2][0]], dtype=float)
    hi = np.array([pid_bounds[0][1], pid_bounds[1][1], pid_bounds[2][1]], dtype=float)

    if not allow_integral:
        lo[1] = 0.0
        hi[1] = 0.0
        notes.append("Integral term (I) disabled; solving PD controller (Ki = 0).")

    # Build symmetric positive-definite 3x3 QP: min 0.5 theta^T H theta - g^T theta
    if used_iv:
        m_mat = z_mat.T @ p_mat
        b_vec = z_mat.T @ u_vec
        ztz = z_mat.T @ z_mat
        w_scale = max(float(np.trace(ztz)) / 3.0, 1.0)
        w_mat = ztz + (1e-8 * w_scale) * np.eye(3)
        try:
            w_inv_m = np.linalg.solve(w_mat, m_mat)
            w_inv_b = np.linalg.solve(w_mat, b_vec)
            h0 = m_mat.T @ w_inv_m
            g = m_mat.T @ w_inv_b
        except np.linalg.LinAlgError:
            h0 = p_mat.T @ p_mat
            g = p_mat.T @ u_vec
            notes.append("IV weighting matrix ill-conditioned; used OLS QP.")
    else:
        h0 = p_mat.T @ p_mat
        g = p_mat.T @ u_vec

    h_scale = max(float(np.trace(h0)) / 3.0, 1.0)
    h_mat = 0.5 * (h0 + h0.T) + (1e-8 * h_scale) * np.eye(3)

    # Gentle derivative noise-sensitivity damping when using unconstrained default bounds
    # so D stays enabled without blowing up on high-frequency measurement noise.
    if apply_dead_time_d_cap:
        h_mat[2, 2] += 0.25 * max(float(h_mat[0, 0]), h_scale)

    def _qp_obj(th: np.ndarray) -> float:
        return float(0.5 * (th @ (h_mat @ th)) - np.dot(g, th))

    # Enumerate all active-set faces of the 3D box (<= 27 combinations)
    axis_choices: list[list[str]] = []
    for i in range(3):
        if abs(hi[i] - lo[i]) <= 1e-12:
            axis_choices.append(["FIX_LO"])
        else:
            axis_choices.append(["FREE", "FIX_LO", "FIX_HI"])

    best_theta: np.ndarray | None = None
    best_obj = float("inf")

    for combo in itertools.product(*axis_choices):
        theta = np.empty(3, dtype=float)
        free_idx: list[int] = []
        fixed_idx: list[int] = []
        for i, state in enumerate(combo):
            if state == "FREE":
                free_idx.append(i)
            elif state == "FIX_LO":
                theta[i] = lo[i]
                fixed_idx.append(i)
            else:
                theta[i] = hi[i]
                fixed_idx.append(i)

        if free_idx:
            h_ff = h_mat[np.ix_(free_idx, free_idx)]
            rhs = g[free_idx].copy()
            if fixed_idx:
                h_fc = h_mat[np.ix_(free_idx, fixed_idx)]
                rhs -= h_fc @ theta[fixed_idx]
            try:
                th_f = np.linalg.solve(h_ff, rhs)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(th_f)):
                continue
            # Check box feasibility with tiny tolerance
            feasible = True
            for loc, i in enumerate(free_idx):
                if th_f[loc] < lo[i] - 1e-9 or th_f[loc] > hi[i] + 1e-9:
                    feasible = False
                    break
            if not feasible:
                continue
            for loc, i in enumerate(free_idx):
                theta[i] = min(max(float(th_f[loc]), lo[i]), hi[i])

        obj = _qp_obj(theta)
        if obj < best_obj:
            best_obj = obj
            best_theta = theta.copy()

    # Safety fallback: clamp unconstrained optimum onto box
    if best_theta is None:
        try:
            unc = np.linalg.solve(h_mat, g)
        except np.linalg.LinAlgError:
            unc = np.zeros(3, dtype=float)
        best_theta = np.clip(unc, lo, hi)
        notes.append("Active-set QP fell back to box-projected solution.")

    kp, ki, kd = float(best_theta[0]), float(best_theta[1]), float(best_theta[2])

    # Apply soft dead-time derivative cap ONLY when using default unconstrained bounds
    if apply_dead_time_d_cap and kp > 0.0:
        dead_time_est = d_hat * dt
        kd_cap = min(max(0.75 * kp * dead_time_est, lo[2]), hi[2])
        if kd > kd_cap + 1e-9:
            kd = kd_cap
            # Re-solve (Kp, Ki) with fixed kd inside box
            g_adj = g[:2] - h_mat[:2, 2] * kd
            h_pi = h_mat[:2, :2]
            pi_choices = [
                ["FIX_LO"] if abs(hi[i] - lo[i]) <= 1e-12 else ["FREE", "FIX_LO", "FIX_HI"]
                for i in range(2)
            ]
            best_pi = np.array([kp, ki], dtype=float)
            best_pi_obj = float("inf")
            for combo2 in itertools.product(*pi_choices):
                th2 = np.empty(2, dtype=float)
                f2 = [i for i, st in enumerate(combo2) if st == "FREE"]
                c2 = [i for i, st in enumerate(combo2) if st != "FREE"]
                for i in c2:
                    th2[i] = lo[i] if combo2[i] == "FIX_LO" else hi[i]
                if f2:
                    rhs2 = g_adj[f2].copy()
                    if c2:
                        rhs2 -= h_pi[np.ix_(f2, c2)] @ th2[c2]
                    try:
                        sol2 = np.linalg.solve(h_pi[np.ix_(f2, f2)], rhs2)
                    except np.linalg.LinAlgError:
                        continue
                    if any(
                        sol2[loc] < lo[i] - 1e-9 or sol2[loc] > hi[i] + 1e-9
                        for loc, i in enumerate(f2)
                    ):
                        continue
                    for loc, i in enumerate(f2):
                        th2[i] = min(max(float(sol2[loc]), lo[i]), hi[i])
                obj2 = float(0.5 * (th2 @ (h_pi @ th2)) - np.dot(g_adj, th2))
                if obj2 < best_pi_obj:
                    best_pi_obj = obj2
                    best_pi = th2.copy()
            kp, ki = float(best_pi[0]), float(best_pi[1])
            notes.append(f"Derivative gain capped at {kd:.4f} for pipe-delay robustness.")

    # Final hard clamp check
    kp = min(max(kp, float(lo[0])), float(hi[0]))
    ki = min(max(ki, float(lo[1])), float(hi[1]))
    kd = min(max(kd, float(lo[2])), float(hi[2]))

    # Note any active bounds for transparency
    hit_bounds: list[str] = []
    for name, val, l_v, h_v in (
        ("Kp", kp, lo[0], hi[0]),
        ("Ki", ki, lo[1], hi[1]),
        ("Kd", kd, lo[2], hi[2]),
    ):
        if abs(h_v - l_v) <= 1e-12:
            continue
        if abs(val - l_v) <= 1e-6:
            hit_bounds.append(f"{name} at low ({l_v:.4g})")
        elif abs(val - h_v) <= 1e-6:
            hit_bounds.append(f"{name} at high ({h_v:.4g})")
    if hit_bounds:
        notes.append("Active constraints: " + ", ".join(hit_bounds) + ".")

    return kp, ki, kd, notes


def _simulate_vrft_control_percentile(
    r: list[float] | None,
    y: list[float],
    dt: float,
    kp: float,
    ki: float,
    kd: float,
    gamma: float,
) -> float:
    """Estimate 98th percentile of controller output demanded on the training run."""
    n = len(y)
    if n == 0 or r is None or len(r) != n:
        return 0.0

    integral = 0.0
    prev_e = 0.0
    prev_d = 0.0
    u_vals: list[float] = []
    for k in range(n):
        e = r[k] - y[k]
        raw_d = 0.0 if k == 0 else (e - prev_e) / dt
        d_f = gamma * prev_d + (1.0 - gamma) * raw_d
        if ki > 0.0:
            integral = min(max(integral + ki * dt * e, 0.0), 120.0)
        else:
            integral = 0.0
        u_val = min(max(kp * e + integral + kd * d_f, 0.0), 120.0)
        u_vals.append(u_val)
        prev_e = e
        prev_d = d_f
    return _percentile(u_vals, 0.98)


class VRFTTuner:
    """Instrumental-Variable VRFT tuner with PE selection & hard box constraints."""

    def __init__(self, deriv_filter_alpha: float = 0.5) -> None:
        self.deriv_filter_alpha = min(max(float(deriv_filter_alpha), 0.0), 0.9)

    def tune(
        self,
        u: np.ndarray | Sequence[float],
        y: np.ndarray | Sequence[float],
        dt: float,
        r: np.ndarray | Sequence[float] | None = None,
        bounds: Sequence[Sequence[float]] | None = None,
        tau_m: float | None = None,
        target_max_sp: float | None = None,
        output_low_limit: float = 0.0,
        allow_integral: bool = False,
        select_excited_window: bool = True,
        min_window_samples: int = 80,
    ) -> VRFTResult:
        """Compute constrained PD/PID parameters and Output High Limit."""
        u_arr = np.asarray(u, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        n_total = int(len(y_arr))
        if len(u_arr) != n_total or n_total < 50:
            raise ValueError(
                "Need matching u and y arrays with at least 50 closed-loop samples."
            )
        if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("u and y arrays must contain only finite numbers.")

        r_arr: np.ndarray | None = None
        if r is not None:
            r_arr = np.asarray(r, dtype=float).ravel()
            if len(r_arr) != n_total:
                raise ValueError("r array must match length of u and y.")
            if not np.all(np.isfinite(r_arr)):
                raise ValueError("r array must contain only finite numbers.")

        dt = max(float(dt), 1e-4)
        gamma = self.deriv_filter_alpha
        explicit_bounds = bounds is not None
        norm_bounds, bounds_echo = normalize_bounds(bounds)
        hl_low, hl_high = norm_bounds[3]
        notes: list[str] = []

        # Step 0: Automatically select persistently exciting closed-loop segment
        if select_excited_window and n_total >= 50:
            excitation = find_excited_segment(
                u=u_arr,
                y=y_arr,
                dt=dt,
                r=r_arr,
                min_window_samples=min_window_samples,
            )
            s_idx = int(excitation["selected_start"])
            e_idx = int(excitation["selected_end"])
            u_use = u_arr[s_idx:e_idx].tolist()
            y_use = y_arr[s_idx:e_idx].tolist()
            r_use = r_arr[s_idx:e_idx].tolist() if r_arr is not None else None
            if excitation["warning"]:
                notes.append(str(excitation["warning"]))
            notes.append(
                f"PE window [{excitation['start_time']:.1f}s, {excitation['end_time']:.1f}s] "
                f"({excitation['selected_samples']}/{n_total} samples, SNR={excitation['snr_y']:.1f})."
            )
        else:
            u_use = u_arr.tolist()
            y_use = y_arr.tolist()
            r_use = r_arr.tolist() if r_arr is not None else None
            excitation = {
                "enabled": False,
                "selected_start": 0,
                "selected_end": n_total,
                "selected_samples": n_total,
                "total_samples": n_total,
                "start_time": 0.0,
                "end_time": round((n_total - 1) * dt, 3),
                "excitation_score": 0.0,
                "u_std": round(float(np.std(u_arr)), 4),
                "y_std": round(float(np.std(y_arr)), 4),
                "snr_y": 0.0,
                "active_ratio": 1.0,
                "is_sufficient": True,
                "warning": None,
            }

        n = len(y_use)

        # Step 1: Data-driven variable-projection OE delay/tau/gain estimation
        d_hat, tau_est, k_oe, _ = _estimate_delay_and_arx(u_use, y_use, dt)
        dead_time_est = d_hat * dt

        # Step 2: Reference model M(z) time constant selection / guard
        if tau_m is None:
            tau_m_used = max(1.6 * dead_time_est, 0.55 * tau_est, 2.0 * dt)
            notes.append(f"Auto-selected tau_m = {tau_m_used:.2f} s.")
        else:
            tau_m_req = float(tau_m)
            min_safe_tau_m = max(0.85 * dead_time_est, 1.5 * dt)
            if tau_m_req < min_safe_tau_m:
                tau_m_used = min_safe_tau_m
                notes.append(
                    f"Requested tau_m ({tau_m_req:.2f} s) was aggressive for delay "
                    f"({dead_time_est:.2f} s); clamped to {tau_m_used:.2f} s."
                )
            else:
                tau_m_used = tau_m_req

        alpha = math.exp(-dt / tau_m_used)

        # Step 3: Exact causal VRFT prefiltering
        u_L, phi_P, phi_I, phi_D = _build_vrft_regressors(
            u_use, y_use, dt, d_hat, alpha, gamma
        )
        phi_cols = [phi_P, phi_I, phi_D]

        # Step 4: Closed-loop noise-free instrumental variables from setpoint r
        used_iv = False
        y_hat = _build_iv_signal(r_use, y_use, dt, d_hat) if r_use is not None else None
        if y_hat is not None:
            _, zeta_P, zeta_I, zeta_D = _build_vrft_regressors(
                u_use, y_hat, dt, d_hat, alpha, gamma
            )
            zeta_cols = [zeta_P, zeta_I, zeta_D]
            used_iv = True
        else:
            zeta_cols = phi_cols
            notes.append("Setpoint r unavailable or constant; used OLS VRFT.")

        # Step 5: Trim filter burn-in and solve exact box-constrained QP
        burn = max(20, 4 * d_hat, int(round(3.0 * tau_m_used / dt)))
        burn = min(burn, max(10, n // 4))

        kp, ki, kd, solve_notes = _solve_box_constrained_pid(
            phi_cols=phi_cols,
            zeta_cols=zeta_cols,
            u_L=u_L,
            start=burn,
            pid_bounds=norm_bounds[:3],
            used_iv=used_iv,
            allow_integral=allow_integral,
            d_hat=d_hat,
            dt=dt,
            apply_dead_time_d_cap=(not explicit_bounds),
        )
        notes.extend(solve_notes)

        # Step 6: Compute VRFT fit R^2 on post-burn window
        u_eval = np.asarray(u_L[burn:], dtype=float)
        sst = float(np.sum((u_eval - float(np.mean(u_eval))) ** 2))
        sse = _eval_residual_sse(phi_cols, u_L, burn, [kp, ki, kd])
        fit_r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        fit_r2 = max(-1.0, min(1.0, fit_r2))

        # Step 7: Data-driven Controller Output High Limit clamped inside bounds[3]
        if allow_integral and ki > 1e-5:
            k_vrft = 1.0 / max(ki * (tau_m_used + dead_time_est), 1e-6)
            if 0.05 <= k_vrft <= 50.0 and 0.05 <= k_oe <= 50.0:
                k_est = 0.6 * k_vrft + 0.4 * k_oe
            elif 0.05 <= k_oe <= 50.0:
                k_est = k_oe
            else:
                k_est = min(max(k_vrft, 0.05), 50.0)
        else:
            k_est = min(max(k_oe, 0.05), 50.0)

        max_ref = max(r_use) if (r_use is not None and len(r_use) == n) else max(y_use)
        max_sp_used = (
            float(target_max_sp) if target_max_sp is not None else max(max_ref, 70.0)
        )
        u_ss_max = max_sp_used / max(k_est, 1e-4)

        u_data_p98 = _percentile(u_use, 0.98)
        u_vrft_p98 = _simulate_vrft_control_percentile(
            r_use, y_use, dt, kp, ki, kd, gamma
        )
        delta_r = 0.45 * max_sp_used

        u_min_safe = u_ss_max * 1.25
        u_peak_ref = max(
            u_vrft_p98 * 1.10,
            u_data_p98 * 1.05,
            u_ss_max + 0.55 * kp * delta_r,
        )
        u_cap = min(u_peak_ref, u_ss_max * 1.55)
        raw_high_limit = max(hl_low, u_min_safe, u_cap)
        output_high_limit = round(min(hl_high, max(hl_low, raw_high_limit)), 1)
        if output_high_limit < output_low_limit:
            output_high_limit = round(output_low_limit, 1)

        if u_ss_max > hl_high:
            notes.append(
                f"Estimated steady-state valve ({u_ss_max:.1f}%) exceeds HighLimit cap ({hl_high:.1f}%)."
            )

        return VRFTResult(
            kp=round(kp, 5),
            ki=round(ki, 5),
            kd=round(kd, 5),
            output_high_limit=output_high_limit,
            output_low_limit=round(float(output_low_limit), 2),
            deriv_filter_alpha=round(gamma, 3),
            tau_m=round(tau_m_used, 3),
            estimated_delay_steps=d_hat,
            estimated_delay_sec=round(dead_time_est, 3),
            estimated_tau_sec=round(tau_est, 3),
            estimated_dc_gain=round(k_est, 4),
            vrft_fit_r2=round(fit_r2, 4),
            u_ss_max=round(u_ss_max, 2),
            target_max_sp=round(max_sp_used, 2),
            used_iv=used_iv,
            allow_integral=bool(allow_integral),
            bounds_applied=bounds_echo,
            excitation=excitation,
            notes=notes,
        )


def vrft_tune(
    y: np.ndarray,
    u: np.ndarray,
    bounds: Sequence[Sequence[float]],
    dt: float = 0.5,
    r: np.ndarray | None = None,
    tau_m: float | None = None,
    allow_integral: bool | None = None,
    select_excited_window: bool = True,
    min_window_samples: int = 80,
    deriv_filter_alpha: float = 0.5,
    target_max_sp: float | None = None,
) -> dict[str, Any]:
    """Direct functional API for VRFT PID/PD + Output High Limit tuning.

    Args:
        y: Process measurement array (1D numpy.ndarray).
        u: Controller output / valve opening array (1D numpy.ndarray).
        bounds: Hard parameter constraints:
            [[kp_low, kp_limit],
             [ki_low, ki_limit],
             [kd_low, kd_limit],
             [HighLimit_high, HighLimit_low]]
        dt: Sampling period in seconds (default: 0.5; use 5.0 for 5-second online data).
        r: Optional setpoint array (enables closed-loop noise-free IV-VRFT).
        tau_m: Optional desired closed-loop time constant in seconds (None = auto).
        allow_integral: Enable integral term (I). If None, enabled iff ki_high > 0.
        select_excited_window: Automatically pick the most persistently exciting segment.
        min_window_samples: Minimum window length for PE segment search.
        deriv_filter_alpha: Derivative low-pass filter coefficient gamma in [0, 0.9].
        target_max_sp: Optional expected maximum setpoint for Output High Limit sizing.

    Returns:
        Dict containing tuned parameters (`kp`, `ki`, `kd`, `output_high_limit`),
        `excitation` metadata, `bounds_applied`, and full `diagnostics`.
    """
    norm_bounds, _ = normalize_bounds(bounds)
    if allow_integral is None:
        allow_i = norm_bounds[1][1] > 0.0
    else:
        allow_i = bool(allow_integral)

    tuner = VRFTTuner(deriv_filter_alpha=deriv_filter_alpha)
    result = tuner.tune(
        u=u,
        y=y,
        dt=dt,
        r=r,
        bounds=bounds,
        tau_m=tau_m,
        target_max_sp=target_max_sp,
        output_low_limit=0.0,
        allow_integral=allow_i,
        select_excited_window=select_excited_window,
        min_window_samples=min_window_samples,
    )
    return {
        "kp": result.kp,
        "ki": result.ki,
        "kd": result.kd,
        "output_high_limit": result.output_high_limit,
        "output_low_limit": result.output_low_limit,
        "allow_integral": result.allow_integral,
        "bounds_applied": result.bounds_applied,
        "excitation": result.excitation,
        "diagnostics": result.to_dict(),
    }
