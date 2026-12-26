"""Dual-Side Acid-Base pH IV-VRFT Optimizer with Cross-Channel Persistent Excitation
(PE) Segment Detection and Hard 8-Row Box Constraints.

Sign conventions:
    y  : pH measurement (0..14)
    ua : Acid valve opening (negative effect on pH) -> internally flips y_acid = 14 - y
    ub : Base valve opening (positive effect on pH) -> uses y_base = y

Public API:
    vrft_tune(y, ua, ub, bounds, ...)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import itertools
import math
from typing import Any

import numpy as np


DEFAULT_BOUNDS: list[list[float]] = [
    [0.0, 40.0],    # [kp_low, kp_high]
    [0.0, 5.0],     # [ki_low, ki_high]
    [0.0, 15.0],    # [kd_low, kd_high]
    [30.0, 100.0],  # [hl_low, hl_high]
]

DEFAULT_DUAL_BOUNDS: list[list[float]] = [
    [0.0, 40.0],    # 0: Acid Kp
    [0.0, 5.0],     # 1: Acid Ki
    [0.0, 15.0],    # 2: Acid Kd
    [30.0, 100.0],  # 3: Acid HighLimit
    [0.0, 40.0],    # 4: Base Kp
    [0.0, 5.0],     # 5: Base Ki
    [0.0, 15.0],    # 6: Base Kd
    [30.0, 100.0],  # 7: Base HighLimit
]


@dataclass
class VRFTResult:
    """Single-channel VRFT optimization result and diagnostics."""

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
    u_ss_design: float
    delta_y_design: float
    used_iv: bool
    allow_integral: bool = False
    bounds_applied: list[list[float]] = field(default_factory=list)
    excitation: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DualVRFTResult:
    """Dual-side Acid-Base pH VRFT optimization result."""

    acid: VRFTResult
    base: VRFTResult
    sp_acid: float
    sp_base: float
    bounds_applied: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "acid": self.acid.to_dict(),
            "base": self.base.to_dict(),
            "sp_acid": self.sp_acid,
            "sp_base": self.sp_base,
            "bounds_applied": self.bounds_applied,
        }


def _norm_pairs(
    raw: Sequence[Sequence[float]], expected_len: int, label: str
) -> tuple[list[tuple[float, float]], list[list[float]]]:
    if len(raw) != expected_len:
        raise ValueError(f"{label} must contain exactly {expected_len} [low, high] pairs.")
    pairs: list[tuple[float, float]] = []
    for idx, pair in enumerate(raw):
        if len(pair) != 2:
            raise ValueError(f"{label}[{idx}] must contain exactly 2 numbers.")
        a, b = float(pair[0]), float(pair[1])
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"{label}[{idx}] contains non-finite value: {pair}")
        lo, hi = (a, b) if a <= b else (b, a)
        pairs.append((lo, hi))
    echo = [[round(lo, 6), round(hi, 6)] for lo, hi in pairs]
    return pairs, echo


def normalize_bounds(
    bounds: Sequence[Sequence[float]] | None,
) -> tuple[list[tuple[float, float]], list[list[float]]]:
    return _norm_pairs(DEFAULT_BOUNDS if bounds is None else bounds, 4, "bounds")


def normalize_dual_bounds(
    bounds: Sequence[Sequence[float]] | None,
) -> tuple[list[tuple[float, float]], list[list[float]]]:
    """Validate and normalize 8-row Acid+Base bounds schema (order-agnostic per pair)."""
    raw = DEFAULT_DUAL_BOUNDS if bounds is None else bounds
    return _norm_pairs(raw, 8, "dual bounds")


def find_excited_segment(
    u: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    dt: float,
    r: np.ndarray | Sequence[float] | None = None,
    u_other: np.ndarray | Sequence[float] | None = None,
    min_window_samples: int = 80,
    max_window_samples: int | None = None,
) -> dict[str, Any]:
    """Locate the purest, most persistently exciting segment using O(N) prefix sums.

    When `u_other` is provided (the opposing Acid/Base valve), windows where the
    opposing valve is active are strongly penalized so each channel is tuned on
    its own unconfounded operating region.
    """
    u_arr = np.asarray(u, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    n = int(len(y_arr))
    dt = max(float(dt), 1e-4)

    if len(u_arr) != n or n == 0:
        raise ValueError("u and y must be non-empty 1D arrays of equal length.")

    min_w = max(40, min(int(min_window_samples), n))
    if max_window_samples is None:
        max_w = min(n, max(600, int(round(5400.0 / dt))))
    else:
        max_w = min(n, max(min_w, int(max_window_samples)))

    # Robust noise variance estimate on y via MAD of first differences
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
    move_thr = max(1e-3, 0.02 * global_u_std)
    act = (np.abs(du) > move_thr).astype(float)

    if r is not None:
        r_arr = np.asarray(r, dtype=float).ravel()
        if len(r_arr) == n and n > 1:
            dr = np.zeros(n, dtype=float)
            dr[1:] = np.diff(r_arr)
            r_std = float(np.std(r_arr))
            r_thr = max(1e-4, 0.02 * r_std)
            act = np.maximum(act, (np.abs(dr) > r_thr).astype(float))

    # O(N) prefix sums (including u*y cross-product to distinguish valve excitation from load shocks)
    p_u = np.concatenate(([0.0], np.cumsum(u_arr)))
    p_u2 = np.concatenate(([0.0], np.cumsum(u_arr * u_arr)))
    p_y = np.concatenate(([0.0], np.cumsum(y_arr)))
    p_y2 = np.concatenate(([0.0], np.cumsum(y_arr * y_arr)))
    p_uy = np.concatenate(([0.0], np.cumsum(u_arr * y_arr)))
    p_du2 = np.concatenate(([0.0], np.cumsum(du2)))
    p_act = np.concatenate(([0.0], np.cumsum(act)))
    p_u_closed = np.concatenate(([0.0], np.cumsum((u_arr <= 0.2).astype(float))))

    has_other = False
    p_uo: np.ndarray | None = None
    p_uo2: np.ndarray | None = None
    p_uo_act: np.ndarray | None = None
    if u_other is not None:
        uo_arr = np.asarray(u_other, dtype=float).ravel()
        if len(uo_arr) == n:
            has_other = True
            p_uo = np.concatenate(([0.0], np.cumsum(uo_arr)))
            p_uo2 = np.concatenate(([0.0], np.cumsum(uo_arr * uo_arr)))
            p_uo_act = np.concatenate(([0.0], np.cumsum((uo_arr > 0.5).astype(float))))

    if n <= min_w:
        win_sizes = [n]
    else:
        raw_sizes = np.geomspace(min_w, max_w, num=22)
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
    best_stats = (global_u_std, float(np.std(y_arr)), 0.0, 0.0, 0.0)

    for w in win_sizes:
        starts = np.arange(0, n - w + 1, stride, dtype=int)
        if len(starts) == 0 or starts[-1] != n - w:
            starts = np.append(starts, n - w)
        ends = starts + w

        sum_u = p_u[ends] - p_u[starts]
        sum_u2 = p_u2[ends] - p_u2[starts]
        var_u = np.maximum(sum_u2 / w - (sum_u / w) ** 2, 0.0)
        u_std_w = np.sqrt(var_u)

        sum_y = p_y[ends] - p_y[starts]
        sum_y2 = p_y2[ends] - p_y2[starts]
        var_y = np.maximum(sum_y2 / w - (sum_y / w) ** 2, 0.0)
        sum_uy = p_uy[ends] - p_uy[starts]
        cov_uy = sum_uy / w - (sum_u / w) * (sum_y / w)
        # Positive correlation favors setpoint/valve excitation over load-disturbance transitions
        corr_uy = cov_uy / (u_std_w * np.sqrt(var_y) + 1e-6)
        sign_weight = np.where(corr_uy > 0.05, 0.5 + 0.5 * np.minimum(corr_uy, 1.0), 0.05)

        sum_du2_w = p_du2[ends] - p_du2[starts]
        rms_du = np.sqrt(np.maximum(sum_du2_w / w, 0.0))
        active_ratio = (p_act[ends] - p_act[starts]) / w
        snr_y = var_y / noise_var_y

        energy_cov = (
            sum_du2_w / total_du2 if total_du2 > 1e-12 else np.full_like(sum_du2_w, 1.0)
        )
        density = (
            np.log1p(snr_y)
            * np.sqrt(u_std_w * rms_du)
            * (0.2 + 0.8 * active_ratio)
            * sign_weight
        )
        closed_ratio = (p_u_closed[ends] - p_u_closed[starts]) / w
        in_service = 1.0 / (1.0 + 25.0 * closed_ratio)
        scores = density * np.power(np.maximum(energy_cov, 0.0), 0.65) * in_service

        if has_other and p_uo is not None and p_uo2 is not None and p_uo_act is not None:
            sum_uo = p_uo[ends] - p_uo[starts]
            sum_uo2 = p_uo2[ends] - p_uo2[starts]
            var_uo = np.maximum(sum_uo2 / w - (sum_uo / w) ** 2, 0.0)
            uo_std_w = np.sqrt(var_uo)
            uo_act_ratio = (p_uo_act[ends] - p_uo_act[starts]) / w
            # Penalize windows where opposing valve is active or varying
            purity = 1.0 / (
                1.0
                + 8.0 * uo_act_ratio
                + 4.0 * uo_std_w / (u_std_w + 1e-3)
            )
            # Also require this channel to actually move (mean u > 0.2 or var_u > 0.1)
            scores = scores * purity
        else:
            uo_act_ratio = np.zeros_like(scores)

        idx = int(np.argmax(scores))
        sc = float(scores[idx])
        if sc > best_score:
            best_score = sc
            best_s = int(starts[idx])
            best_e = int(ends[idx])
            best_stats = (
                float(u_std_w[idx]),
                float(math.sqrt(var_y[idx])),
                float(snr_y[idx]),
                float(active_ratio[idx]),
                float(uo_act_ratio[idx]),
            )

    u_std, y_std, snr_y, act_ratio, other_act = best_stats

    # Trim any leading/trailing closed-valve samples & onset/shutoff transients
    orig_s, orig_e = best_s, best_e
    while best_s < best_e - 50 and u_arr[best_s] <= 0.2:
        best_s += 1
    while best_e > best_s + 50 and u_arr[best_e - 1] <= 0.2:
        best_e -= 1
    look = max(12, int(round(12.0 / dt)))
    if (
        (best_s > orig_s or (best_s > 0 and np.any(u_arr[max(0, best_s - look) : best_s] <= 0.2)))
        and best_e - best_s >= 100
    ):
        margin_s = min(max(12, int(round(20.0 / dt))), (best_e - best_s) // 6)
        best_s = min(best_e - 50, best_s + margin_s)
    if (
        (best_e < orig_e or (best_e < n and np.any(u_arr[best_e : min(n, best_e + look)] <= 0.2)))
        and best_e - best_s >= 100
    ):
        margin_e = min(max(6, int(round(8.0 / dt))), (best_e - best_s) // 10)
        best_e = max(best_s + 50, best_e - margin_e)

    is_sufficient = bool(snr_y >= 2.5 and u_std > 0.05 and act_ratio >= 0.05)
    warning: str | None = None
    if not is_sufficient:
        warning = (
            f"Weak excitation (SNR={snr_y:.1f}, u_std={u_std:.3f}, "
            f"active={act_ratio * 100:.1f}%); consider collecting more step moves."
        )
    elif has_other and other_act > 0.15:
        warning = (
            f"Opposing valve active for {other_act * 100:.1f}% of selected window."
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
        "other_active_ratio": round(other_act, 4),
        "is_sufficient": is_sufficient,
        "warning": warning,
    }


def _percentile(values: list[float] | np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, 100.0 * min(max(q, 0.0), 1.0)))


def _estimate_delay_and_arx(
    u: list[float], y: list[float], dt: float
) -> tuple[int, float, float, float]:
    """Variable-projection Output-Error (OE) delay, tau, and DC gain estimation.

    Supports small pH gains (e.g. 0.04..0.12 pH/%) as well as general process gains.
    """
    u_arr = np.asarray(u, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = int(len(y_arr))
    max_d = min(25, max(2, n // 8))
    common_start = max_d
    count = n - common_start
    if count < 20:
        return 4, 10.0, 0.08, 0.0

    y_slice = y_arr[common_start:]
    y_centered = y_slice - float(np.mean(y_slice))
    y_var = float(np.dot(y_centered, y_centered))
    if y_var <= 1e-12:
        return 4, 10.0, 0.08, 0.0

    def _filter_u(a: float) -> np.ndarray:
        f_prev = float(u_arr[0]) / max(1.0 - a, 1e-4)
        f_a = np.empty(n, dtype=float)
        for k in range(n):
            f_prev = a * f_prev + float(u_arr[k])
            f_a[k] = f_prev
        return f_a

    def _decay_basis(a: float) -> np.ndarray:
        dec = np.power(a, np.arange(count, dtype=float))
        q = dec - float(np.mean(dec))
        qn = float(np.dot(q, q))
        return q / math.sqrt(qn) if qn > 1e-12 else np.zeros_like(q)

    def _eval_tau_for_delay(tau_cand: float, d: int) -> tuple[float, float, float]:
        a = math.exp(-dt / max(tau_cand, 1e-6))
        f_a = _filter_u(a)
        q = _decay_basis(a)
        y_orth = y_centered - float(np.dot(y_centered, q)) * q
        y_orth_var = float(np.dot(y_orth, y_orth))
        f_slice = f_a[common_start - d : n - d]
        df = f_slice - float(np.mean(f_slice))
        df_orth = df - float(np.dot(df, q)) * q
        f_var = float(np.dot(df_orth, df_orth))
        cov = float(np.dot(df_orth, y_orth))
        if f_var <= 1e-12 or cov <= 0.0:
            return float("inf"), a, 0.0
        b_hat = cov / f_var
        sse = max(0.0, y_orth_var - (cov * cov) / f_var)
        return sse / float(count), a, b_hat

    best: tuple[float, int, float, float, float] | None = None
    n_grid = 30
    tau_lo_grid = max(2.0, 1.5 * dt)
    tau_hi_grid = max(28.0, 40.0 * dt)
    for tau in np.geomspace(tau_lo_grid, tau_hi_grid, num=n_grid):
        tau_f = float(tau)
        a = math.exp(-dt / max(tau_f, 1e-6))
        f_a = _filter_u(a)
        q = _decay_basis(a)
        y_orth = y_centered - float(np.dot(y_centered, q)) * q
        y_orth_var = float(np.dot(y_orth, y_orth))
        for d in range(1, max_d + 1):
            f_slice = f_a[common_start - d : n - d]
            df = f_slice - float(np.mean(f_slice))
            df_orth = df - float(np.dot(df, q)) * q
            f_var = float(np.dot(df_orth, df_orth))
            cov = float(np.dot(df_orth, y_orth))
            if f_var <= 1e-12 or cov <= 0.0:
                continue
            b_hat = cov / f_var
            sse = max(0.0, y_orth_var - (cov * cov) / f_var)
            mse = sse / float(count)
            if best is None or mse < best[0]:
                best = (mse, d, a, b_hat, tau_f)

    if best is None:
        return 4, 10.0, 0.08, 0.0

    best_mse, d_hat, a_hat, b_hat, tau_best = best

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    neighbor_delays = sorted({d for d in (d_hat - 1, d_hat, d_hat + 1) if 1 <= d <= max_d})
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
    k_oe = b_hat / (1.0 - a_safe) if (1.0 - a_safe) > 1e-4 else 0.08
    k_oe = min(max(k_oe, 1e-4), 50.0)
    return int(d_hat), float(tau_est), float(k_oe), float(best_mse)


def _apply_M(x: list[float], d_hat: int, alpha: float) -> list[float]:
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
    n = len(y)
    if len(r) != n or n < 30:
        return None
    r_arr = np.asarray(r, dtype=float)
    if float(np.var(r_arr)) < 1e-4:
        return None

    tau_grid = [1.0 * dt, 2.5 * dt, 6.0 * dt, 15.0 * dt, 35.0 * dt, 80.0 * dt]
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
    p_mat = np.column_stack([phi_cols[0][start:], phi_cols[1][start:], phi_cols[2][start:]])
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

    p_mat = np.column_stack([phi_cols[0][start:], phi_cols[1][start:], phi_cols[2][start:]])
    z_mat = np.column_stack([zeta_cols[0][start:], zeta_cols[1][start:], zeta_cols[2][start:]])
    u_vec = np.asarray(u_L[start:], dtype=float)

    lo = np.array([pid_bounds[0][0], pid_bounds[1][0], pid_bounds[2][0]], dtype=float)
    hi = np.array([pid_bounds[0][1], pid_bounds[1][1], pid_bounds[2][1]], dtype=float)

    if not allow_integral:
        lo[1] = 0.0
        hi[1] = 0.0
        notes.append("Integral (I) OFF -> PD controller (Ki = 0).")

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
            notes.append("IV matrix ill-conditioned; used OLS QP.")
    else:
        h0 = p_mat.T @ p_mat
        g = p_mat.T @ u_vec

    h_scale = max(float(np.trace(h0)) / 3.0, 1.0)
    h_mat = 0.5 * (h0 + h0.T) + (1e-8 * h_scale) * np.eye(3)

    if apply_dead_time_d_cap:
        h_mat[2, 2] += 0.25 * max(float(h_mat[0, 0]), h_scale)

    def _qp_obj(th: np.ndarray) -> float:
        return float(0.5 * (th @ (h_mat @ th)) - np.dot(g, th))

    axis_choices: list[list[str]] = [
        ["FIX_LO"] if abs(hi[i] - lo[i]) <= 1e-12 else ["FREE", "FIX_LO", "FIX_HI"]
        for i in range(3)
    ]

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
            if any(
                th_f[loc] < lo[i] - 1e-9 or th_f[loc] > hi[i] + 1e-9
                for loc, i in enumerate(free_idx)
            ):
                continue
            for loc, i in enumerate(free_idx):
                theta[i] = min(max(float(th_f[loc]), lo[i]), hi[i])

        obj = _qp_obj(theta)
        if obj < best_obj:
            best_obj = obj
            best_theta = theta.copy()

    if best_theta is None:
        try:
            unc = np.linalg.solve(h_mat, g)
        except np.linalg.LinAlgError:
            unc = np.zeros(3, dtype=float)
        best_theta = np.clip(unc, lo, hi)
        notes.append("Active-set QP fell back to box-projected solution.")

    kp = min(max(float(best_theta[0]), float(lo[0])), float(hi[0]))
    ki = min(max(float(best_theta[1]), float(lo[1])), float(hi[1]))
    kd = min(max(float(best_theta[2]), float(lo[2])), float(hi[2]))

    hit_bounds: list[str] = []
    for name, val, l_v, h_v in (
        ("Kp", kp, lo[0], hi[0]),
        ("Ki", ki, lo[1], hi[1]),
        ("Kd", kd, lo[2], hi[2]),
    ):
        if abs(h_v - l_v) <= 1e-12:
            continue
        if abs(val - l_v) <= 1e-6:
            hit_bounds.append(f"{name}@low({l_v:.4g})")
        elif abs(val - h_v) <= 1e-6:
            hit_bounds.append(f"{name}@high({h_v:.4g})")
    if hit_bounds:
        notes.append("Active bounds: " + ", ".join(hit_bounds) + ".")

    return kp, ki, kd, notes


def _simulate_control_percentile(
    r: list[float] | None,
    y: list[float],
    dt: float,
    kp: float,
    ki: float,
    kd: float,
    gamma: float,
) -> float:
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
        u_vals.append(min(max(kp * e + integral + kd * d_f, 0.0), 120.0))
        prev_e = e
        prev_d = d_f
    return _percentile(u_vals, 0.98)


class VRFTTuner:
    """Single-channel IV-VRFT tuner (assumes positive plant gain u -> y)."""

    def __init__(self, deriv_filter_alpha: float = 0.5) -> None:
        self.deriv_filter_alpha = min(max(float(deriv_filter_alpha), 0.0), 0.9)

    def tune(
        self,
        u: np.ndarray | Sequence[float],
        y: np.ndarray | Sequence[float],
        dt: float,
        r: np.ndarray | Sequence[float] | None = None,
        u_other: np.ndarray | Sequence[float] | None = None,
        bounds: Sequence[Sequence[float]] | None = None,
        tau_m: float | None = None,
        output_low_limit: float = 0.0,
        allow_integral: bool = False,
        select_excited_window: bool = True,
        min_window_samples: int = 80,
        channel_label: str = "channel",
    ) -> VRFTResult:
        u_arr = np.asarray(u, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        n_total = int(len(y_arr))
        if len(u_arr) != n_total or n_total < 50:
            raise ValueError(
                f"{channel_label}: need matching u and y arrays with >= 50 samples."
            )
        if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError(f"{channel_label}: u and y must contain only finite numbers.")

        r_arr: np.ndarray | None = None
        if r is not None:
            r_arr = np.asarray(r, dtype=float).ravel()
            if len(r_arr) != n_total:
                raise ValueError(f"{channel_label}: r must match length of u and y.")

        dt = max(float(dt), 1e-4)
        gamma = self.deriv_filter_alpha
        explicit_bounds = bounds is not None
        norm_bounds, bounds_echo = normalize_bounds(bounds)
        hl_low, hl_high = norm_bounds[3]
        notes: list[str] = []

        # Step 0: Cross-channel-aware PE segment selection
        if select_excited_window:
            excitation = find_excited_segment(
                u=u_arr,
                y=y_arr,
                dt=dt,
                r=r_arr,
                u_other=u_other,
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
                f"PE [{excitation['start_time']:.1f}s–{excitation['end_time']:.1f}s] "
                f"({excitation['selected_samples']}/{n_total} pts, SNR={excitation['snr_y']:.1f})."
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
                "other_active_ratio": 0.0,
                "is_sufficient": True,
                "warning": None,
            }

        n = len(y_use)

        # Step 1: Variable-projection OE delay/tau/gain identification
        d_hat, tau_est, k_oe, _ = _estimate_delay_and_arx(u_use, y_use, dt)
        dead_time_est = d_hat * dt

        # Step 2: Reference model M(z) time constant
        if tau_m is None:
            tau_m_used = max(1.6 * dead_time_est, 0.55 * tau_est, 2.0 * dt)
            notes.append(f"Auto tau_m = {tau_m_used:.2f}s.")
        else:
            tau_m_req = float(tau_m)
            min_safe = max(0.85 * dead_time_est, 1.5 * dt)
            if tau_m_req < min_safe:
                tau_m_used = min_safe
                notes.append(
                    f"tau_m ({tau_m_req:.2f}s) clamped to {tau_m_used:.2f}s for delay ({dead_time_est:.2f}s)."
                )
            else:
                tau_m_used = tau_m_req

        alpha = math.exp(-dt / tau_m_used)

        # Step 3: Exact causal VRFT prefiltering
        u_L, phi_P, phi_I, phi_D = _build_vrft_regressors(u_use, y_use, dt, d_hat, alpha, gamma)
        phi_cols = [phi_P, phi_I, phi_D]

        # Step 4: Instrumental variables from setpoint r (when varying)
        used_iv = False
        y_hat = _build_iv_signal(r_use, y_use, dt, d_hat) if r_use is not None else None
        if y_hat is not None:
            _, zeta_P, zeta_I, zeta_D = _build_vrft_regressors(u_use, y_hat, dt, d_hat, alpha, gamma)
            zeta_cols = [zeta_P, zeta_I, zeta_D]
            used_iv = True
        else:
            zeta_cols = phi_cols
            notes.append("No varying r provided; used OLS VRFT.")

        # Step 5: Trim filter burn-in and solve exact 3D box-constrained QP
        burn = max(18, 3 * d_hat, int(round(2.5 * tau_m_used / dt)))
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

        # Step 6: VRFT fit R^2
        u_eval = np.asarray(u_L[burn:], dtype=float)
        sst = float(np.sum((u_eval - float(np.mean(u_eval))) ** 2))
        sse = _eval_residual_sse(phi_cols, u_L, burn, [kp, ki, kd])
        fit_r2 = max(-1.0, min(1.0, 1.0 - (sse / sst) if sst > 1e-12 else 0.0))

        # Step 7: pH-scale DC gain & Output High Limit sizing clamped to bounds[3]
        if allow_integral and ki > 1e-5:
            k_vrft = 1.0 / max(ki * (tau_m_used + dead_time_est), 1e-6)
            if 1e-4 <= k_vrft <= 50.0 and 1e-4 <= k_oe <= 50.0:
                k_est = 0.6 * k_vrft + 0.4 * k_oe
            elif 1e-4 <= k_oe <= 50.0:
                k_est = k_oe
            else:
                k_est = min(max(k_vrft, 1e-4), 50.0)
        else:
            k_est = min(max(k_oe, 1e-4), 50.0)

        u_data_p98 = _percentile(u_use, 0.98)
        u_vrft_p98 = _simulate_control_percentile(r_use, y_use, dt, kp, ki, kd, gamma)
        delta_y_design = max(float(max(y_use) - min(y_use)) + 0.8, 2.5)
        u_ss_design = delta_y_design / max(k_est, 1e-4)

        raw_high = max(hl_low, u_data_p98 * 1.15, min(u_vrft_p98 * 1.08, 100.0), min(u_ss_design * 1.15, 100.0))
        output_high_limit = round(min(hl_high, max(hl_low, raw_high)), 1)
        if output_high_limit < output_low_limit:
            output_high_limit = round(output_low_limit, 1)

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
            u_ss_design=round(u_ss_design, 2),
            delta_y_design=round(delta_y_design, 2),
            used_iv=used_iv,
            allow_integral=bool(allow_integral),
            bounds_applied=bounds_echo,
            excitation=excitation,
            notes=notes,
        )


class DualVRFTTuner:
    """Dual-side Acid-Base pH VRFT Tuner."""

    def __init__(self, deriv_filter_alpha: float = 0.5) -> None:
        self._single = VRFTTuner(deriv_filter_alpha=deriv_filter_alpha)

    def tune(
        self,
        y: np.ndarray | Sequence[float],
        ua: np.ndarray | Sequence[float],
        ub: np.ndarray | Sequence[float],
        dt: float,
        bounds: Sequence[Sequence[float]] | None = None,
        sp_acid: float = 7.5,
        sp_base: float = 6.5,
        ra: np.ndarray | Sequence[float] | None = None,
        rb: np.ndarray | Sequence[float] | None = None,
        tau_m_acid: float | None = None,
        tau_m_base: float | None = None,
        allow_integral_acid: bool = False,
        allow_integral_base: bool = False,
        select_excited_window: bool = True,
        min_window_samples: int = 80,
    ) -> DualVRFTResult:
        y_arr = np.asarray(y, dtype=float).ravel()
        ua_arr = np.asarray(ua, dtype=float).ravel()
        ub_arr = np.asarray(ub, dtype=float).ravel()

        if not (len(y_arr) == len(ua_arr) == len(ub_arr)):
            raise ValueError("y, ua, and ub must have identical lengths.")

        explicit_bounds = bounds is not None
        norm_pairs, bounds_echo = normalize_dual_bounds(bounds)
        acid_bounds = [list(p) for p in norm_pairs[0:4]] if explicit_bounds else None
        base_bounds = [list(p) for p in norm_pairs[4:8]] if explicit_bounds else None

        # Acid channel: NEGATIVE gain on pH -> transform y_acid = 14 - y so ua -> y_acid is POSITIVE
        y_acid = 14.0 - y_arr
        r_acid = (14.0 - np.asarray(ra, dtype=float).ravel()) if ra is not None else None
        acid_res = self._single.tune(
            u=ua_arr,
            y=y_acid,
            dt=dt,
            r=r_acid,
            u_other=ub_arr,
            bounds=acid_bounds,
            tau_m=tau_m_acid,
            output_low_limit=0.0,
            allow_integral=allow_integral_acid,
            select_excited_window=select_excited_window,
            min_window_samples=min_window_samples,
            channel_label="acid",
        )

        # Base channel: POSITIVE gain on pH -> direct y_base = y
        r_base = np.asarray(rb, dtype=float).ravel() if rb is not None else None
        base_res = self._single.tune(
            u=ub_arr,
            y=y_arr,
            dt=dt,
            r=r_base,
            u_other=ua_arr,
            bounds=base_bounds,
            tau_m=tau_m_base,
            output_low_limit=0.0,
            allow_integral=allow_integral_base,
            select_excited_window=select_excited_window,
            min_window_samples=min_window_samples,
            channel_label="base",
        )

        return DualVRFTResult(
            acid=acid_res,
            base=base_res,
            sp_acid=round(float(sp_acid), 3),
            sp_base=round(float(sp_base), 3),
            bounds_applied=bounds_echo,
        )


def vrft_tune(
    y: np.ndarray,
    ua: np.ndarray,
    ub: np.ndarray,
    bounds: Sequence[Sequence[float]],
    dt: float = 0.5,
    sp_acid: float = 7.5,
    sp_base: float = 6.5,
    ra: np.ndarray | None = None,
    rb: np.ndarray | None = None,
    tau_m_acid: float | None = None,
    tau_m_base: float | None = None,
    allow_integral_acid: bool | None = None,
    allow_integral_base: bool | None = None,
    select_excited_window: bool = True,
    min_window_samples: int = 80,
    deriv_filter_alpha: float = 0.5,
) -> dict[str, Any]:
    """Direct functional Python API for Dual-Side Acid-Base pH VRFT tuning.

    Args:
        y:  pH measurement array (1D numpy.ndarray).
        ua: Acid valve opening array (negative effect on pH).
        ub: Base valve opening array (positive effect on pH).
        bounds: 8-row hard constraint array:
            [[akp_low, akp_high], [aki_low, aki_high],
             [akd_low, akd_high], [ahighlimit_low, ahighlimit_high],
             [bkp_low, bkp_high], [bki_low, bki_high],
             [bkd_low, bkd_high], [bhighlimit_low, bhighlimit_high]]
        dt: Sampling interval in seconds (default 0.5; use 5.0 for 5s online data).
        sp_acid: Acid high setpoint (default 7.5).
        sp_base: Base low setpoint (default 6.5).
        ra: Optional acid setpoint series for IV-VRFT.
        rb: Optional base setpoint series for IV-VRFT.
        tau_m_acid: Optional desired closed-loop time constant for Acid (None=auto).
        tau_m_base: Optional desired closed-loop time constant for Base (None=auto).
        allow_integral_acid: Enable Acid I term (None -> enabled iff aki_high > 0).
        allow_integral_base: Enable Base I term (None -> enabled iff bki_high > 0).
        select_excited_window: Auto-detect pure PE segments for each channel.
        min_window_samples: Minimum window length for PE search.
        deriv_filter_alpha: Derivative low-pass filter coefficient gamma in [0, 0.9].

    Returns:
        Dict with keys `"acid"`, `"base"`, `"sp_acid"`, `"sp_base"`, `"bounds_applied"`.
    """
    norm_pairs, _ = normalize_dual_bounds(bounds)
    allow_i_a = (norm_pairs[1][1] > 0.0) if allow_integral_acid is None else bool(allow_integral_acid)
    allow_i_b = (norm_pairs[5][1] > 0.0) if allow_integral_base is None else bool(allow_integral_base)

    tuner = DualVRFTTuner(deriv_filter_alpha=deriv_filter_alpha)
    res = tuner.tune(
        y=y,
        ua=ua,
        ub=ub,
        dt=dt,
        bounds=bounds,
        sp_acid=sp_acid,
        sp_base=sp_base,
        ra=ra,
        rb=rb,
        tau_m_acid=tau_m_acid,
        tau_m_base=tau_m_base,
        allow_integral_acid=allow_i_a,
        allow_integral_base=allow_i_b,
        select_excited_window=select_excited_window,
        min_window_samples=min_window_samples,
    )
    return {
        "acid": {
            "kp": res.acid.kp,
            "ki": res.acid.ki,
            "kd": res.acid.kd,
            "output_high_limit": res.acid.output_high_limit,
            "output_low_limit": res.acid.output_low_limit,
            "allow_integral": res.acid.allow_integral,
            "excitation": res.acid.excitation,
            "diagnostics": res.acid.to_dict(),
        },
        "base": {
            "kp": res.base.kp,
            "ki": res.base.ki,
            "kd": res.base.kd,
            "output_high_limit": res.base.output_high_limit,
            "output_low_limit": res.base.output_low_limit,
            "allow_integral": res.base.allow_integral,
            "excitation": res.base.excitation,
            "diagnostics": res.base.to_dict(),
        },
        "sp_acid": res.sp_acid,
        "sp_base": res.sp_base,
        "bounds_applied": res.bounds_applied,
    }
