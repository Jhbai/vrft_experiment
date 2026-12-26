"""Dual-Side Acid-Base pH IV-VRFT Optimizer with:
1. Theoretical PD-VRFT reference model M_mu(z) = mu * M_1(z) with safe allowable-offset
   range derived from FOPDT Nyquist phase-crossover stability margins (tau, theta).
2. DC-offset removal (pre-filter de-meaning + post-burn Frisch-Waugh-Lovell centering).
3. Unified, consistent derivative regularization (no dead params, no implicit-vs-explicit split).
4. Lag-aware positive cross-correlation PE segment detection, post-trim stat recomputation,
   and `is_valid` / `invalid_reasons` gatekeeper.
5. Honest HighLimit & DC gain estimation (`k_oe` only when `ki` hits a bound or in PD mode).

Public API:
    vrft_tune(y, ua, ub, bounds, ...)
    compute_pd_mu_bounds(tau_est, dead_time_est)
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
    is_valid: bool = True
    invalid_reasons: list[str] = field(default_factory=list)
    pd_dc_gain: float | None = None
    pd_allowable_offset_pct: float | None = None
    pd_dc_gain_safe_range: list[float] | None = None
    ultimate_loop_gain: float = 0.0
    k_source: str = "oe_only"
    u_data_p98: float = 0.0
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


def compute_pd_mu_bounds(tau_est: float, dead_time_est: float) -> dict[str, float]:
    """Compute theoretically grounded PD reference DC gain mu and safe range.

    For FOPDT plant G(s) = K * exp(-theta * s) / (tau * s + 1) under P/PD control,
    phase crossover satisfies:
        arctan(r * x) + x = pi,   where r = tau / theta,  x = omega_u * theta.
    The exact ultimate loop gain is:
        L_u = sqrt(1 + (r * x)^2).
    Choosing gain margin GM yields loop gain L = L_u / GM, steady-state tracking
    factor mu = L / (1 + L) (allowable offset = 1 - mu), and pole-matched
    closed-loop time constant tau_m = (1 - mu) * tau.
    """
    tau = max(float(tau_est), 1e-4)
    theta = max(float(dead_time_est), 1e-4)
    r = max(tau / theta, 0.05)

    # 8 Newton iterations for x in (pi/2, pi)
    x = 0.5 * math.pi + (0.5 * math.pi) / (1.0 + r)
    for _ in range(8):
        fx = math.atan(r * x) + x - math.pi
        dfx = r / (1.0 + (r * x) ** 2) + 1.0
        x = min(max(x - fx / dfx, 0.5 * math.pi + 1e-6), math.pi - 1e-6)

    l_u = math.sqrt(1.0 + (r * x) ** 2)

    l_max = l_u / 2.0                 # GM_min = 2.0 (minimum stability margin)
    mu_max = min(max(l_max / (1.0 + l_max), 0.35), 0.90)

    l_min = max(0.35, l_u / 8.0)      # GM_max = 8.0 (avoid excessive offset)
    mu_min = min(mu_max - 0.05, max(0.25, l_min / (1.0 + l_min)))

    l_star = l_u / 3.2                # GM* = 3.2 (balanced pH dosing & offset)
    mu_auto = min(max(l_star / (1.0 + l_star), mu_min), mu_max)

    return {
        "mu_auto": round(mu_auto, 4),
        "mu_min": round(mu_min, 4),
        "mu_max": round(mu_max, 4),
        "ultimate_loop_gain": round(l_u, 4),
        "tau_over_theta": round(r, 4),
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

    Uses lag-aware positive cross-correlation across lags {0, 2, 4, 8, 12} so
    long pipe delays are not misclassified as negative-correlation disturbances,
    and recomputes all excitation metrics strictly on the final trimmed slice.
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
    # Clip single-sample cliff spikes (e.g., emergency/deadband valve shutoff 46%->0%)
    # so one step-off edge cannot dominate total excitation energy over a multi-step plateau.
    abs_du = np.abs(du)
    du_pos = abs_du[abs_du > 1e-4]
    du_cap = float(np.percentile(du_pos, 95)) * 1.5 if du_pos.size >= 10 else float("inf")
    du_rob = np.minimum(abs_du, du_cap)
    du2 = du_rob * du_rob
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

    # O(N) prefix sums
    p_u = np.concatenate(([0.0], np.cumsum(u_arr)))
    p_u2 = np.concatenate(([0.0], np.cumsum(u_arr * u_arr)))
    p_y = np.concatenate(([0.0], np.cumsum(y_arr)))
    p_y2 = np.concatenate(([0.0], np.cumsum(y_arr * y_arr)))
    p_du2 = np.concatenate(([0.0], np.cumsum(du2)))
    p_act = np.concatenate(([0.0], np.cumsum(act)))
    p_u_closed = np.concatenate(([0.0], np.cumsum((u_arr <= 0.2).astype(float))))

    # Lag-shifted u*y prefix sums to handle long transport delays accurately
    lags = [lag for lag in (0, 2, 4, 8, 12) if lag < max(1, min_w // 2) and lag < n]
    if not lags:
        lags = [0]
    p_uy_lags: list[tuple[int, np.ndarray]] = []
    for lag in lags:
        if lag == 0:
            prod = u_arr * y_arr
        else:
            u_shift = np.empty(n, dtype=float)
            u_shift[:lag] = u_arr[0]
            u_shift[lag:] = u_arr[:-lag]
            prod = u_shift * y_arr
        p_uy_lags.append((lag, np.concatenate(([0.0], np.cumsum(prod)))))

    has_other = False
    uo_arr: np.ndarray | None = None
    p_uo: np.ndarray | None = None
    p_uo2: np.ndarray | None = None
    p_uo_act: np.ndarray | None = None
    if u_other is not None:
        uo_cand = np.asarray(u_other, dtype=float).ravel()
        if len(uo_cand) == n:
            has_other = True
            uo_arr = uo_cand
            p_uo = np.concatenate(([0.0], np.cumsum(uo_cand)))
            p_uo2 = np.concatenate(([0.0], np.cumsum(uo_cand * uo_cand)))
            p_uo_act = np.concatenate(([0.0], np.cumsum((uo_cand > 0.5).astype(float))))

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
        y_std_w = np.sqrt(var_y)

        # Exact lag-shifted Pearson cross-correlation (bounded in [-1, 1], no shutoff mean bias)
        max_corr = np.full_like(u_std_w, -1.0)
        for lag, p_uy in p_uy_lags:
            w_eff = w - lag
            if w_eff < 10:
                continue
            s_u = p_u[ends - lag] - p_u[starts]
            s_u2 = p_u2[ends - lag] - p_u2[starts]
            s_y = p_y[ends] - p_y[starts + lag]
            s_y2 = p_y2[ends] - p_y2[starts + lag]
            s_uy = p_uy[ends] - p_uy[starts + lag]
            mu_u = s_u / w_eff
            mu_y = s_y / w_eff
            su = np.sqrt(np.maximum(s_u2 / w_eff - mu_u * mu_u, 0.0))
            sy = np.sqrt(np.maximum(s_y2 / w_eff - mu_y * mu_y, 0.0))
            corr_l = (s_uy / w_eff - mu_u * mu_y) / (su * sy + 1e-6)
            max_corr = np.maximum(max_corr, corr_l)

        sign_weight = np.where(max_corr > 0.05, 0.5 + 0.5 * np.minimum(max_corr, 1.0), 0.05)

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
        scores = density * np.power(np.maximum(energy_cov, 0.0), 0.75) * in_service

        if has_other and p_uo is not None and p_uo2 is not None and p_uo_act is not None:
            sum_uo = p_uo[ends] - p_uo[starts]
            sum_uo2 = p_uo2[ends] - p_uo2[starts]
            var_uo = np.maximum(sum_uo2 / w - (sum_uo / w) ** 2, 0.0)
            uo_std_w = np.sqrt(var_uo)
            uo_act_ratio = (p_uo_act[ends] - p_uo_act[starts]) / w
            purity = 1.0 / (
                1.0 + 8.0 * uo_act_ratio + 4.0 * uo_std_w / (u_std_w + 1e-3)
            )
            scores = scores * purity

        idx = int(np.argmax(scores))
        sc = float(scores[idx])
        if sc > best_score:
            best_score = sc
            best_s = int(starts[idx])
            best_e = int(ends[idx])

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

    # Recompute exact excitation statistics strictly on the final trimmed slice
    u_fin = u_arr[best_s:best_e]
    y_fin = y_arr[best_s:best_e]
    u_std = float(np.std(u_fin))
    y_std = float(np.std(y_fin))
    snr_y = float((y_std * y_std) / noise_var_y)
    act_ratio = float(np.mean(act[best_s:best_e])) if best_e > best_s else 0.0
    other_act = (
        float(np.mean(uo_arr[best_s:best_e] > 0.5))
        if (has_other and uo_arr is not None and best_e > best_s)
        else 0.0
    )

    is_sufficient = bool(snr_y >= 2.5 and u_std > 0.05 and act_ratio >= 0.05)
    warning: str | None = None
    if not is_sufficient:
        warning = (
            f"Weak excitation (SNR={snr_y:.1f}, u_std={u_std:.3f}, "
            f"active={act_ratio * 100:.1f}%); consider collecting more step moves."
        )
    elif has_other and other_act > 0.15:
        warning = f"Opposing valve active for {other_act * 100:.1f}% of selected window."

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
) -> tuple[int, float, float, float, bool]:
    """Variable-projection Output-Error (OE) delay, tau, and DC gain estimation.

    Orthogonalizes out the initial-condition decay a^(k - start) so mid-transient
    windows yield unbiased delay, tau, and gain estimates.

    Returns:
        (d_hat, tau_est, k_oe, best_mse, oe_fallback)
    """
    u_arr = np.asarray(u, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = int(len(y_arr))
    max_d = min(25, max(2, n // 8))
    common_start = max_d
    count = n - common_start
    if count < 20:
        return 4, 10.0, 0.08, 0.0, True

    y_slice = y_arr[common_start:]
    y_centered = y_slice - float(np.mean(y_slice))
    if float(np.dot(y_centered, y_centered)) <= 1e-12:
        return 4, 10.0, 0.08, 0.0, True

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
        return 4, 10.0, 0.08, 0.0, True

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
    return int(d_hat), float(tau_est), float(k_oe), float(best_mse), False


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


def _apply_1_minus_muM(x: list[float], d_hat: int, alpha: float, mu: float) -> list[float]:
    m = _apply_M(x, d_hat, alpha)
    return [xk - mu * mk for xk, mk in zip(x, m)]


def _apply_muM(x: list[float], d_hat: int, alpha: float, mu: float) -> list[float]:
    m = _apply_M(x, d_hat, alpha)
    return [mu * mk for mk in m]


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
    allow_integral: bool,
    mu: float = 1.0,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Build causal VRFT target & regressors for either PID (mu=1) or PD (M_mu)."""
    if allow_integral:
        u_1m = _apply_1_minus_muM(u, d_hat, alpha, 1.0)
        u_L = _apply_M(u_1m, d_hat, alpha)
        w = _apply_1_minus_muM(y, d_hat, alpha, 1.0)
        e_L = _apply_1_minus_muM(w, d_hat, alpha, 1.0)
        phi_P = e_L
        phi_I = [dt * val for val in _apply_Qd(w, d_hat, alpha)]
        phi_D = _apply_D_basis(e_L, dt, gamma)
        return u_L, phi_P, phi_I, phi_D

    # PD-VRFT with allowable offset: M_mu(z) = mu * M_1(z)
    u_1m = _apply_1_minus_muM(u, d_hat, alpha, mu)
    u_L = _apply_muM(u_1m, d_hat, alpha, mu)
    w = _apply_1_minus_muM(y, d_hat, alpha, mu)
    e_L = _apply_1_minus_muM(w, d_hat, alpha, mu)
    phi_P = e_L
    phi_I = [0.0] * len(y)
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


def _solve_box_qp(
    h_mat: np.ndarray,
    g_vec: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Exact small-dimension (2D or 3D) active-set box-constrained convex QP solver."""
    dim = int(len(lo))
    axis_choices: list[list[str]] = [
        ["FIX_LO"] if abs(hi[i] - lo[i]) <= 1e-12 else ["FREE", "FIX_LO", "FIX_HI"]
        for i in range(dim)
    ]

    best_theta: np.ndarray | None = None
    best_obj = float("inf")

    for combo in itertools.product(*axis_choices):
        theta = np.empty(dim, dtype=float)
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
            rhs = g_vec[free_idx].copy()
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
                theta[i] = min(max(float(th_f[loc]), float(lo[i])), float(hi[i]))

        obj = float(0.5 * (theta @ (h_mat @ theta)) - np.dot(g_vec, theta))
        if obj < best_obj:
            best_obj = obj
            best_theta = theta.copy()

    if best_theta is None:
        try:
            unc = np.linalg.solve(h_mat, g_vec)
        except np.linalg.LinAlgError:
            unc = np.zeros(dim, dtype=float)
        best_theta = np.clip(unc, lo, hi)
    return best_theta


def _solve_box_constrained_pid(
    phi_cols: list[list[float]],
    zeta_cols: list[list[float]],
    u_L: list[float],
    start: int,
    pid_bounds: list[tuple[float, float]],
    used_iv: bool,
    allow_integral: bool,
    d_reg_weight: float = 0.15,
) -> tuple[float, float, float, float, list[str]]:
    """Solve centered 2D (PD) or 3D (PID) box-constrained Optimal-IV / OLS QP.

    Frisch-Waugh-Lovell column centering eliminates any residual DC offset.
    Applies `d_reg_weight` consistently regardless of whether bounds are explicit.
    Returns (kp, ki, kd, fit_r2, notes).
    """
    notes: list[str] = []

    p_raw = np.column_stack([phi_cols[0][start:], phi_cols[1][start:], phi_cols[2][start:]])
    z_raw = np.column_stack([zeta_cols[0][start:], zeta_cols[1][start:], zeta_cols[2][start:]])
    u_raw = np.asarray(u_L[start:], dtype=float)

    # Frisch-Waugh-Lovell DC-offset elimination on post-burn regression rows
    p_full = p_raw - np.mean(p_raw, axis=0)
    z_full = z_raw - np.mean(z_raw, axis=0)
    u_vec = u_raw - float(np.mean(u_raw))

    active_cols = [0, 1, 2] if allow_integral else [0, 2]
    p_mat = p_full[:, active_cols]
    z_mat = z_full[:, active_cols]
    dim = len(active_cols)

    lo = np.array([pid_bounds[i][0] for i in active_cols], dtype=float)
    hi = np.array([pid_bounds[i][1] for i in active_cols], dtype=float)

    if not allow_integral:
        notes.append("Integral (I) OFF -> 2D PD Box-QP (Ki = 0).")

    if used_iv:
        m_mat = z_mat.T @ p_mat
        b_vec = z_mat.T @ u_vec
        ztz = z_mat.T @ z_mat
        w_scale = max(float(np.trace(ztz)) / float(dim), 1.0)
        w_mat = ztz + (1e-8 * w_scale) * np.eye(dim)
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

    h_scale = max(float(np.trace(h0)) / float(dim), 1.0)
    h_mat = 0.5 * (h0 + h0.T) + (1e-8 * h_scale) * np.eye(dim)

    # Consistent derivative noise-sensitivity regularization
    if d_reg_weight > 0.0:
        d_local = dim - 1  # Kd is always the last column in both [0, 2] and [0, 1, 2]
        h_mat[d_local, d_local] += float(d_reg_weight) * max(float(h_mat[0, 0]), h_scale)

    sol = _solve_box_qp(h_mat, g, lo, hi)
    if allow_integral:
        kp = min(max(float(sol[0]), float(pid_bounds[0][0])), float(pid_bounds[0][1]))
        ki = min(max(float(sol[1]), float(pid_bounds[1][0])), float(pid_bounds[1][1]))
        kd = min(max(float(sol[2]), float(pid_bounds[2][0])), float(pid_bounds[2][1]))
    else:
        kp = min(max(float(sol[0]), float(pid_bounds[0][0])), float(pid_bounds[0][1]))
        ki = 0.0
        kd = min(max(float(sol[1]), float(pid_bounds[2][0])), float(pid_bounds[2][1]))

    # Compute fit R^2 on centered post-burn VRFT equation
    theta_full = np.array([kp, ki, kd], dtype=float)
    err = u_vec - p_full @ theta_full
    sst = float(np.dot(u_vec, u_vec))
    sse = float(np.dot(err, err))
    fit_r2 = max(-1.0, min(1.0, 1.0 - (sse / sst) if sst > 1e-12 else 0.0))

    hit_bounds: list[str] = []
    for name, val, (l_v, h_v) in (
        ("Kp", kp, pid_bounds[0]),
        ("Ki", ki, pid_bounds[1]),
        ("Kd", kd, pid_bounds[2]),
    ):
        if not allow_integral and name == "Ki":
            continue
        if abs(h_v - l_v) <= 1e-12:
            continue
        if abs(val - l_v) <= 1e-6:
            hit_bounds.append(f"{name}@low({l_v:.4g})")
        elif abs(val - h_v) <= 1e-6:
            hit_bounds.append(f"{name}@high({h_v:.4g})")
    if hit_bounds:
        notes.append("Active bounds: " + ", ".join(hit_bounds) + ".")

    return kp, ki, kd, fit_r2, notes


class VRFTTuner:
    """Single-channel IV-VRFT tuner (assumes positive plant gain u -> y)."""

    def __init__(self, deriv_filter_alpha: float = 0.5, d_reg_weight: float = 0.15) -> None:
        self.deriv_filter_alpha = min(max(float(deriv_filter_alpha), 0.0), 0.9)
        self.d_reg_weight = max(0.0, float(d_reg_weight))

    def tune(
        self,
        u: np.ndarray | Sequence[float],
        y: np.ndarray | Sequence[float],
        dt: float,
        r: np.ndarray | Sequence[float] | None = None,
        u_other: np.ndarray | Sequence[float] | None = None,
        bounds: Sequence[Sequence[float]] | None = None,
        tau_m: float | None = None,
        pd_dc_gain: float | None = None,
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
        norm_bounds, bounds_echo = normalize_bounds(bounds)
        hl_low, hl_high = norm_bounds[3]
        notes: list[str] = []

        # Step 0: Lag-aware cross-channel PE segment selection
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
            u_raw_seg = u_arr[s_idx:e_idx]
            y_raw_seg = y_arr[s_idx:e_idx]
            r_raw_seg = r_arr[s_idx:e_idx] if r_arr is not None else None
            if excitation["warning"]:
                notes.append(str(excitation["warning"]))
            notes.append(
                f"PE [{excitation['start_time']:.1f}s–{excitation['end_time']:.1f}s] "
                f"({excitation['selected_samples']}/{n_total} pts, SNR={excitation['snr_y']:.1f})."
            )
        else:
            u_raw_seg = u_arr
            y_raw_seg = y_arr
            r_raw_seg = r_arr
            y_std_all = float(np.std(y_arr))
            u_std_all = float(np.std(u_arr))
            excitation = {
                "enabled": False,
                "selected_start": 0,
                "selected_end": n_total,
                "selected_samples": n_total,
                "total_samples": n_total,
                "start_time": 0.0,
                "end_time": round((n_total - 1) * dt, 3),
                "excitation_score": 0.0,
                "u_std": round(u_std_all, 4),
                "y_std": round(y_std_all, 4),
                "snr_y": 0.0,
                "active_ratio": 1.0,
                "other_active_ratio": 0.0,
                "is_sufficient": bool(u_std_all > 0.05 and y_std_all > 1e-3),
                "warning": None,
            }

        u_use = u_raw_seg.tolist()
        y_use = y_raw_seg.tolist()
        n = len(y_use)

        # Step 1: Variable-projection OE delay/tau/gain identification
        d_hat, tau_est, k_oe, _, oe_fallback = _estimate_delay_and_arx(u_use, y_use, dt)
        dead_time_est = d_hat * dt

        # Step 2: Reference model M(z) (PID: M_1) or M_mu(z) = mu * M_1(z) (PD)
        mu_info = compute_pd_mu_bounds(tau_est, dead_time_est)
        if allow_integral:
            mu_used = 1.0
            pd_dc_gain_out: float | None = None
            pd_offset_pct: float | None = None
            pd_safe_range: list[float] | None = None
            if tau_m is None:
                tau_m_used = max(1.6 * dead_time_est, 0.55 * tau_est, 2.0 * dt)
                notes.append(f"Auto PID tau_m = {tau_m_used:.2f}s.")
            else:
                min_safe = max(0.85 * dead_time_est, 1.5 * dt)
                tau_m_used = max(float(tau_m), min_safe)
                if float(tau_m) < min_safe:
                    notes.append(f"tau_m clamped to {tau_m_used:.2f}s for delay ({dead_time_est:.2f}s).")
        else:
            mu_min, mu_max, mu_auto = mu_info["mu_min"], mu_info["mu_max"], mu_info["mu_auto"]
            if pd_dc_gain is None:
                mu_used = mu_auto
                notes.append(
                    f"Auto PD mu={mu_used:.3f} (offset {(1.0-mu_used)*100:.1f}%, "
                    f"safe [{mu_min:.3f}, {mu_max:.3f}] from tau/theta={mu_info['tau_over_theta']:.2f})."
                )
            else:
                req_mu = float(pd_dc_gain)
                mu_used = min(max(req_mu, mu_min), mu_max)
                if abs(mu_used - req_mu) > 1e-6:
                    notes.append(
                        f"Requested mu={req_mu:.3f} clamped to safe range [{mu_min:.3f}, {mu_max:.3f}]."
                    )
            pd_dc_gain_out = round(mu_used, 4)
            pd_offset_pct = round((1.0 - mu_used) * 100.0, 2)
            pd_safe_range = [mu_min, mu_max]

            if tau_m is None:
                # Pole-zero matched PD closed-loop time constant with delay safety floor
                tau_m_used = max((1.0 - mu_used) * tau_est, 0.95 * dead_time_est, 2.0 * dt)
                notes.append(f"Auto PD tau_m = {tau_m_used:.2f}s = max((1-mu)*tau, 0.95*theta).")
            else:
                min_safe = max(0.85 * dead_time_est, 1.5 * dt)
                tau_m_used = max(float(tau_m), min_safe)
                if float(tau_m) < min_safe:
                    notes.append(f"tau_m clamped to {tau_m_used:.2f}s for delay ({dead_time_est:.2f}s).")

        alpha = math.exp(-dt / tau_m_used)

        # Step 3: Remove DC offset BEFORE causal VRFT prefiltering
        u_dm = (u_raw_seg - float(np.mean(u_raw_seg))).tolist()
        y_dm = (y_raw_seg - float(np.mean(y_raw_seg))).tolist()
        r_dm = (r_raw_seg - float(np.mean(r_raw_seg))).tolist() if r_raw_seg is not None else None

        u_L, phi_P, phi_I, phi_D = _build_vrft_regressors(
            u_dm, y_dm, dt, d_hat, alpha, gamma, allow_integral=allow_integral, mu=mu_used
        )
        phi_cols = [phi_P, phi_I, phi_D]

        # Step 4: Instrumental variables from de-meaned setpoint r (when varying)
        used_iv = False
        y_hat = _build_iv_signal(r_dm, y_dm, dt, d_hat) if r_dm is not None else None
        if y_hat is not None:
            _, zeta_P, zeta_I, zeta_D = _build_vrft_regressors(
                u_dm, y_hat, dt, d_hat, alpha, gamma, allow_integral=allow_integral, mu=mu_used
            )
            zeta_cols = [zeta_P, zeta_I, zeta_D]
            used_iv = True
        else:
            zeta_cols = phi_cols
            notes.append("No varying r provided; used OLS VRFT.")

        # Step 5: Trim filter burn-in and solve centered 2D (PD) or 3D (PID) Box-QP
        burn = max(18, 3 * d_hat, int(round(2.5 * tau_m_used / dt)))
        burn = min(burn, max(10, n // 4))

        kp, ki, kd, fit_r2, solve_notes = _solve_box_constrained_pid(
            phi_cols=phi_cols,
            zeta_cols=zeta_cols,
            u_L=u_L,
            start=burn,
            pid_bounds=norm_bounds[:3],
            used_iv=used_iv,
            allow_integral=allow_integral,
            d_reg_weight=self.d_reg_weight,
        )
        notes.extend(solve_notes)

        # Step 6: Honest DC gain K_hat & Output High Limit sizing (no open-loop simulation)
        ki_lo, ki_hi = norm_bounds[1]
        ki_interior = (ki_lo + 1e-6) < ki < (ki_hi - 1e-6)
        if allow_integral and ki > 1e-5 and ki_interior:
            k_vrft = 1.0 / max(ki * (tau_m_used + dead_time_est), 1e-6)
            if 1e-4 <= k_vrft <= 50.0 and 1e-4 <= k_oe <= 50.0:
                k_est = 0.6 * k_vrft + 0.4 * k_oe
                k_source = "vrft_oe_blend"
            elif 1e-4 <= k_oe <= 50.0:
                k_est = k_oe
                k_source = "oe_only"
            else:
                k_est = min(max(k_vrft, 1e-4), 50.0)
                k_source = "vrft_only"
        else:
            k_est = min(max(k_oe, 1e-4), 50.0)
            k_source = "oe_only"
            if allow_integral and not ki_interior:
                notes.append("Ki hit a constraint bound; used K_oe directly for HighLimit sizing.")

        u_data_p98 = _percentile(u_use, 0.98)
        delta_y_design = max(float(np.max(y_raw_seg) - np.min(y_raw_seg)) + 0.8, 2.5)
        u_ss_design = delta_y_design / max(k_est, 1e-4)

        raw_high = max(hl_low, min(u_ss_design * 1.15, 100.0), u_data_p98 * 1.10)
        output_high_limit = round(min(hl_high, max(hl_low, raw_high)), 1)
        if output_high_limit < output_low_limit:
            output_high_limit = round(output_low_limit, 1)

        # Step 7: Quality gatekeeper
        invalid_reasons: list[str] = []
        if oe_fallback:
            invalid_reasons.append("OE delay/gain identification fell back to default parameters.")
        if not excitation["is_sufficient"]:
            invalid_reasons.append("Insufficient persistent excitation in selected segment.")
        r2_min = 0.30 if not allow_integral else 0.40
        if fit_r2 < r2_min:
            invalid_reasons.append(f"VRFT fit R² ({fit_r2:.3f}) below threshold ({r2_min:.2f}).")
        is_valid = len(invalid_reasons) == 0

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
            is_valid=is_valid,
            invalid_reasons=invalid_reasons,
            pd_dc_gain=pd_dc_gain_out,
            pd_allowable_offset_pct=pd_offset_pct,
            pd_dc_gain_safe_range=pd_safe_range,
            ultimate_loop_gain=mu_info["ultimate_loop_gain"],
            k_source=k_source,
            u_data_p98=round(u_data_p98, 2),
            bounds_applied=bounds_echo,
            excitation=excitation,
            notes=notes,
        )


class DualVRFTTuner:
    """Dual-side Acid-Base pH VRFT Tuner."""

    def __init__(self, deriv_filter_alpha: float = 0.5, d_reg_weight: float = 0.15) -> None:
        self._single = VRFTTuner(
            deriv_filter_alpha=deriv_filter_alpha,
            d_reg_weight=d_reg_weight,
        )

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
        pd_dc_gain_acid: float | None = None,
        pd_dc_gain_base: float | None = None,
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

        # Acid channel: NEGATIVE gain on pH -> flip y_acid = 14 - y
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
            pd_dc_gain=pd_dc_gain_acid,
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
            pd_dc_gain=pd_dc_gain_base,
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
    pd_dc_gain_acid: float | None = None,
    pd_dc_gain_base: float | None = None,
    allow_integral_acid: bool | None = None,
    allow_integral_base: bool | None = None,
    select_excited_window: bool = True,
    min_window_samples: int = 80,
    deriv_filter_alpha: float = 0.5,
    d_reg_weight: float = 0.15,
) -> dict[str, Any]:
    """Direct functional Python API for Dual-Side Acid-Base pH PD/PID-VRFT tuning."""
    norm_pairs, _ = normalize_dual_bounds(bounds)
    allow_i_a = (norm_pairs[1][1] > 0.0) if allow_integral_acid is None else bool(allow_integral_acid)
    allow_i_b = (norm_pairs[5][1] > 0.0) if allow_integral_base is None else bool(allow_integral_base)

    tuner = DualVRFTTuner(
        deriv_filter_alpha=deriv_filter_alpha,
        d_reg_weight=d_reg_weight,
    )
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
        pd_dc_gain_acid=pd_dc_gain_acid,
        pd_dc_gain_base=pd_dc_gain_base,
        allow_integral_acid=allow_i_a,
        allow_integral_base=allow_i_b,
        select_excited_window=select_excited_window,
        min_window_samples=min_window_samples,
    )

    def _pack(ch: VRFTResult) -> dict[str, Any]:
        return {
            "kp": ch.kp,
            "ki": ch.ki,
            "kd": ch.kd,
            "output_high_limit": ch.output_high_limit,
            "output_low_limit": ch.output_low_limit,
            "allow_integral": ch.allow_integral,
            "is_valid": ch.is_valid,
            "invalid_reasons": ch.invalid_reasons,
            "pd_dc_gain": ch.pd_dc_gain,
            "pd_allowable_offset_pct": ch.pd_allowable_offset_pct,
            "pd_dc_gain_safe_range": ch.pd_dc_gain_safe_range,
            "excitation": ch.excitation,
            "diagnostics": ch.to_dict(),
        }

    return {
        "acid": _pack(res.acid),
        "base": _pack(res.base),
        "sp_acid": res.sp_acid,
        "sp_base": res.sp_base,
        "bounds_applied": res.bounds_applied,
    }
