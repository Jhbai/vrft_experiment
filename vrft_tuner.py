"""Closed-loop Instrumental-Variable Virtual Reference Feedback Tuning (IV-VRFT)
for PID parameters and Controller Output High Limit on unknown delayed FOPDT plants.

Uses only the closed-loop dataset (r, y, u, dt) — never peeks at true plant parameters.
Pure Python standard library implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any


@dataclass
class VRFTResult:
    """Optimized PID parameters, Output High Limit, and VRFT diagnostics."""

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
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [list(matrix[i]) + [float(rhs[i])] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix in linear solver.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * min(max(q, 0.0), 1.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat_vec_mul(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [_dot(row, vec) for row in mat]


def _estimate_delay_and_arx(
    u: list[float], y: list[float], dt: float
) -> tuple[int, float, float, float]:
    """Estimate integer input-output delay, time constant, and DC gain.

    Uses variable-projection Output-Error (OE) identification exploiting the
    commutativity of the first-order filter and integer transport delay:
        f_a[k] = a * f_a[k - 1] + u[k]
        y[k]   = b * f_a[k - d] + c + noise
    """
    n = len(y)
    max_d = min(25, max(2, n // 8))
    common_start = max_d
    count = n - common_start
    if count < 20:
        return 4, 10.0, 1.0, 0.0

    y_slice = y[common_start:]
    y_mean = sum(y_slice) / float(count)
    y_centered = [yk - y_mean for yk in y_slice]
    y_var = sum(dy * dy for dy in y_centered)
    if y_var <= 1e-12:
        return 4, 10.0, 1.0, 0.0

    def _eval_tau_for_delay(tau_cand: float, d: int) -> tuple[float, float, float]:
        a = math.exp(-dt / max(tau_cand, 1e-6))
        f_prev = 0.0 if abs(y[0]) < 2.0 else (u[0] / max(1.0 - a, 1e-4))
        f_a = [0.0] * n
        for k in range(n):
            f_prev = a * f_prev + u[k]
            f_a[k] = f_prev
        f_slice = f_a[common_start - d : n - d]
        f_mean = sum(f_slice) / float(count)
        f_var = 0.0
        cov = 0.0
        for fk, dy in zip(f_slice, y_centered):
            df = fk - f_mean
            f_var += df * df
            cov += df * dy
        if f_var <= 1e-12 or cov <= 0.0:
            return float("inf"), a, 0.0
        b_hat = cov / f_var
        sse = max(0.0, y_var - (cov * cov) / f_var)
        return sse / float(count), a, b_hat

    # Coarse log-spaced grid over tau in [2.0, 28.0] s, scanning all delays d
    best: tuple[float, int, float, float, float] | None = None
    n_grid = 30
    tau_lo_grid = 2.0
    tau_hi_grid = 28.0
    for i in range(n_grid):
        tau = tau_lo_grid * ((tau_hi_grid / tau_lo_grid) ** (i / float(n_grid - 1)))
        a = math.exp(-dt / max(tau, 1e-6))
        f_prev = 0.0 if abs(y[0]) < 2.0 else (u[0] / max(1.0 - a, 1e-4))
        f_a = [0.0] * n
        for k in range(n):
            f_prev = a * f_prev + u[k]
            f_a[k] = f_prev

        for d in range(1, max_d + 1):
            f_slice = f_a[common_start - d : n - d]
            f_mean = sum(f_slice) / float(count)
            f_var = 0.0
            cov = 0.0
            for fk, dy in zip(f_slice, y_centered):
                df = fk - f_mean
                f_var += df * df
                cov += df * dy
            if f_var <= 1e-12 or cov <= 0.0:
                continue
            b_hat = cov / f_var
            sse = max(0.0, y_var - (cov * cov) / f_var)
            mse = sse / float(count)
            if best is None or mse < best[0]:
                best = (mse, d, a, b_hat, tau)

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
        hi = min(60.0, tau_best * 1.3)
        x1 = hi - inv_phi * (hi - lo)
        x2 = lo + inv_phi * (hi - lo)
        m1, a1, b1 = _eval_tau_for_delay(x1, d_cand)
        m2, a2, b2 = _eval_tau_for_delay(x2, d_cand)
        cand_best = (
            (m1, d_cand, a1, b1, x1) if m1 < m2 else (m2, d_cand, a2, b2, x2)
        )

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
    tau_est = min(max(tau_best, dt), 100.0)
    k_oe = b_hat / (1.0 - a_safe) if (1.0 - a_safe) > 1e-4 else 1.0
    k_oe = min(max(k_oe, 0.1), 20.0)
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
    """Predict noise-free plant output y_hat purely from setpoint r (Laguerre/LPF basis)."""
    n = len(y)
    if len(r) != n or n < 30:
        return None
    r_mean = sum(r) / float(n)
    r_var = sum((val - r_mean) ** 2 for val in r) / float(n)
    if r_var < 1e-4:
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
    features: list[list[float]] = [[1.0] * n]

    r0 = r[0]
    for tj in tau_grid:
        a_j = math.exp(-dt / max(tj, 1e-6))
        one_m_aj = 1.0 - a_j
        col = [0.0] * n
        prev = r0
        for k in range(n):
            idx = k - d_hat
            rk = r[idx] if idx >= 0 else r0
            cur = a_j * prev + one_m_aj * rk
            col[k] = cur
            prev = cur
        features.append(col)

    # Ridge-regularized OLS predicting y from r-only features
    xtx = [[0.0] * m for _ in range(m)]
    xty = [0.0] * m
    for k in range(n):
        yk = y[k]
        for i in range(m):
            fi = features[i][k]
            xty[i] += fi * yk
            for j in range(i, m):
                xtx[i][j] += fi * features[j][k]
    for i in range(m):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        xtx[i][i] += 1e-2

    try:
        weights = _solve_linear_system(xtx, xty)
    except ValueError:
        return None

    y_hat = [0.0] * n
    for k in range(n):
        s = 0.0
        for i in range(m):
            s += weights[i] * features[i][k]
        y_hat[k] = s
    return y_hat


def _solve_subset_iv(
    phi_cols: list[list[float]],
    zeta_cols: list[list[float]],
    u_L: list[float],
    start: int,
    active: tuple[int, ...],
    ridge: float = 1e-6,
) -> list[float] | None:
    """Solve (Z^T Phi + ridge I) theta = Z^T u_L on active indices."""
    m = len(active)
    mat = [[0.0] * m for _ in range(m)]
    rhs = [0.0] * m
    n = len(u_L)

    for i_loc, i_col in enumerate(active):
        zi = zeta_cols[i_col]
        rhs[i_loc] = sum(zi[k] * u_L[k] for k in range(start, n))
        for j_loc, j_col in enumerate(active):
            pj = phi_cols[j_col]
            mat[i_loc][j_loc] = sum(zi[k] * pj[k] for k in range(start, n))

    for i_loc in range(m):
        mat[i_loc][i_loc] += ridge

    try:
        sub_theta = _solve_linear_system(mat, rhs)
    except ValueError:
        return None

    full = [0.0, 0.0, 0.0]
    for i_loc, i_col in enumerate(active):
        full[i_col] = sub_theta[i_loc]
    return full


def _eval_residual_sse(
    phi_cols: list[list[float]],
    u_L: list[float],
    start: int,
    theta: list[float],
) -> float:
    sse = 0.0
    p0, p1, p2 = phi_cols
    t0, t1, t2 = theta
    for k in range(start, len(u_L)):
        pred = t0 * p0[k] + t1 * p1[k] + t2 * p2[k]
        err = u_L[k] - pred
        sse += err * err
    return sse


def _solve_constrained_pid(
    phi_cols: list[list[float]],
    zeta_cols: list[list[float]],
    u_L: list[float],
    start: int,
    d_hat: int,
    dt: float,
    allow_derivative: bool = True,
) -> tuple[float, float, float, list[str]]:
    """Solve non-negative PID (or PI) parameters with dead-time derivative guard."""
    notes: list[str] = []
    candidate_subsets: list[tuple[int, ...]] = (
        [(0, 1, 2), (0, 1), (1, 2), (1,)] if allow_derivative else [(0, 1), (1,)]
    )

    best_theta: list[float] | None = None
    best_sse = float("inf")

    for active in candidate_subsets:
        sol = _solve_subset_iv(phi_cols, zeta_cols, u_L, start, active)
        if sol is None:
            continue
        kp, ki, kd = sol
        if kp >= -1e-9 and ki > 1e-5 and kd >= -1e-9:
            clamped = [max(0.0, kp), max(1e-5, ki), max(0.0, kd)]
            sse = _eval_residual_sse(phi_cols, u_L, start, clamped)
            if sse < best_sse:
                best_sse = sse
                best_theta = clamped

    if best_theta is None:
        # Fallback to OLS PI if IV sign was disturbed by excessive noise
        notes.append("IV solution violated positivity; fell back to OLS PI.")
        sol = _solve_subset_iv(phi_cols, phi_cols, u_L, start, (0, 1), ridge=1e-4)
        if sol is not None and sol[1] > 1e-5:
            best_theta = [max(0.05, sol[0]), max(1e-5, sol[1]), 0.0]
        else:
            best_theta = [0.4, 0.05, 0.0]

    kp, ki, kd = best_theta

    # Dead-time derivative guard: prevent noisy derivative amplification
    dead_time_est = d_hat * dt
    if allow_derivative and kp > 0.0 and kd > 0.75 * kp * dead_time_est:
        kd_cap = 0.75 * kp * dead_time_est
        # Re-solve (Kp, Ki) with fixed kd = kd_cap
        u_adj = [u_L[k] - kd_cap * phi_cols[2][k] for k in range(len(u_L))]
        sol_pi = _solve_subset_iv(phi_cols, zeta_cols, u_adj, start, (0, 1))
        if sol_pi is not None and sol_pi[0] >= 0.0 and sol_pi[1] > 1e-5:
            kp, ki = sol_pi[0], sol_pi[1]
            kd = min(kd_cap, 0.75 * kp * dead_time_est)
        else:
            kd = kd_cap
        notes.append(f"Derivative gain capped at {kd:.4f} for pipe-delay robustness.")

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
    if n == 0:
        return 0.0
    if r is None or len(r) != n:
        return 0.0

    integral = 0.0
    prev_e = 0.0
    prev_d = 0.0
    u_vals: list[float] = []
    for k in range(n):
        e = r[k] - y[k]
        raw_d = 0.0 if k == 0 else (e - prev_e) / dt
        d_f = gamma * prev_d + (1.0 - gamma) * raw_d
        integral = min(max(integral + ki * dt * e, 0.0), 120.0)
        u_val = min(max(kp * e + integral + kd * d_f, 0.0), 120.0)
        u_vals.append(u_val)
        prev_e = e
        prev_d = d_f
    return _percentile(u_vals, 0.98)


class VRFTTuner:
    """Instrumental-Variable VRFT tuner for PID + Output High Limit."""

    def __init__(self, deriv_filter_alpha: float = 0.5) -> None:
        self.deriv_filter_alpha = min(max(float(deriv_filter_alpha), 0.0), 0.9)

    def tune(
        self,
        u: list[float],
        y: list[float],
        dt: float,
        r: list[float] | None = None,
        tau_m: float | None = None,
        target_max_sp: float | None = None,
        output_low_limit: float = 0.0,
        allow_derivative: bool = True,
    ) -> VRFTResult:
        """Compute optimal PID parameters and Output High Limit from closed-loop data."""
        n = len(y)
        if len(u) != n or n < 50:
            raise ValueError(
                "Need matching u and y arrays with at least 50 closed-loop samples."
            )
        dt = max(float(dt), 1e-4)
        gamma = self.deriv_filter_alpha
        notes: list[str] = []

        # Step 1: Data-driven ARX delay and rough process time-constant/gain estimation
        d_hat, tau_est, k_arx, _ = _estimate_delay_and_arx(u, y, dt)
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
                    f"({dead_time_est:.2f} s); softly clamped to {tau_m_used:.2f} s."
                )
            else:
                tau_m_used = tau_m_req

        alpha = math.exp(-dt / tau_m_used)

        # Step 3: Exact causal VRFT prefiltering
        u_L, phi_P, phi_I, phi_D = _build_vrft_regressors(
            u, y, dt, d_hat, alpha, gamma
        )
        phi_cols = [phi_P, phi_I, phi_D]

        # Step 4: Closed-loop noise-free instrumental variables from setpoint r
        used_iv = False
        y_hat = _build_iv_signal(r, y, dt, d_hat) if r is not None else None
        if y_hat is not None:
            _, zeta_P, zeta_I, zeta_D = _build_vrft_regressors(
                u, y_hat, dt, d_hat, alpha, gamma
            )
            zeta_cols = [zeta_P, zeta_I, zeta_D]
            used_iv = True
        else:
            zeta_cols = phi_cols
            notes.append("Setpoint r unavailable or constant; used OLS VRFT.")

        # Step 5: Trim filter burn-in and solve constrained IV-VRFT
        burn = max(20, 4 * d_hat, int(round(3.0 * tau_m_used / dt)))
        burn = min(burn, n // 4)

        kp, ki, kd, solve_notes = _solve_constrained_pid(
            phi_cols=phi_cols,
            zeta_cols=zeta_cols,
            u_L=u_L,
            start=burn,
            d_hat=d_hat,
            dt=dt,
            allow_derivative=allow_derivative,
        )
        notes.extend(solve_notes)

        # Step 6: Compute VRFT fit R^2 on post-burn window
        u_eval = u_L[burn:]
        u_mean = sum(u_eval) / max(len(u_eval), 1)
        sst = sum((val - u_mean) ** 2 for val in u_eval)
        sse = _eval_residual_sse(phi_cols, u_L, burn, [kp, ki, kd])
        fit_r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        fit_r2 = max(-1.0, min(1.0, fit_r2))

        # Step 7: Data-driven Controller Output High Limit optimization
        k_vrft = 1.0 / max(ki * (tau_m_used + dead_time_est), 1e-6)
        if 0.1 <= k_vrft <= 20.0 and 0.1 <= k_arx <= 20.0:
            k_est = 0.6 * k_vrft + 0.4 * k_arx
        elif 0.1 <= k_arx <= 20.0:
            k_est = k_arx
        else:
            k_est = min(max(k_vrft, 0.1), 20.0)

        max_ref = max(r) if (r is not None and len(r) == n) else max(y)
        max_sp_used = float(target_max_sp) if target_max_sp is not None else max(max_ref, 70.0)
        u_ss_max = max_sp_used / max(k_est, 1e-4)

        u_data_p98 = _percentile(u, 0.98)
        u_vrft_p98 = _simulate_vrft_control_percentile(
            r, y, dt, kp, ki, kd, gamma
        )
        delta_r = 0.45 * max_sp_used

        u_min_safe = u_ss_max * 1.25
        u_peak_ref = max(u_vrft_p98 * 1.10, u_data_p98 * 1.05, u_ss_max + 0.55 * kp * delta_r)
        u_cap = min(u_peak_ref, u_ss_max * 1.55)
        raw_high_limit = max(35.0, u_min_safe, u_cap)
        output_high_limit = round(min(100.0, max(output_low_limit + 10.0, raw_high_limit)), 1)

        if u_ss_max > 100.0:
            notes.append(
                f"Estimated steady-state valve ({u_ss_max:.1f}%) exceeds 100% at SP={max_sp_used:.1f}; "
                "high limit set to 100.0%."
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
            notes=notes,
        )
