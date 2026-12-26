"""Discrete PID Controller with filtered derivative, Output High/Low Limits,
anti-windup protection, and closed-loop runner connecting to ProcessGymEnv.

Pure Python standard library implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass
class PIDConfig:
    """Configuration for the discrete PID controller."""

    kp: float
    ki: float
    kd: float
    dt: float = 0.5
    output_low_limit: float = 0.0
    output_high_limit: float = 100.0
    deriv_filter_alpha: float = 0.5  # gamma in [0, 1); matches VRFT basis filter

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PIDController:
    """Discrete PID controller with filtered derivative and clamping anti-windup.

    Derivative basis filter matches the VRFT parameterization:
        D(z) = Kd * (1 - gamma) * (1 - z^-1) / (dt * (1 - gamma * z^-1))
    """

    def __init__(self, config: PIDConfig) -> None:
        self.config = PIDConfig(**asdict(config))
        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._prev_deriv: float = 0.0
        self._initialized: bool = False
        self._last_output: float = 0.0
        self._last_p: float = 0.0
        self._last_d: float = 0.0

    def reset(self, initial_output: float = 0.0) -> None:
        low = self.config.output_low_limit
        high = self.config.output_high_limit
        clamped = min(max(float(initial_output), low), high)
        self._integral = clamped
        self._prev_error = 0.0
        self._prev_deriv = 0.0
        self._initialized = False
        self._last_output = clamped
        self._last_p = 0.0
        self._last_d = 0.0

    def update_params(
        self,
        kp: float | None = None,
        ki: float | None = None,
        kd: float | None = None,
        output_high_limit: float | None = None,
        output_low_limit: float | None = None,
        deriv_filter_alpha: float | None = None,
        bumpless: bool = True,
    ) -> None:
        """Update controller gains/limits with optional bumpless transfer."""
        prev_u = self._last_output
        prev_e = self._prev_error

        if kp is not None:
            self.config.kp = max(0.0, float(kp))
        if ki is not None:
            self.config.ki = max(0.0, float(ki))
        if kd is not None:
            self.config.kd = max(0.0, float(kd))
        if output_low_limit is not None:
            self.config.output_low_limit = float(output_low_limit)
        if output_high_limit is not None:
            self.config.output_high_limit = float(output_high_limit)
        if deriv_filter_alpha is not None:
            self.config.deriv_filter_alpha = min(
                max(float(deriv_filter_alpha), 0.0), 0.95
            )

        if self.config.output_high_limit < self.config.output_low_limit:
            self.config.output_high_limit = self.config.output_low_limit

        low = self.config.output_low_limit
        high = self.config.output_high_limit

        if self.config.ki <= 0.0:
            self._integral = 0.0
        elif bumpless and self._initialized:
            new_p = self.config.kp * prev_e
            new_d = self.config.kd * self._prev_deriv
            target_i = prev_u - new_p - new_d
            self._integral = min(max(target_i, low), high)
        else:
            self._integral = min(max(self._integral, low), high)

    def sync_manual_output(self, manual_u: float, error: float = 0.0) -> None:
        """Track manual open-loop valve opening for bumpless auto transfer."""
        low = self.config.output_low_limit
        high = self.config.output_high_limit
        u_clamped = min(max(float(manual_u), low), high)
        self._last_output = u_clamped
        self._prev_error = float(error)
        self._prev_deriv = 0.0
        if self.config.ki <= 0.0:
            self._integral = 0.0
        else:
            self._integral = min(max(u_clamped - self.config.kp * error, low), high)
        self._initialized = True

    def compute(self, setpoint: float, measurement: float) -> dict[str, Any]:
        """Compute valve opening command u[k] from setpoint and PV measurement."""
        cfg = self.config
        dt = max(cfg.dt, 1e-6)
        low = cfg.output_low_limit
        high = cfg.output_high_limit
        gamma = min(max(cfg.deriv_filter_alpha, 0.0), 0.95)

        error = float(setpoint) - float(measurement)
        p_term = cfg.kp * error

        if not self._initialized:
            raw_d = 0.0
            self._initialized = True
        else:
            raw_d = (error - self._prev_error) / dt

        d_filt = gamma * self._prev_deriv + (1.0 - gamma) * raw_d
        d_term = cfg.kd * d_filt

        if cfg.ki <= 0.0:
            # Pure PD mode when integral switch is OFF
            self._integral = 0.0
            cand_integral = 0.0
            u_raw = p_term + d_term
        else:
            cand_integral = self._integral + cfg.ki * dt * error
            u_raw = p_term + cand_integral + d_term

            # Conditional integration anti-windup + integral state clamping
            saturating_high = (u_raw > high + 1e-9) and (error > 0.0)
            saturating_low = (u_raw < low - 1e-9) and (error < 0.0)
            if not saturating_high and not saturating_low:
                self._integral = min(max(cand_integral, low), high)
            else:
                self._integral = min(max(self._integral, low), high)

        # Recompute final output with accepted integral state
        u_final_raw = p_term + self._integral + d_term
        u_final = min(max(u_final_raw, low), high)

        saturated_high = u_raw > high + 1e-9
        saturated_low = u_raw < low - 1e-9

        self._prev_error = error
        self._prev_deriv = d_filt
        self._last_output = u_final
        self._last_p = p_term
        self._last_d = d_term

        return {
            "u": u_final,
            "u_raw": u_raw,
            "error": error,
            "p_term": p_term,
            "i_term": self._integral,
            "d_term": d_term,
            "saturated_high": saturated_high,
            "saturated_low": saturated_low,
            "output_high_limit": high,
            "output_low_limit": low,
        }


def compute_trajectory_kpis(
    t: list[float],
    sp: list[float],
    y: list[float],
    u: list[float],
    saturated_high: list[bool],
    dt: float,
) -> dict[str, Any]:
    """Compute closed-loop tracking KPIs for a simulation trajectory."""
    n = len(y)
    if n == 0:
        return {
            "iae": 0.0,
            "ise": 0.0,
            "rmse": 0.0,
            "max_overshoot_pct": 0.0,
            "settling_time": None,
            "saturation_pct": 0.0,
            "saturation_hits": 0,
            "max_u": 0.0,
            "mean_abs_err": 0.0,
        }

    iae = 0.0
    ise = 0.0
    sat_hits = 0
    max_u = -1e18

    for k in range(n):
        e = sp[k] - y[k]
        iae += abs(e) * dt
        ise += (e * e) * dt
        if saturated_high[k]:
            sat_hits += 1
        if u[k] > max_u:
            max_u = u[k]

    rmse = math.sqrt((ise / max(n * dt, dt)))
    mean_abs_err = iae / max(n * dt, dt)
    saturation_pct = 100.0 * sat_hits / float(n)

    # Compute max overshoot percentage relative to each step transition
    max_os_pct = 0.0
    settling_times: list[float] = []
    seg_start = 0
    while seg_start < n:
        target = sp[seg_start]
        seg_end = seg_start + 1
        while seg_end < n and abs(sp[seg_end] - target) < 1e-6:
            seg_end += 1

        seg_len = seg_end - seg_start
        if seg_len >= 6:
            y0 = y[seg_start - 1] if seg_start > 0 else 0.0
            delta = target - y0
            if abs(delta) >= 5.0:
                if delta > 0:
                    peak = max(y[seg_start:seg_end])
                    os_val = max(0.0, peak - target)
                else:
                    trough = min(y[seg_start:seg_end])
                    os_val = max(0.0, target - trough)
                os_pct = 100.0 * os_val / abs(delta)
                if os_pct > max_os_pct:
                    max_os_pct = os_pct

                band = max(0.05 * abs(delta), 1.5)
                # Last sample outside band within this segment
                last_out = None
                for idx in range(seg_start, seg_end):
                    if abs(y[idx] - target) > band:
                        last_out = idx
                if last_out is None:
                    settling_times.append(0.0)
                elif last_out < seg_end - 1:
                    settling_times.append((last_out - seg_start + 1) * dt)

        seg_start = seg_end

    avg_settling = (
        round(sum(settling_times) / len(settling_times), 2)
        if settling_times
        else None
    )

    return {
        "iae": round(iae, 2),
        "ise": round(ise, 2),
        "rmse": round(rmse, 3),
        "mean_abs_err": round(mean_abs_err, 3),
        "max_overshoot_pct": round(max_os_pct, 2),
        "settling_time": avg_settling,
        "saturation_pct": round(saturation_pct, 2),
        "saturation_hits": sat_hits,
        "max_u": round(max_u, 2),
    }


class ClosedLoopRunner:
    """Connects a PIDController with a ProcessGymEnv for closed-loop execution."""

    def __init__(self, env: Any, controller: PIDController) -> None:
        self.env = env
        self.controller = controller
        self._current_y: float = 0.0

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 0.0,
        initial_u: float = 0.0,
    ) -> float:
        obs, _ = self.env.reset(
            seed=seed, initial_y=initial_y, initial_u=initial_u
        )
        self.controller.reset(initial_output=initial_u)
        self._current_y = obs
        return obs

    def step(
        self,
        setpoint: float,
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
        noise_std_override: float | None = None,
    ) -> dict[str, Any]:
        """Run one closed-loop control + delayed plant reaction step."""
        y_prev = self._current_y
        ctrl = self.controller.compute(setpoint=setpoint, measurement=y_prev)
        next_obs, _, _, _, info = self.env.step(
            action=ctrl["u"],
            disturbance=disturbance,
            auto_disturbance=auto_disturbance,
            disturbance_scale=disturbance_scale,
            add_noise=add_noise,
            noise_std_override=noise_std_override,
        )
        self._current_y = next_obs

        return {
            "t": round(info["t"], 4),
            "step": info["step"],
            "sp": round(float(setpoint), 4),
            "y": round(next_obs, 4),
            "y_clean": round(info["y_clean"], 4),
            "y_prev": round(y_prev, 4),
            "u": round(ctrl["u"], 4),
            "u_raw": round(ctrl["u_raw"], 4),
            "u_delayed": round(info["u_delayed"], 4),
            "disturbance": round(info["disturbance"], 4),
            "error": round(ctrl["error"], 4),
            "p_term": round(ctrl["p_term"], 4),
            "i_term": round(ctrl["i_term"], 4),
            "d_term": round(ctrl["d_term"], 4),
            "saturated_high": bool(ctrl["saturated_high"]),
            "saturated_low": bool(ctrl["saturated_low"]),
            "output_high_limit": round(ctrl["output_high_limit"], 2),
            "delay_buffer": [round(v, 2) for v in info["delay_buffer"]],
        }

    def run_episode(
        self,
        setpoints: list[float],
        disturbances: list[float] | None = None,
        add_noise: bool = True,
        noise_std_override: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run a complete closed-loop episode and return trajectory + KPIs."""
        self.reset(seed=seed, initial_y=0.0, initial_u=0.0)
        n = len(setpoints)
        t_list: list[float] = []
        sp_list: list[float] = []
        y_list: list[float] = []
        u_list: list[float] = []
        u_del_list: list[float] = []
        d_list: list[float] = []
        sat_high_list: list[bool] = []

        for k in range(n):
            d_k = 0.0 if disturbances is None else disturbances[k]
            rec = self.step(
                setpoint=setpoints[k],
                disturbance=d_k,
                auto_disturbance=False,
                add_noise=add_noise,
                noise_std_override=noise_std_override,
            )
            t_list.append(rec["t"])
            sp_list.append(rec["sp"])
            y_list.append(rec["y"])
            u_list.append(rec["u"])
            u_del_list.append(rec["u_delayed"])
            d_list.append(rec["disturbance"])
            sat_high_list.append(rec["saturated_high"])

        kpis = compute_trajectory_kpis(
            t=t_list,
            sp=sp_list,
            y=y_list,
            u=u_list,
            saturated_high=sat_high_list,
            dt=self.env.dt,
        )

        return {
            "t": t_list,
            "sp": sp_list,
            "y": y_list,
            "u": u_list,
            "u_delayed": u_del_list,
            "disturbance": d_list,
            "saturated_high": sat_high_list,
            "output_high_limit": round(self.controller.config.output_high_limit, 2),
            "kpis": kpis,
        }
