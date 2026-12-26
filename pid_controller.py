"""Discrete PID/PD Controller and Dual-Side Acid-Base Gap Controller (with Deadband).

Acid Controller (ua):
    High setpoint (sp_acid), reverse-acting because Acid lowers pH (e_a = y - sp_acid).
Base Controller (ub):
    Low setpoint (sp_base), direct-acting because Base raises pH (e_b = sp_base - y).
Deadband [sp_base, sp_acid]:
    Mutual-exclusion interlock prevents Acid and Base from fighting each other.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass
class PIDConfig:
    """Configuration for a single discrete PID/PD controller."""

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
    """Discrete PID/PD controller with filtered derivative and clamping anti-windup."""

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
        self._integral = 0.0 if self.config.ki <= 0.0 else clamped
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
            self.config.deriv_filter_alpha = min(max(float(deriv_filter_alpha), 0.0), 0.95)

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
            self._integral = 0.0
            u_raw = p_term + d_term
        else:
            cand_integral = self._integral + cfg.ki * dt * error
            u_raw = p_term + cand_integral + d_term
            saturating_high = (u_raw > high + 1e-9) and (error > 0.0)
            saturating_low = (u_raw < low - 1e-9) and (error < 0.0)
            if not saturating_high and not saturating_low:
                self._integral = min(max(cand_integral, low), high)
            else:
                self._integral = min(max(self._integral, low), high)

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


@dataclass
class GapControllerConfig:
    """Configuration for Dual-Side Acid-Base pH Gap Control."""

    acid: PIDConfig
    base: PIDConfig
    sp_acid: float = 7.5  # HIGH setpoint: Acid doses when pH > sp_acid
    sp_base: float = 6.5  # LOW setpoint: Base doses when pH < sp_base

    def to_dict(self) -> dict[str, Any]:
        return {
            "acid": self.acid.to_dict(),
            "base": self.base.to_dict(),
            "sp_acid": self.sp_acid,
            "sp_base": self.sp_base,
        }


class DualGapPIDController:
    """Two-sided Gap Control (with Deadband & mutual-exclusion interlock) for pH.

    - Acid valve (ua): reverse-acting using high setpoint sp_acid (e_a = y - sp_acid).
    - Base valve (ub): direct-acting using low setpoint sp_base (e_b = sp_base - y).
    - Inside Deadband [sp_base, sp_acid]: valves shut down cleanly without fighting.
    """

    def __init__(self, config: GapControllerConfig) -> None:
        if config.sp_acid < config.sp_base + 0.05:
            config.sp_acid = config.sp_base + 0.05
        self.config = GapControllerConfig(
            acid=PIDConfig(**asdict(config.acid)),
            base=PIDConfig(**asdict(config.base)),
            sp_acid=float(config.sp_acid),
            sp_base=float(config.sp_base),
        )
        self.acid_ctrl = PIDController(self.config.acid)
        self.base_ctrl = PIDController(self.config.base)

    def reset(self, initial_ua: float = 0.0, initial_ub: float = 0.0) -> None:
        self.acid_ctrl.reset(initial_output=initial_ua)
        self.base_ctrl.reset(initial_output=initial_ub)

    def update_params(
        self,
        acid_cfg: dict[str, Any] | None = None,
        base_cfg: dict[str, Any] | None = None,
        sp_acid: float | None = None,
        sp_base: float | None = None,
        bumpless: bool = True,
    ) -> None:
        if sp_base is not None:
            self.config.sp_base = float(sp_base)
        if sp_acid is not None:
            self.config.sp_acid = float(sp_acid)
        if self.config.sp_acid < self.config.sp_base + 0.05:
            self.config.sp_acid = self.config.sp_base + 0.05

        if acid_cfg is not None:
            self.acid_ctrl.update_params(
                kp=acid_cfg.get("kp"),
                ki=acid_cfg.get("ki"),
                kd=acid_cfg.get("kd"),
                output_high_limit=acid_cfg.get("output_high_limit"),
                output_low_limit=acid_cfg.get("output_low_limit"),
                deriv_filter_alpha=acid_cfg.get("deriv_filter_alpha"),
                bumpless=bumpless,
            )
            self.config.acid = PIDConfig(**asdict(self.acid_ctrl.config))

        if base_cfg is not None:
            self.base_ctrl.update_params(
                kp=base_cfg.get("kp"),
                ki=base_cfg.get("ki"),
                kd=base_cfg.get("kd"),
                output_high_limit=base_cfg.get("output_high_limit"),
                output_low_limit=base_cfg.get("output_low_limit"),
                deriv_filter_alpha=base_cfg.get("deriv_filter_alpha"),
                bumpless=bumpless,
            )
            self.config.base = PIDConfig(**asdict(self.base_ctrl.config))

    def sync_manual_output(self, manual_ua: float, manual_ub: float, measurement: float) -> None:
        e_a = float(measurement) - self.config.sp_acid
        e_b = self.config.sp_base - float(measurement)
        self.acid_ctrl.sync_manual_output(manual_ua, error=e_a)
        self.base_ctrl.sync_manual_output(manual_ub, error=e_b)

    def compute(
        self,
        measurement: float,
        sp_acid: float | None = None,
        sp_base: float | None = None,
    ) -> dict[str, Any]:
        y = float(measurement)
        sp_a = self.config.sp_acid if sp_acid is None else float(sp_acid)
        sp_b = self.config.sp_base if sp_base is None else float(sp_base)
        if sp_a < sp_b + 0.05:
            sp_a = sp_b + 0.05
        mid = 0.5 * (sp_a + sp_b)
        in_deadband = (sp_b <= y <= sp_a)

        # Acid channel: reverse-acting (compute with negated SP/PV gives error = y - sp_a)
        acid_out = self.acid_ctrl.compute(setpoint=-sp_a, measurement=-y)
        # Base channel: direct-acting (error = sp_b - y)
        base_out = self.base_ctrl.compute(setpoint=sp_b, measurement=y)

        ua = acid_out["u"]
        ub = base_out["u"]
        sat_high_a = bool(acid_out["saturated_high"])
        sat_high_b = bool(base_out["saturated_high"])

        # Mutual-exclusion interlock so Acid & Base never dose against each other
        if y < mid:
            ua = 0.0
            sat_high_a = False
            self.acid_ctrl._integral = 0.0
        elif y > mid:
            ub = 0.0
            sat_high_b = False
            self.base_ctrl._integral = 0.0
        else:
            ua = 0.0
            ub = 0.0
            sat_high_a = False
            sat_high_b = False
            self.acid_ctrl._integral = 0.0
            self.base_ctrl._integral = 0.0

        # In pure PD mode inside deadband, shut both valves cleanly
        if in_deadband:
            if self.acid_ctrl.config.ki <= 0.0:
                ua = 0.0
                sat_high_a = False
            if self.base_ctrl.config.ki <= 0.0:
                ub = 0.0
                sat_high_b = False

        if y > sp_a or ua > 0.05:
            zone = "acid_active"
        elif y < sp_b or ub > 0.05:
            zone = "base_active"
        else:
            zone = "deadband"

        return {
            "ua": ua,
            "ub": ub,
            "ua_raw": acid_out["u_raw"],
            "ub_raw": base_out["u_raw"],
            "error_a": acid_out["error"],
            "error_b": base_out["error"],
            "sp_acid": sp_a,
            "sp_base": sp_b,
            "deadband_width": round(sp_a - sp_b, 3),
            "zone": zone,
            "saturated_high_a": sat_high_a,
            "saturated_high_b": sat_high_b,
            "output_high_limit_a": float(acid_out["output_high_limit"]),
            "output_high_limit_b": float(base_out["output_high_limit"]),
            "acid_terms": {
                "p": round(acid_out["p_term"], 3),
                "i": round(acid_out["i_term"], 3),
                "d": round(acid_out["d_term"], 3),
            },
            "base_terms": {
                "p": round(base_out["p_term"], 3),
                "i": round(base_out["i_term"], 3),
                "d": round(base_out["d_term"], 3),
            },
        }


def compute_gap_kpis(
    t: list[float],
    y: list[float],
    sp_acid: list[float],
    sp_base: list[float],
    ua: list[float],
    ub: list[float],
    sat_high_a: list[bool],
    sat_high_b: list[bool],
    dt: float,
) -> dict[str, Any]:
    """Compute Gap Control KPIs around the [sp_base, sp_acid] deadband."""
    n = len(y)
    if n == 0:
        return {
            "gap_iae": 0.0,
            "gap_rmse": 0.0,
            "in_deadband_pct": 0.0,
            "max_above_acid": 0.0,
            "max_below_base": 0.0,
            "acid_usage": 0.0,
            "base_usage": 0.0,
            "total_usage": 0.0,
            "max_ua": 0.0,
            "max_ub": 0.0,
            "sat_hits_a": 0,
            "sat_hits_b": 0,
            "sat_pct_a": 0.0,
            "sat_pct_b": 0.0,
        }

    gap_iae = 0.0
    gap_ise = 0.0
    in_db = 0
    max_above = 0.0
    max_below = 0.0
    acid_sum = 0.0
    base_sum = 0.0
    max_ua = 0.0
    max_ub = 0.0
    hits_a = 0
    hits_b = 0

    for k in range(n):
        above = max(0.0, y[k] - sp_acid[k])
        below = max(0.0, sp_base[k] - y[k])
        e_gap = above + below
        if e_gap <= 1e-9:
            in_db += 1
        gap_iae += e_gap * dt
        gap_ise += (e_gap * e_gap) * dt
        if above > max_above:
            max_above = above
        if below > max_below:
            max_below = below
        acid_sum += ua[k] * dt
        base_sum += ub[k] * dt
        if ua[k] > max_ua:
            max_ua = ua[k]
        if ub[k] > max_ub:
            max_ub = ub[k]
        if sat_high_a[k]:
            hits_a += 1
        if sat_high_b[k]:
            hits_b += 1

    total_time = max(n * dt, dt)
    return {
        "gap_iae": round(gap_iae, 2),
        "gap_rmse": round(math.sqrt(gap_ise / total_time), 3),
        "in_deadband_pct": round(100.0 * in_db / float(n), 1),
        "max_above_acid": round(max_above, 3),
        "max_below_base": round(max_below, 3),
        "acid_usage": round(acid_sum, 1),
        "base_usage": round(base_sum, 1),
        "total_usage": round(acid_sum + base_sum, 1),
        "max_ua": round(max_ua, 2),
        "max_ub": round(max_ub, 2),
        "sat_hits_a": hits_a,
        "sat_hits_b": hits_b,
        "sat_pct_a": round(100.0 * hits_a / float(n), 1),
        "sat_pct_b": round(100.0 * hits_b / float(n), 1),
    }


class DualClosedLoopRunner:
    """Connects DualGapPIDController to a dual-input ProcessGymEnv."""

    def __init__(self, env: Any, controller: DualGapPIDController) -> None:
        self.env = env
        self.controller = controller
        self._current_y: float = 7.0

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 7.0,
        initial_ua: float = 0.0,
        initial_ub: float = 0.0,
    ) -> float:
        obs, _ = self.env.reset(
            seed=seed,
            initial_y=initial_y,
            initial_ua=initial_ua,
            initial_ub=initial_ub,
        )
        self.controller.reset(initial_ua=initial_ua, initial_ub=initial_ub)
        self._current_y = obs
        return obs

    def step(
        self,
        sp_acid: float,
        sp_base: float,
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
    ) -> dict[str, Any]:
        y_prev = self._current_y
        ctrl = self.controller.compute(
            measurement=y_prev,
            sp_acid=sp_acid,
            sp_base=sp_base,
        )
        next_obs, reward, _, _, info = self.env.step(
            action=(ctrl["ua"], ctrl["ub"]),
            disturbance=disturbance,
            auto_disturbance=auto_disturbance,
            disturbance_scale=disturbance_scale,
            add_noise=add_noise,
        )
        self._current_y = next_obs
        return {
            "t": round(info["t"], 4),
            "step": info["step"],
            "y": round(next_obs, 4),
            "y_clean": round(info["y_clean"], 4),
            "sp_acid": round(ctrl["sp_acid"], 3),
            "sp_base": round(ctrl["sp_base"], 3),
            "ua": round(ctrl["ua"], 4),
            "ub": round(ctrl["ub"], 4),
            "ua_delayed": round(info["ua_delayed"], 4),
            "ub_delayed": round(info["ub_delayed"], 4),
            "disturbance": round(info["disturbance"], 4),
            "zone": ctrl["zone"],
            "saturated_high_a": ctrl["saturated_high_a"],
            "saturated_high_b": ctrl["saturated_high_b"],
            "output_high_limit_a": round(ctrl["output_high_limit_a"], 2),
            "output_high_limit_b": round(ctrl["output_high_limit_b"], 2),
            "delay_buffer_a": [round(v, 2) for v in info["delay_buffer_a"]],
            "delay_buffer_b": [round(v, 2) for v in info["delay_buffer_b"]],
            "reward": round(reward, 4),
        }

    def run_episode(
        self,
        sp_acid_seq: list[float],
        sp_base_seq: list[float],
        disturbances: list[float] | None = None,
        add_noise: bool = True,
        seed: int | None = None,
    ) -> dict[str, Any]:
        self.reset(seed=seed, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
        n = len(sp_acid_seq)
        t_list: list[float] = []
        y_list: list[float] = []
        spa_list: list[float] = []
        spb_list: list[float] = []
        ua_list: list[float] = []
        ub_list: list[float] = []
        d_list: list[float] = []
        sat_a_list: list[bool] = []
        sat_b_list: list[bool] = []
        acid_area_list: list[float] = []
        base_area_list: list[float] = []
        total_area_list: list[float] = []
        cum_a = 0.0
        cum_b = 0.0
        dt = float(self.env.dt)

        for k in range(n):
            d_k = 0.0 if disturbances is None else disturbances[k]
            rec = self.step(
                sp_acid=sp_acid_seq[k],
                sp_base=sp_base_seq[k],
                disturbance=d_k,
                auto_disturbance=False,
                add_noise=add_noise,
            )
            cum_a += rec["ua"] * dt
            cum_b += rec["ub"] * dt
            t_list.append(rec["t"])
            y_list.append(rec["y"])
            spa_list.append(rec["sp_acid"])
            spb_list.append(rec["sp_base"])
            ua_list.append(rec["ua"])
            ub_list.append(rec["ub"])
            d_list.append(rec["disturbance"])
            sat_a_list.append(rec["saturated_high_a"])
            sat_b_list.append(rec["saturated_high_b"])
            acid_area_list.append(round(cum_a, 2))
            base_area_list.append(round(cum_b, 2))
            total_area_list.append(round(cum_a + cum_b, 2))

        kpis = compute_gap_kpis(
            t=t_list,
            y=y_list,
            sp_acid=spa_list,
            sp_base=spb_list,
            ua=ua_list,
            ub=ub_list,
            sat_high_a=sat_a_list,
            sat_high_b=sat_b_list,
            dt=self.env.dt,
        )
        return {
            "t": t_list,
            "y": y_list,
            "sp_acid": spa_list,
            "sp_base": spb_list,
            "ua": ua_list,
            "ub": ub_list,
            "disturbance": d_list,
            "saturated_high_a": sat_a_list,
            "saturated_high_b": sat_b_list,
            "acid_area": acid_area_list,
            "base_area": base_area_list,
            "total_area": total_area_list,
            "output_high_limit_a": round(self.controller.config.acid.output_high_limit, 2),
            "output_high_limit_b": round(self.controller.config.base.output_high_limit, 2),
            "kpis": kpis,
        }
