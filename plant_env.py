"""Unknown Dual-Side Acid-Base pH FOPDT process model, Gym environment,
and closed-loop training data generator.

Sign conventions:
    y  : pH value in [0.0, 14.0] (baseline neutral = 7.0)
    ua : Acid valve opening [0, 100]%  -> NEGATIVE effect on pH (decreases y)
    ub : Base valve opening [0, 100]%  -> POSITIVE effect on pH (increases y)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import random
from typing import Any


@dataclass
class DualFOPDTParams:
    """Parameters defining a dual-input First-Order Plus Dead-Time pH plant.

    Superposition model around neutral baseline y_neutral:
        G_a(s) = -gain_a * exp(-dead_time_a * s) / (tau_a * s + 1)   (Acid)
        G_b(s) = +gain_b * exp(-dead_time_b * s) / (tau_b * s + 1)   (Base)
        y(t)   = clip(y_neutral + x_a(t) + x_b(t) + x_d(t) + noise, 0, 14)

    Note: gain_a and gain_b are stored as positive magnitudes (pH / %).
    The negative sign for Acid is applied explicitly in step_physics().
    """

    gain_a: float
    tau_a: float
    dead_time_a: float
    gain_b: float
    tau_b: float
    dead_time_b: float
    y_neutral: float = 7.0
    y_min: float = 0.0
    y_max: float = 14.0
    dt: float = 0.5
    noise_std: float = 0.03
    u_min: float = 0.0
    u_max: float = 100.0

    @property
    def delay_steps_a(self) -> int:
        return max(1, int(round(self.dead_time_a / self.dt)))

    @property
    def delay_steps_b(self) -> int:
        return max(1, int(round(self.dead_time_b / self.dt)))

    @property
    def effective_dead_time_a(self) -> float:
        return self.delay_steps_a * self.dt

    @property
    def effective_dead_time_b(self) -> float:
        return self.delay_steps_b * self.dt

    @property
    def a_a(self) -> float:
        return math.exp(-self.dt / max(self.tau_a, 1e-6))

    @property
    def b_a(self) -> float:
        return self.gain_a * (1.0 - self.a_a)

    @property
    def a_b(self) -> float:
        return math.exp(-self.dt / max(self.tau_b, 1e-6))

    @property
    def b_b(self) -> float:
        return self.gain_b * (1.0 - self.a_b)

    @property
    def a_d(self) -> float:
        tau_d = 0.5 * (self.tau_a + self.tau_b)
        return math.exp(-self.dt / max(tau_d, 1e-6))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["delay_steps_a"] = self.delay_steps_a
        data["delay_steps_b"] = self.delay_steps_b
        data["effective_dead_time_a"] = round(self.effective_dead_time_a, 3)
        data["effective_dead_time_b"] = round(self.effective_dead_time_b, 3)
        # Same-timestamp (u[k], y[k]) discrete ZOH + pipe delay
        data["io_delay_steps_a"] = self.delay_steps_a + 1
        data["io_delay_steps_b"] = self.delay_steps_b + 1
        data["gain_a_signed"] = round(-self.gain_a, 4)
        data["gain_b_signed"] = round(+self.gain_b, 4)
        return data


def sample_random_dual_fopdt_params(
    seed: int | None = None,
    dt: float = 0.5,
    noise_std: float = 0.03,
) -> DualFOPDTParams:
    """Generate random unknown Acid & Base FOPDT process parameters for pH."""
    rng = random.Random(seed)
    # Realistic pH sensitivity: 40% valve -> ~1.6 to ~4.8 pH shift
    gain_a = round(rng.uniform(0.04, 0.12), 4)
    tau_a = round(rng.uniform(5.0, 18.0), 3)
    dead_time_a = round(rng.uniform(1.0, 5.0), 3)

    gain_b = round(rng.uniform(0.04, 0.12), 4)
    tau_b = round(rng.uniform(5.0, 18.0), 3)
    dead_time_b = round(rng.uniform(1.0, 5.0), 3)

    return DualFOPDTParams(
        gain_a=gain_a,
        tau_a=tau_a,
        dead_time_a=dead_time_a,
        gain_b=gain_b,
        tau_b=tau_b,
        dead_time_b=dead_time_b,
        y_neutral=7.0,
        y_min=0.0,
        y_max=14.0,
        dt=dt,
        noise_std=noise_std,
        u_min=0.0,
        u_max=100.0,
    )


class UnknownPHPlant:
    """Dual-side Acid-Base pH plant with independent FIFO pipe delays."""

    def __init__(
        self,
        params: DualFOPDTParams | None = None,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.03,
    ) -> None:
        self._seed = seed
        self._rng = random.Random(seed)
        if params is None:
            self._params = sample_random_dual_fopdt_params(
                seed=seed,
                dt=dt,
                noise_std=noise_std,
            )
        else:
            self._params = DualFOPDTParams(**asdict(params))

        self._xa: float = 0.0
        self._xb: float = 0.0
        self._xd: float = 0.0
        self._y_clean: float = self._params.y_neutral
        self._delay_buffer_a: deque[float] = deque(
            [0.0] * self._params.delay_steps_a,
            maxlen=self._params.delay_steps_a,
        )
        self._delay_buffer_b: deque[float] = deque(
            [0.0] * self._params.delay_steps_b,
            maxlen=self._params.delay_steps_b,
        )
        self._step_count: int = 0
        self._t: float = 0.0
        self._dist_ar: float = 0.0
        self._dist_pulse: float = 0.0
        self._dist_pulse_remaining: int = 0
        self.reset(initial_y=self._params.y_neutral, initial_ua=0.0, initial_ub=0.0, seed=seed)

    @property
    def dt(self) -> float:
        return self._params.dt

    @property
    def u_min(self) -> float:
        return self._params.u_min

    @property
    def u_max(self) -> float:
        return self._params.u_max

    @property
    def delay_steps_a(self) -> int:
        return self._params.delay_steps_a

    @property
    def delay_steps_b(self) -> int:
        return self._params.delay_steps_b

    def reveal_true_params(self) -> dict[str, Any]:
        """Return hidden ground-truth dual parameters (for display/testing only)."""
        return self._params.to_dict()

    def clone_params(self) -> DualFOPDTParams:
        return DualFOPDTParams(**asdict(self._params))

    def reset(
        self,
        initial_y: float = 7.0,
        initial_ua: float = 0.0,
        initial_ub: float = 0.0,
        seed: int | None = None,
    ) -> float:
        if seed is not None:
            self._seed = seed
            self._rng = random.Random(seed)
        elif self._seed is not None:
            self._rng = random.Random(self._seed + 100003)

        p = self._params
        ua0 = min(max(float(initial_ua), p.u_min), p.u_max)
        ub0 = min(max(float(initial_ub), p.u_min), p.u_max)

        self._xa = 0.0
        self._xb = 0.0
        self._xd = float(initial_y) - p.y_neutral
        self._y_clean = min(max(float(initial_y), p.y_min), p.y_max)
        self._delay_buffer_a = deque([ua0] * p.delay_steps_a, maxlen=p.delay_steps_a)
        self._delay_buffer_b = deque([ub0] * p.delay_steps_b, maxlen=p.delay_steps_b)
        self._step_count = 0
        self._t = 0.0
        self._dist_ar = 0.0
        self._dist_pulse = 0.0
        self._dist_pulse_remaining = 0
        return self._y_clean

    def sample_disturbance(self, scale: float = 1.0) -> float:
        """Generate random influent pH disturbances (AR(1) drift + +/- acid/base shocks)."""
        self._dist_ar = 0.92 * self._dist_ar + self._rng.gauss(0.0, 0.14 * scale)
        if self._dist_pulse_remaining > 0:
            self._dist_pulse_remaining -= 1
            if self._dist_pulse_remaining == 0:
                self._dist_pulse = 0.0
        elif self._rng.random() < 0.045:
            sign = 1.0 if self._rng.random() < 0.5 else -1.0
            self._dist_pulse = sign * self._rng.uniform(1.8, 3.2) * scale
            self._dist_pulse_remaining = self._rng.randint(14, 34)
        return self._dist_ar + self._dist_pulse

    def step_physics(
        self,
        ua: float,
        ub: float,
        disturbance: float = 0.0,
        add_noise: bool = True,
        noise_std_override: float | None = None,
    ) -> dict[str, Any]:
        """Advance dual-side pH plant by dt.

        ua enters Acid FIFO queue and drives pH DOWN.
        ub enters Base FIFO queue and drives pH UP.
        """
        p = self._params
        ua_clamped = min(max(float(ua), p.u_min), p.u_max)
        ub_clamped = min(max(float(ub), p.u_min), p.u_max)

        ua_del = self._delay_buffer_a.popleft()
        self._delay_buffer_a.append(ua_clamped)

        ub_del = self._delay_buffer_b.popleft()
        self._delay_buffer_b.append(ub_clamped)

        dist_val = float(disturbance)
        self._xa = p.a_a * self._xa - p.b_a * ua_del   # Acid: negative impact on pH
        self._xb = p.a_b * self._xb + p.b_b * ub_del   # Base: positive impact on pH
        self._xd = p.a_d * self._xd + (1.0 - p.a_d) * dist_val

        self._y_clean = min(max(p.y_neutral + self._xa + self._xb + self._xd, p.y_min), p.y_max)

        std = p.noise_std if noise_std_override is None else float(noise_std_override)
        noise = self._rng.gauss(0.0, std) if (add_noise and std > 0.0) else 0.0
        y_meas = min(max(self._y_clean + noise, p.y_min), p.y_max)

        self._step_count += 1
        self._t = round(self._step_count * p.dt, 6)

        return {
            "t": self._t,
            "step": self._step_count,
            "y": y_meas,
            "y_clean": self._y_clean,
            "ua": ua_clamped,
            "ub": ub_clamped,
            "ua_delayed": ua_del,
            "ub_delayed": ub_del,
            "disturbance": dist_val,
            "delay_buffer_a": list(self._delay_buffer_a),
            "delay_buffer_b": list(self._delay_buffer_b),
        }


class ProcessGymEnv:
    """Open-loop Gymnasium-style environment wrapping UnknownPHPlant."""

    def __init__(
        self,
        plant: UnknownPHPlant | None = None,
        params: DualFOPDTParams | None = None,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.03,
        max_steps: int | None = None,
        sp_acid: float = 7.5,
        sp_base: float = 6.5,
    ) -> None:
        if plant is not None:
            self.plant = plant
        else:
            self.plant = UnknownPHPlant(
                params=params,
                seed=seed,
                dt=dt,
                noise_std=noise_std,
            )
        self.max_steps = max_steps
        self.sp_acid = float(sp_acid)
        self.sp_base = float(sp_base)
        self.action_space = ((0.0, 100.0), (0.0, 100.0))
        self._last_obs: float = 7.0

    @property
    def dt(self) -> float:
        return self.plant.dt

    @property
    def delay_steps_a(self) -> int:
        return self.plant.delay_steps_a

    @property
    def delay_steps_b(self) -> int:
        return self.plant.delay_steps_b

    def reveal_true_params(self) -> dict[str, Any]:
        return self.plant.reveal_true_params()

    def clone_with_same_plant(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
        sp_acid: float | None = None,
        sp_base: float | None = None,
    ) -> "ProcessGymEnv":
        cloned_plant = UnknownPHPlant(params=self.plant.clone_params(), seed=seed)
        return ProcessGymEnv(
            plant=cloned_plant,
            max_steps=self.max_steps if max_steps is None else max_steps,
            sp_acid=self.sp_acid if sp_acid is None else sp_acid,
            sp_base=self.sp_base if sp_base is None else sp_base,
        )

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 7.0,
        initial_ua: float = 0.0,
        initial_ub: float = 0.0,
    ) -> tuple[float, dict[str, Any]]:
        obs = self.plant.reset(
            initial_y=initial_y,
            initial_ua=initial_ua,
            initial_ub=initial_ub,
            seed=seed,
        )
        self._last_obs = obs
        info = {
            "t": 0.0,
            "step": 0,
            "y": obs,
            "y_clean": obs,
            "ua": float(initial_ua),
            "ub": float(initial_ub),
            "ua_delayed": float(initial_ua),
            "ub_delayed": float(initial_ub),
            "disturbance": 0.0,
            "delay_buffer_a": list(self.plant._delay_buffer_a),
            "delay_buffer_b": list(self.plant._delay_buffer_b),
        }
        return obs, info

    def step(
        self,
        action: tuple[float, float] | list[float] | dict[str, float],
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
        noise_std_override: float | None = None,
    ) -> tuple[float, float, bool, bool, dict[str, Any]]:
        """Execute one open-loop dual-input step.

        Args:
            action: (ua, ub) tuple/list or {"ua": ..., "ub": ...} dict.
        """
        if isinstance(action, dict):
            ua = float(action.get("ua", 0.0))
            ub = float(action.get("ub", 0.0))
        else:
            ua = float(action[0])
            ub = float(action[1])

        if disturbance is not None:
            dist_val = float(disturbance)
            if auto_disturbance:
                dist_val += self.plant.sample_disturbance(scale=disturbance_scale)
        elif auto_disturbance:
            dist_val = self.plant.sample_disturbance(scale=disturbance_scale)
        else:
            dist_val = 0.0

        info = self.plant.step_physics(
            ua=ua,
            ub=ub,
            disturbance=dist_val,
            add_noise=add_noise,
            noise_std_override=noise_std_override,
        )
        obs = float(info["y"])
        self._last_obs = obs

        # Reward penalizes leaving the [sp_base, sp_acid] deadband gap
        above = max(0.0, obs - self.sp_acid)
        below = max(0.0, self.sp_base - obs)
        reward = -(above + below)

        terminated = False
        truncated = self.max_steps is not None and info["step"] >= self.max_steps
        return obs, reward, terminated, truncated, info


def default_initial_dual_pid(dt: float = 0.5) -> dict[str, Any]:
    """Conservative, stable initial Gap PID gains for Acid & Base pH loops."""
    return {
        "acid": {
            "kp": 3.5,
            "ki": 0.45,
            "kd": 0.0,
            "output_low_limit": 0.0,
            "output_high_limit": 100.0,
            "deriv_filter_alpha": 0.5,
            "dt": dt,
        },
        "base": {
            "kp": 3.5,
            "ki": 0.45,
            "kd": 0.0,
            "output_low_limit": 0.0,
            "output_high_limit": 100.0,
            "deriv_filter_alpha": 0.5,
            "dt": dt,
        },
        "sp_acid": 7.5,
        "sp_base": 6.5,
    }


def _dither(t: float, p1: float, p2: float, p3: float, amp: float = 0.14) -> float:
    return amp * (
        0.50 * math.sin(2.0 * math.pi * t / 22.0 + p1)
        + 0.32 * math.sin(2.0 * math.pi * t / 9.5 + p2)
        + 0.18 * math.sin(2.0 * math.pi * t / 4.8 + p3)
    )


def generate_closed_loop_data(
    plant_or_env: UnknownPHPlant | ProcessGymEnv,
    duration: float = 720.0,
    seed: int | None = None,
    initial_pid: dict[str, Any] | None = None,
    noise_std: float | None = None,
    disturbance_std: float = 0.015,
    include_quiet_margins: bool = True,
) -> dict[str, Any]:
    """Collect a 5-phase dual-channel closed-loop pH operational dataset:

    1. Quiet neutral deadband lead-in (~8%)
    2. Acid-excited phase (~40%): alkaline load (d > 0) + multi-step ra excitation
    3. Quiet neutral deadband middle (~8%)
    4. Base-excited phase (~38%): acidic load (d < 0) + multi-step rb excitation
    5. Quiet neutral deadband tail (~6%)
    """
    from pid_controller import DualGapPIDController, GapControllerConfig, PIDConfig

    if isinstance(plant_or_env, ProcessGymEnv):
        env = plant_or_env.clone_with_same_plant(seed=seed)
    else:
        cloned_plant = UnknownPHPlant(params=plant_or_env.clone_params(), seed=seed)
        env = ProcessGymEnv(plant=cloned_plant)

    dt = env.dt
    n_samples = max(240, int(round(duration / dt)))
    pid_dict = default_initial_dual_pid(dt=dt)
    if initial_pid:
        if "acid" in initial_pid:
            pid_dict["acid"].update(initial_pid["acid"])
        if "base" in initial_pid:
            pid_dict["base"].update(initial_pid["base"])
        if "sp_acid" in initial_pid:
            pid_dict["sp_acid"] = float(initial_pid["sp_acid"])
        if "sp_base" in initial_pid:
            pid_dict["sp_base"] = float(initial_pid["sp_base"])
    pid_dict["acid"]["dt"] = dt
    pid_dict["base"]["dt"] = dt

    ctrl = DualGapPIDController(
        GapControllerConfig(
            acid=PIDConfig(**pid_dict["acid"]),
            base=PIDConfig(**pid_dict["base"]),
            sp_acid=float(pid_dict["sp_acid"]),
            sp_base=float(pid_dict["sp_base"]),
        )
    )
    ctrl.reset()
    obs, _ = env.reset(seed=seed, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)

    rng = random.Random(None if seed is None else seed + 7777)
    p1 = rng.uniform(0.0, 2.0 * math.pi)
    p2 = rng.uniform(0.0, 2.0 * math.pi)
    p3 = rng.uniform(0.0, 2.0 * math.pi)

    if include_quiet_margins and n_samples >= 240:
        n_lead = int(round(0.08 * n_samples))
        n_acid = int(round(0.40 * n_samples))
        n_mid = int(round(0.08 * n_samples))
        n_base = int(round(0.38 * n_samples))
    else:
        n_lead = 0
        n_acid = n_samples // 2
        n_mid = 0
        n_base = n_samples - n_acid
    n_tail = n_samples - n_lead - n_acid - n_mid - n_base

    acid_levels = [7.4, 9.2, 7.2, 9.4, 7.6, 9.0, 7.4]
    base_levels = [6.6, 4.8, 6.8, 4.6, 6.4, 5.0, 6.6]
    base_sp_default = float(pid_dict["sp_base"])
    acid_sp_default = float(pid_dict["sp_acid"])

    t_list: list[float] = []
    y_list: list[float] = []
    ua_list: list[float] = []
    ub_list: list[float] = []
    ra_list: list[float] = []
    rb_list: list[float] = []
    ua_del_list: list[float] = []
    ub_del_list: list[float] = []
    d_list: list[float] = []

    ar_d = 0.0
    acid_end = n_lead + n_acid
    mid_end = acid_end + n_mid
    base_end = mid_end + n_base

    for k in range(n_samples):
        t_k = k * dt
        if k < n_lead:
            # Phase 1: Quiet neutral deadband
            ra_k = acid_sp_default
            rb_k = base_sp_default
            d_base = 0.0
        elif k < acid_end:
            # Phase 2: Acid-excited (alkaline influent + multi-step acid SP)
            loc = k - n_lead
            seg = min(len(acid_levels) - 1, loc * len(acid_levels) // max(n_acid, 1))
            ra_k = round(acid_levels[seg] + _dither(t_k, p1, p2, p3, amp=0.22), 4)
            rb_k = 4.0  # Keep base completely idle during acid identification phase
            d_base = 3.6
        elif k < mid_end:
            # Phase 3: Quiet neutral deadband
            ra_k = acid_sp_default
            rb_k = base_sp_default
            d_base = 0.0
        elif k < base_end:
            # Phase 4: Base-excited (acidic influent + multi-step base SP)
            loc = k - mid_end
            seg = min(len(base_levels) - 1, loc * len(base_levels) // max(n_base, 1))
            ra_k = 10.0  # Keep acid completely idle during base identification phase
            rb_k = round(base_levels[seg] + _dither(t_k, p2, p3, p1, amp=0.22), 4)
            d_base = -3.6
        else:
            # Phase 5: Quiet neutral deadband tail
            ra_k = acid_sp_default
            rb_k = base_sp_default
            d_base = 0.0

        # Record measurement y[k] BEFORE stepping so (y[k], ua[k], ub[k]) share the
        # exact same timestamp as real 5-second online PLC/historian logs.
        y_k = obs
        out = ctrl.compute(measurement=y_k, sp_acid=ra_k, sp_base=rb_k)
        ua_k = out["ua"]
        ub_k = out["ub"]

        ar_d = 0.85 * ar_d + rng.gauss(0.0, disturbance_std)
        dist_k = d_base + ar_d

        next_obs, _, _, _, info = env.step(
            action=(ua_k, ub_k),
            disturbance=dist_k,
            auto_disturbance=False,
            add_noise=True,
            noise_std_override=noise_std,
        )

        t_list.append(round(t_k, 4))
        y_list.append(round(y_k, 5))
        ua_list.append(round(ua_k, 5))
        ub_list.append(round(ub_k, 5))
        ra_list.append(round(ra_k, 4))
        rb_list.append(round(rb_k, 4))
        ua_del_list.append(round(info["ua_delayed"], 5))
        ub_del_list.append(round(info["ub_delayed"], 5))
        d_list.append(round(dist_k, 5))
        obs = next_obs

    return {
        "dt": dt,
        "t": t_list,
        "y": y_list,
        "ua": ua_list,
        "ub": ub_list,
        "ra": ra_list,
        "rb": rb_list,
        "sp_acid": acid_sp_default,
        "sp_base": base_sp_default,
        "ua_delayed": ua_del_list,
        "ub_delayed": ub_del_list,
        "disturbance": d_list,
        "initial_pid": pid_dict,
        "n_samples": n_samples,
    }


def build_comparison_profile(
    duration: float = 220.0,
    dt: float = 0.5,
    seed: int = 42,
    disturbance_scale: float = 1.0,
    sp_acid: float = 7.5,
    sp_base: float = 6.5,
) -> tuple[list[float], list[float], list[float]]:
    """Build synchronized (sp_acid_seq, sp_base_seq, disturbance_seq) for Before/After."""
    n_steps = max(80, int(round(duration / dt)))
    rng = random.Random(seed)
    sp_a_seq: list[float] = []
    sp_b_seq: list[float] = []
    dist_seq: list[float] = []

    ar_val = 0.0
    for k in range(n_steps):
        frac = k / float(n_steps)
        sp_a_seq.append(float(sp_acid))
        sp_b_seq.append(float(sp_base))

        if 0.08 <= frac < 0.36:
            d_load = 2.8 * disturbance_scale       # Strong alkaline load -> Acid kicks in
        elif 0.36 <= frac < 0.50:
            d_load = 0.0                           # Neutral -> settles into Deadband
        elif 0.50 <= frac < 0.78:
            d_load = -2.8 * disturbance_scale      # Strong acidic load -> Base kicks in
        elif 0.78 <= frac < 0.90:
            d_load = 2.2 * disturbance_scale       # Second alkaline pulse
        else:
            d_load = 0.0

        ar_val = 0.90 * ar_val + rng.gauss(0.0, 0.08 * disturbance_scale)
        dist_seq.append(round(d_load + ar_val, 4))

    return sp_a_seq, sp_b_seq, dist_seq
