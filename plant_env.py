"""Unknown First-Order Plus Dead-Time (FOPDT) process model, Gym environment,
and closed-loop training data generator.

Pure Python standard library implementation (no third-party dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import random
from typing import Any


@dataclass
class FOPDTParams:
    """Parameters defining a discrete First-Order Plus Dead-Time plant.

    Continuous-time transfer function:
        G(s) = K * exp(-theta_d * s) / (tau * s + 1)

    Exact zero-order-hold (ZOH) discretization with sampling period dt:
        y[k] = a * y[k-1] + b * u[k - d] + (1 - a) * dist[k]
    where a = exp(-dt / tau), b = K * (1 - a), d = max(1, round(theta_d / dt)).
    """

    gain: float
    tau: float
    dead_time: float
    dt: float = 0.5
    noise_std: float = 0.25
    u_min: float = 0.0
    u_max: float = 100.0

    @property
    def delay_steps(self) -> int:
        return max(1, int(round(self.dead_time / self.dt)))

    @property
    def effective_dead_time(self) -> float:
        return self.delay_steps * self.dt

    @property
    def a(self) -> float:
        return math.exp(-self.dt / max(self.tau, 1e-6))

    @property
    def b(self) -> float:
        return self.gain * (1.0 - self.a)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["delay_steps"] = self.delay_steps
        data["effective_dead_time"] = round(self.effective_dead_time, 3)
        data["a"] = round(self.a, 6)
        data["b"] = round(self.b, 6)
        return data


def sample_random_fopdt_params(
    seed: int | None = None,
    dt: float = 0.5,
    noise_std: float = 0.25,
) -> FOPDTParams:
    """Generate random unknown FOPDT process parameters."""
    rng = random.Random(seed)
    gain = round(rng.uniform(0.75, 2.0), 3)
    tau = round(rng.uniform(5.0, 18.0), 3)
    # Snap dead_time cleanly into [1.0, 5.0] s range
    dead_time = round(rng.uniform(1.0, 5.0), 3)
    return FOPDTParams(
        gain=gain,
        tau=tau,
        dead_time=dead_time,
        dt=dt,
        noise_std=noise_std,
        u_min=0.0,
        u_max=100.0,
    )


class UnknownFirstOrderPlant:
    """Simulates an unknown first-order plant with explicit FIFO pipe delay."""

    def __init__(
        self,
        params: FOPDTParams | None = None,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.25,
    ) -> None:
        self._seed = seed
        self._rng = random.Random(seed)
        if params is None:
            self._params = sample_random_fopdt_params(
                seed=seed,
                dt=dt,
                noise_std=noise_std,
            )
        else:
            self._params = FOPDTParams(**asdict(params))

        self._y_clean: float = 0.0
        self._delay_buffer: deque[float] = deque(
            [0.0] * self._params.delay_steps,
            maxlen=self._params.delay_steps,
        )
        self._step_count: int = 0
        self._t: float = 0.0
        # Internal stochastic disturbance state (AR(1) drift + random shocks)
        self._dist_ar: float = 0.0
        self._dist_pulse: float = 0.0
        self._dist_pulse_remaining: int = 0
        self.reset(initial_y=0.0, initial_u=0.0, seed=seed)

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
    def delay_steps(self) -> int:
        return self._params.delay_steps

    def reveal_true_params(self) -> dict[str, Any]:
        """Return ground-truth hidden parameters (for display/testing only)."""
        return self._params.to_dict()

    def clone_params(self) -> FOPDTParams:
        """Copy internal parameters so identical comparison runs can be created."""
        return FOPDTParams(**asdict(self._params))

    def reset(
        self,
        initial_y: float = 0.0,
        initial_u: float = 0.0,
        seed: int | None = None,
    ) -> float:
        if seed is not None:
            self._seed = seed
            self._rng = random.Random(seed)
        elif self._seed is not None:
            # Keep deterministic reset sequence when constructed with explicit seed
            self._rng = random.Random(self._seed + 100003)

        u0 = min(max(float(initial_u), self._params.u_min), self._params.u_max)
        self._y_clean = float(initial_y)
        self._delay_buffer = deque(
            [u0] * self._params.delay_steps,
            maxlen=self._params.delay_steps,
        )
        self._step_count = 0
        self._t = 0.0
        self._dist_ar = 0.0
        self._dist_pulse = 0.0
        self._dist_pulse_remaining = 0
        return self._y_clean

    def sample_disturbance(self, scale: float = 1.0) -> float:
        """Generate realistic random load disturbance (AR(1) drift + load pulses)."""
        # AR(1) colored drift
        self._dist_ar = 0.90 * self._dist_ar + self._rng.gauss(0.0, 0.85 * scale)
        # Occasional random step/pulse shock
        if self._dist_pulse_remaining > 0:
            self._dist_pulse_remaining -= 1
            if self._dist_pulse_remaining == 0:
                self._dist_pulse = 0.0
        elif self._rng.random() < 0.045:
            sign = 1.0 if self._rng.random() < 0.5 else -1.0
            self._dist_pulse = sign * self._rng.uniform(4.5, 11.0) * scale
            self._dist_pulse_remaining = self._rng.randint(8, 22)

        return self._dist_ar + self._dist_pulse

    def step_physics(
        self,
        u: float,
        disturbance: float = 0.0,
        add_noise: bool = True,
        noise_std_override: float | None = None,
    ) -> dict[str, Any]:
        """Advance plant by one sampling interval dt.

        The valve opening u enters the tail of the FIFO pipe-delay buffer;
        the delayed opening popped from the head drives the first-order lag.
        """
        p = self._params
        u_clamped = min(max(float(u), p.u_min), p.u_max)

        # Explicit transport / pipe delay queue
        u_delayed = self._delay_buffer.popleft()
        self._delay_buffer.append(u_clamped)

        a = p.a
        b = p.b
        dist_val = float(disturbance)
        self._y_clean = a * self._y_clean + b * u_delayed + (1.0 - a) * dist_val

        std = p.noise_std if noise_std_override is None else float(noise_std_override)
        noise = self._rng.gauss(0.0, std) if (add_noise and std > 0.0) else 0.0
        y_meas = self._y_clean + noise

        self._step_count += 1
        self._t = round(self._step_count * p.dt, 6)

        return {
            "t": self._t,
            "step": self._step_count,
            "y": y_meas,
            "y_clean": self._y_clean,
            "u": u_clamped,
            "u_delayed": u_delayed,
            "disturbance": dist_val,
            "delay_buffer": list(self._delay_buffer),
        }


class ProcessGymEnv:
    """Open-loop Gymnasium-style environment wrapping UnknownFirstOrderPlant."""

    def __init__(
        self,
        plant: UnknownFirstOrderPlant | None = None,
        params: FOPDTParams | None = None,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.25,
        max_steps: int | None = None,
        target_sp: float | None = None,
    ) -> None:
        if plant is not None:
            self.plant = plant
        else:
            self.plant = UnknownFirstOrderPlant(
                params=params,
                seed=seed,
                dt=dt,
                noise_std=noise_std,
            )
        self.max_steps = max_steps
        self.target_sp = target_sp
        self.action_space = (self.plant.u_min, self.plant.u_max)
        self._last_obs: float = 0.0

    @property
    def dt(self) -> float:
        return self.plant.dt

    @property
    def delay_steps(self) -> int:
        return self.plant.delay_steps

    def reveal_true_params(self) -> dict[str, Any]:
        return self.plant.reveal_true_params()

    def clone_with_same_plant(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
        target_sp: float | None = None,
    ) -> "ProcessGymEnv":
        """Create a fresh Gym env with identical hidden FOPDT parameters."""
        cloned_plant = UnknownFirstOrderPlant(
            params=self.plant.clone_params(),
            seed=seed,
        )
        return ProcessGymEnv(
            plant=cloned_plant,
            max_steps=self.max_steps if max_steps is None else max_steps,
            target_sp=self.target_sp if target_sp is None else target_sp,
        )

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 0.0,
        initial_u: float = 0.0,
    ) -> tuple[float, dict[str, Any]]:
        obs = self.plant.reset(initial_y=initial_y, initial_u=initial_u, seed=seed)
        self._last_obs = obs
        info = {
            "t": 0.0,
            "step": 0,
            "y": obs,
            "y_clean": obs,
            "u": float(initial_u),
            "u_delayed": float(initial_u),
            "disturbance": 0.0,
            "delay_buffer": list(self.plant._delay_buffer),
        }
        return obs, info

    def step(
        self,
        action: float,
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
        noise_std_override: float | None = None,
    ) -> tuple[float, float, bool, bool, dict[str, Any]]:
        """Execute one open-loop step.

        Returns Gymnasium 5-tuple: (obs, reward, terminated, truncated, info).
        """
        if disturbance is not None:
            dist_val = float(disturbance)
            if auto_disturbance:
                dist_val += self.plant.sample_disturbance(scale=disturbance_scale)
        elif auto_disturbance:
            dist_val = self.plant.sample_disturbance(scale=disturbance_scale)
        else:
            dist_val = 0.0

        info = self.plant.step_physics(
            u=action,
            disturbance=dist_val,
            add_noise=add_noise,
            noise_std_override=noise_std_override,
        )
        obs = float(info["y"])
        self._last_obs = obs

        if self.target_sp is not None:
            reward = -abs(obs - self.target_sp)
        else:
            reward = 0.0

        terminated = False
        truncated = (
            self.max_steps is not None and info["step"] >= self.max_steps
        )
        return obs, reward, terminated, truncated, info


def build_training_setpoints(
    n_samples: int,
    dt: float,
    seed: int | None = None,
    include_quiet_margins: bool = True,
) -> list[float]:
    """Generate a multi-step + multi-sine setpoint profile.

    When include_quiet_margins=True, adds a quiet steady-state lead-in (~15%)
    and tail (~10%) so the Persistent Excitation (PE) detector can demonstrate
    trimming unexcited regions before VRFT tuning.
    """
    rng = random.Random(seed)
    levels = [30.0, 55.0, 35.0, 65.0, 45.0, 25.0, 60.0, 40.0, 55.0, 35.0]
    n_segs = len(levels)
    r: list[float] = []

    if include_quiet_margins and n_samples >= 200:
        lead_len = int(round(0.15 * n_samples))
        tail_len = int(round(0.10 * n_samples))
        mid_len = n_samples - lead_len - tail_len
    else:
        lead_len = 0
        tail_len = 0
        mid_len = n_samples

    base_len = max(1, mid_len // n_segs)

    p1 = rng.uniform(0.0, 2.0 * math.pi)
    p2 = rng.uniform(0.0, 2.0 * math.pi)
    p3 = rng.uniform(0.0, 2.0 * math.pi)

    for _ in range(lead_len):
        r.append(35.0)

    for k in range(mid_len):
        seg_idx = min(n_segs - 1, k // base_len)
        t = k * dt
        # Mild multi-sine dither excites frequencies around crossover
        dither = (
            0.9 * math.sin(2.0 * math.pi * t / 22.0 + p1)
            + 0.6 * math.sin(2.0 * math.pi * t / 9.5 + p2)
            + 0.4 * math.sin(2.0 * math.pi * t / 4.8 + p3)
        )
        val = levels[seg_idx] + dither
        r.append(round(min(max(val, 15.0), 80.0), 4))

    for _ in range(tail_len):
        r.append(35.0)

    return r


def build_comparison_profile(
    duration: float = 180.0,
    dt: float = 0.5,
    seed: int = 42,
    disturbance_scale: float = 1.0,
) -> tuple[list[float], list[float]]:
    """Build a synchronized setpoint + random disturbance profile for Before/After."""
    n_steps = max(40, int(round(duration / dt)))
    rng = random.Random(seed)
    setpoints: list[float] = []
    disturbances: list[float] = []

    # Step changes spanning moderate to high setpoints
    waypoints = [
        (0.0, 35.0),
        (0.22, 65.0),
        (0.48, 30.0),
        (0.72, 58.0),
    ]

    ar_val = 0.0
    pulse_val = 0.0
    pulse_rem = 0
    for k in range(n_steps):
        frac = k / float(n_steps)
        sp = waypoints[0][1]
        for w_frac, w_sp in waypoints:
            if frac >= w_frac:
                sp = w_sp
        setpoints.append(sp)

        ar_val = 0.90 * ar_val + rng.gauss(0.0, 0.7 * disturbance_scale)
        # Inject two clear deterministic-timing random-amplitude disturbances
        if k == int(0.36 * n_steps):
            pulse_val = -9.0 * disturbance_scale
            pulse_rem = int(round(6.0 / dt))
        elif k == int(0.84 * n_steps):
            pulse_val = 10.0 * disturbance_scale
            pulse_rem = int(round(6.0 / dt))
        elif pulse_rem > 0:
            pulse_rem -= 1
            if pulse_rem == 0:
                pulse_val = 0.0
        disturbances.append(round(ar_val + pulse_val, 4))

    return setpoints, disturbances


def default_initial_pid(dt: float = 0.5) -> dict[str, float]:
    """Conservative, stable, deliberately sluggish initial PID gains."""
    return {
        "kp": 0.22,
        "ki": 0.022,
        "kd": 0.0,
        "output_low_limit": 0.0,
        "output_high_limit": 100.0,
        "deriv_filter_alpha": 0.5,
        "dt": dt,
    }


def generate_closed_loop_data(
    plant_or_env: UnknownFirstOrderPlant | ProcessGymEnv,
    duration: float = 300.0,
    seed: int | None = None,
    initial_pid: dict[str, float] | None = None,
    noise_std: float | None = None,
    disturbance_std: float = 0.4,
    include_quiet_margins: bool = True,
) -> dict[str, Any]:
    """Collect closed-loop operational data {t, r, y, u, u_delayed, disturbance}.

    Uses a fresh clone of the unknown plant so the caller's live environment
    state is untouched. Note: y[k] is the plant measurement produced after
    applying u[k], so the discrete input-output relation is y[k] = a*y[k-1] + b*u[k-d].
    """
    from pid_controller import PIDConfig, PIDController

    if isinstance(plant_or_env, ProcessGymEnv):
        env = plant_or_env.clone_with_same_plant(seed=seed)
    else:
        cloned_plant = UnknownFirstOrderPlant(
            params=plant_or_env.clone_params(),
            seed=seed,
        )
        env = ProcessGymEnv(plant=cloned_plant)

    dt = env.dt
    n_samples = max(120, int(round(duration / dt)))
    pid_dict = default_initial_pid(dt=dt)
    if initial_pid:
        pid_dict.update(initial_pid)
        pid_dict["dt"] = dt

    controller = PIDController(
        PIDConfig(
            kp=float(pid_dict["kp"]),
            ki=float(pid_dict["ki"]),
            kd=float(pid_dict["kd"]),
            dt=dt,
            output_low_limit=float(pid_dict.get("output_low_limit", 0.0)),
            output_high_limit=float(pid_dict.get("output_high_limit", 100.0)),
            deriv_filter_alpha=float(pid_dict.get("deriv_filter_alpha", 0.5)),
        )
    )
    controller.reset(initial_output=0.0)
    obs, _ = env.reset(seed=seed, initial_y=0.0, initial_u=0.0)

    r_seq = build_training_setpoints(
        n_samples=n_samples,
        dt=dt,
        seed=seed,
        include_quiet_margins=include_quiet_margins,
    )
    dist_rng = random.Random(None if seed is None else seed + 7777)

    t_list: list[float] = []
    y_list: list[float] = []
    u_list: list[float] = []
    u_del_list: list[float] = []
    d_list: list[float] = []

    ar_d = 0.0
    for k in range(n_samples):
        r_k = r_seq[k]
        ctrl = controller.compute(setpoint=r_k, measurement=obs)
        u_k = ctrl["u"]

        ar_d = 0.85 * ar_d + dist_rng.gauss(0.0, disturbance_std)
        next_obs, _, _, _, info = env.step(
            action=u_k,
            disturbance=ar_d,
            auto_disturbance=False,
            add_noise=True,
            noise_std_override=noise_std,
        )

        t_list.append(round(info["t"], 4))
        y_list.append(round(next_obs, 5))
        u_list.append(round(info["u"], 5))
        u_del_list.append(round(info["u_delayed"], 5))
        d_list.append(round(info["disturbance"], 5))
        obs = next_obs

    return {
        "dt": dt,
        "t": t_list,
        "r": r_seq,
        "y": y_list,
        "u": u_list,
        "u_delayed": u_del_list,
        "disturbance": d_list,
        "initial_pid": {
            "kp": round(float(pid_dict["kp"]), 5),
            "ki": round(float(pid_dict["ki"]), 5),
            "kd": round(float(pid_dict["kd"]), 5),
            "output_low_limit": round(float(pid_dict["output_low_limit"]), 2),
            "output_high_limit": round(float(pid_dict["output_high_limit"]), 2),
            "deriv_filter_alpha": round(float(pid_dict["deriv_filter_alpha"]), 3),
        },
        "n_samples": n_samples,
    }
