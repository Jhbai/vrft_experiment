"""Pluggable dual-side Acid-Base pH plant data interface.

Default:
    SimulatedPlantInterface -> wraps the unknown dual-channel FOPDT pH ProcessGymEnv.

Online / Real Plant (5-second live loop + 8-hour historical closed-loop pull):
    OnlinePlantInterface    -> subclass or pass callbacks for DCS/PLC/OPC-UA/SQL/API.
    OnlineControlLoop       -> standalone 5s Gap Control & 8h dual-VRFT tuning runner.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import importlib
import math
import time
from typing import Any

import numpy as np

from pid_controller import DualGapPIDController, GapControllerConfig, PIDConfig
from plant_env import ProcessGymEnv, default_initial_dual_pid, generate_closed_loop_data
from vrft_tuner import vrft_tune


class PlantDataInterface(ABC):
    """Abstract interface between Dual-Side Gap Control / VRFT and a pH plant."""

    name: str = "abstract_dual_ph"
    dt: float = 0.5
    is_simulated: bool = False
    lookback_hours: float = 8.0

    @property
    def delay_steps_a(self) -> int:
        return 1

    @property
    def delay_steps_b(self) -> int:
        return 1

    @abstractmethod
    def fetch_historical_closed_loop(
        self, lookback_hours: float = 8.0, **kwargs: Any
    ) -> dict[str, Any]:
        """Return historical closed-loop dual-side pH data.

        Required keys: dt, y, ua, ub.
        Recommended keys: t, ra, rb, sp_acid, sp_base, ua_delayed, ub_delayed,
                          disturbance, initial_pid, n_samples.
        """

    @abstractmethod
    def read_live_measurement(self) -> dict[str, Any]:
        """Read latest online pH measurement (every `dt` seconds).

        Returns dict with keys: y, sp_acid (optional), sp_base (optional), timestamp.
        """

    @abstractmethod
    def write_pid_output(
        self,
        ua: float,
        ub: float,
        pid_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Write Acid (ua) and Base (ub) valve openings back to the plant."""

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    def reveal_true_params(self) -> dict[str, Any] | None:
        return None

    def clone_for_comparison(self, seed: int) -> ProcessGymEnv | None:
        return None

    def info_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_simulated": self.is_simulated,
            "dt": self.dt,
            "lookback_hours": self.lookback_hours,
            "delay_steps_a": self.delay_steps_a,
            "delay_steps_b": self.delay_steps_b,
        }


class SimulatedPlantInterface(PlantDataInterface):
    """Default interface wrapping the unknown dual-side Acid-Base pH FOPDT plant."""

    def __init__(
        self,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.03,
        lookback_hours: float = 8.0,
    ) -> None:
        self.name = "simulated_dual_ph"
        self.dt = float(dt)
        self.noise_std = float(noise_std)
        self.is_simulated = True
        self.lookback_hours = float(lookback_hours)
        self.seed = seed
        self.env = ProcessGymEnv(seed=seed, dt=self.dt, noise_std=self.noise_std)
        self._last_obs = 7.0
        self._last_info: dict[str, Any] = {}

    @property
    def delay_steps_a(self) -> int:
        return self.env.delay_steps_a

    @property
    def delay_steps_b(self) -> int:
        return self.env.delay_steps_b

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 7.0,
        initial_ua: float = 0.0,
        initial_ub: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        obs, info = self.env.reset(
            seed=seed,
            initial_y=initial_y,
            initial_ua=initial_ua,
            initial_ub=initial_ub,
        )
        self._last_obs = obs
        self._last_info = info
        return {"obs": obs, "info": info}

    def fetch_historical_closed_loop(
        self,
        lookback_hours: float = 8.0,
        duration: float = 720.0,
        seed: int | None = None,
        initial_pid: dict[str, Any] | None = None,
        include_quiet_margins: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return generate_closed_loop_data(
            self.env,
            duration=float(duration),
            seed=seed,
            initial_pid=initial_pid,
            noise_std=self.noise_std,
            disturbance_std=0.015,
            include_quiet_margins=include_quiet_margins,
        )

    def read_live_measurement(self) -> dict[str, Any]:
        return {
            "y": float(self._last_obs),
            "timestamp": float(self._last_info.get("t", 0.0)),
        }

    def write_pid_output(
        self,
        ua: float,
        ub: float,
        pid_params: dict[str, Any] | None = None,
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        next_obs, reward, terminated, truncated, info = self.env.step(
            action=(float(ua), float(ub)),
            disturbance=disturbance,
            auto_disturbance=auto_disturbance,
            disturbance_scale=disturbance_scale,
            add_noise=add_noise,
        )
        self._last_obs = next_obs
        self._last_info = info
        return {
            "y": next_obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }

    def reveal_true_params(self) -> dict[str, Any]:
        return self.env.reveal_true_params()

    def clone_for_comparison(self, seed: int) -> ProcessGymEnv:
        return self.env.clone_with_same_plant(seed=seed)


class OnlinePlantInterface(PlantDataInterface):
    """Adapter template for real online 5-second pH control & 8-hour historical logs."""

    def __init__(
        self,
        dt: float = 5.0,
        lookback_hours: float = 8.0,
        name: str = "online_dual_ph",
        fetch_history_fn: Callable[..., dict[str, Any]] | None = None,
        read_live_fn: Callable[[], dict[str, Any]] | None = None,
        write_output_fn: Callable[..., dict[str, Any]] | None = None,
        push_pid_params_fn: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.name = name
        self.dt = float(dt)
        self.lookback_hours = float(lookback_hours)
        self.is_simulated = False
        self._fetch_history_fn = fetch_history_fn
        self._read_live_fn = read_live_fn
        self._write_output_fn = write_output_fn
        self._push_pid_params_fn = push_pid_params_fn
        self._step_counter = 0

    def fetch_historical_closed_loop(
        self, lookback_hours: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        hours = self.lookback_hours if lookback_hours is None else float(lookback_hours)
        if self._fetch_history_fn is None:
            raise NotImplementedError(
                "Implement fetch_historical_closed_loop() or pass fetch_history_fn "
                "returning {'dt', 'y', 'ua', 'ub', optional 'ra', 'rb', 'sp_acid', 'sp_base'}."
            )
        raw = self._fetch_history_fn(lookback_hours=hours, dt=self.dt, **kwargs)
        y_list = [float(v) for v in raw["y"]]
        ua_list = [float(v) for v in raw["ua"]]
        ub_list = [float(v) for v in raw["ub"]]
        n = len(y_list)
        dt_val = float(raw.get("dt", self.dt))
        t_list = (
            [float(v) for v in raw["t"]]
            if raw.get("t") is not None
            else [round(k * dt_val, 3) for k in range(n)]
        )
        return {
            "dt": dt_val,
            "t": t_list,
            "y": y_list,
            "ua": ua_list,
            "ub": ub_list,
            "ra": [float(v) for v in raw["ra"]] if raw.get("ra") is not None else None,
            "rb": [float(v) for v in raw["rb"]] if raw.get("rb") is not None else None,
            "sp_acid": float(raw.get("sp_acid", 7.5)),
            "sp_base": float(raw.get("sp_base", 6.5)),
            "ua_delayed": [float(v) for v in raw["ua_delayed"]] if raw.get("ua_delayed") is not None else ua_list,
            "ub_delayed": [float(v) for v in raw["ub_delayed"]] if raw.get("ub_delayed") is not None else ub_list,
            "disturbance": [float(v) for v in raw["disturbance"]] if raw.get("disturbance") is not None else [0.0] * n,
            "initial_pid": raw.get("initial_pid", default_initial_dual_pid(dt=dt_val)),
            "n_samples": n,
        }

    def read_live_measurement(self) -> dict[str, Any]:
        if self._read_live_fn is None:
            raise NotImplementedError(
                "Implement read_live_measurement() or pass read_live_fn "
                "returning {'y': pH, optional 'sp_acid', 'sp_base', 'timestamp'}."
            )
        sample = self._read_live_fn()
        return {
            "y": float(sample["y"]),
            "sp_acid": float(sample["sp_acid"]) if sample.get("sp_acid") is not None else None,
            "sp_base": float(sample["sp_base"]) if sample.get("sp_base") is not None else None,
            "timestamp": float(sample.get("timestamp", time.time())),
        }

    def write_pid_output(
        self,
        ua: float,
        ub: float,
        pid_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._write_output_fn is None:
            raise NotImplementedError(
                "Implement write_pid_output(ua, ub) or pass write_output_fn."
            )
        self._step_counter += 1
        ack = self._write_output_fn(ua=float(ua), ub=float(ub), pid_params=pid_params, **kwargs)
        if pid_params is not None and self._push_pid_params_fn is not None:
            self._push_pid_params_fn(pid_params)
        return {
            "ok": True,
            "ua_written": float(ua),
            "ub_written": float(ub),
            "step": self._step_counter,
            "ack": ack,
        }


class ExampleOnlinePlantInterface(OnlinePlantInterface):
    """Runnable 8-hour (5760 @ 5s) Acid-Base pH historian + 5s live demo adapter."""

    def __init__(self, dt: float = 5.0, lookback_hours: float = 8.0) -> None:
        super().__init__(dt=dt, lookback_hours=lookback_hours, name="example_online_ph_5s")
        self._sim_env = ProcessGymEnv(seed=2026, dt=dt, noise_std=0.03)
        self._sim_y, _ = self._sim_env.reset(seed=2026, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
        self._t = 0.0

    def fetch_historical_closed_loop(
        self, lookback_hours: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        hours = self.lookback_hours if lookback_hours is None else float(lookback_hours)
        n_total = max(400, int(round(hours * 3600.0 / self.dt)))

        # Synthesize ~1.5h active dual excitation embedded inside 8h mostly idle pH log
        # Active window length ~= 2 * 0.75h = 1.5h (plus brief deadband between Acid & Base)
        mid_dur = min(n_total * self.dt, 3.0 * 3600.0)
        data = generate_closed_loop_data(
            self._sim_env,
            duration=mid_dur,
            seed=202601,
            initial_pid=default_initial_dual_pid(dt=self.dt),
            noise_std=0.03,
            disturbance_std=0.015,
            include_quiet_margins=True,
        )
        core_len = len(data["y"])
        lead_len = max(0, (n_total - core_len) // 2)
        tail_len = max(0, n_total - lead_len - core_len)

        idle_y_l = [round(7.0 + 0.03 * math.sin(k * 0.04), 4) for k in range(lead_len)]
        idle_y_r = [round(7.0 + 0.03 * math.cos(k * 0.04), 4) for k in range(tail_len)]
        y_all = idle_y_l + data["y"] + idle_y_r
        ua_all = [0.0] * lead_len + data["ua"] + [0.0] * tail_len
        ub_all = [0.0] * lead_len + data["ub"] + [0.0] * tail_len
        ra_all = [7.5] * lead_len + data["ra"] + [7.5] * tail_len
        rb_all = [6.5] * lead_len + data["rb"] + [6.5] * tail_len
        d_all = [0.0] * lead_len + data["disturbance"] + [0.0] * tail_len
        t_all = [round(k * self.dt, 2) for k in range(len(y_all))]

        return {
            "dt": self.dt,
            "t": t_all,
            "y": y_all,
            "ua": ua_all,
            "ub": ub_all,
            "ra": ra_all,
            "rb": rb_all,
            "sp_acid": 7.5,
            "sp_base": 6.5,
            "ua_delayed": ua_all,
            "ub_delayed": ub_all,
            "disturbance": d_all,
            "initial_pid": data["initial_pid"],
            "n_samples": len(y_all),
        }

    def read_live_measurement(self) -> dict[str, Any]:
        return {"y": float(self._sim_y), "sp_acid": 7.5, "sp_base": 6.5, "timestamp": self._t}

    def write_pid_output(
        self, ua: float, ub: float, pid_params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        next_obs, _, _, _, info = self._sim_env.step(
            action=(float(ua), float(ub)), auto_disturbance=True, add_noise=True
        )
        self._sim_y = next_obs
        self._t = float(info["t"])
        return {"ok": True, "ua_written": float(ua), "ub_written": float(ub), "y_next": next_obs, "t": self._t}


class OnlineControlLoop:
    """Headless runner: tune both Acid & Base from 8h history, then run 5s Gap Control."""

    def __init__(
        self,
        interface: PlantDataInterface,
        initial_pid: dict[str, Any] | None = None,
    ) -> None:
        self.interface = interface
        cfg = default_initial_dual_pid(dt=interface.dt)
        if initial_pid:
            if "acid" in initial_pid:
                cfg["acid"].update(initial_pid["acid"])
            if "base" in initial_pid:
                cfg["base"].update(initial_pid["base"])
            if "sp_acid" in initial_pid:
                cfg["sp_acid"] = float(initial_pid["sp_acid"])
            if "sp_base" in initial_pid:
                cfg["sp_base"] = float(initial_pid["sp_base"])
        self.controller = DualGapPIDController(
            GapControllerConfig(
                acid=PIDConfig(**cfg["acid"]),
                base=PIDConfig(**cfg["base"]),
                sp_acid=float(cfg["sp_acid"]),
                sp_base=float(cfg["sp_base"]),
            )
        )
        self.last_tune_result: dict[str, Any] | None = None

    def tune_from_history(
        self,
        bounds: Sequence[Sequence[float]],
        lookback_hours: float = 8.0,
        allow_integral_acid: bool = False,
        allow_integral_base: bool = False,
        select_excited_window: bool = True,
    ) -> dict[str, Any]:
        hist = self.interface.fetch_historical_closed_loop(lookback_hours=lookback_hours)
        res = vrft_tune(
            y=np.asarray(hist["y"], dtype=float),
            ua=np.asarray(hist["ua"], dtype=float),
            ub=np.asarray(hist["ub"], dtype=float),
            bounds=bounds,
            dt=float(hist.get("dt", self.interface.dt)),
            sp_acid=float(hist.get("sp_acid", self.controller.config.sp_acid)),
            sp_base=float(hist.get("sp_base", self.controller.config.sp_base)),
            ra=np.asarray(hist["ra"], dtype=float) if hist.get("ra") is not None else None,
            rb=np.asarray(hist["rb"], dtype=float) if hist.get("rb") is not None else None,
            allow_integral_acid=allow_integral_acid,
            allow_integral_base=allow_integral_base,
            select_excited_window=select_excited_window,
        )
        self.controller.update_params(
            acid_cfg=res["acid"],
            base_cfg=res["base"],
            sp_acid=res["sp_acid"],
            sp_base=res["sp_base"],
            bumpless=True,
        )
        self.last_tune_result = res
        return res

    def run_forever(
        self,
        sp_acid_fn: Callable[[], float] = lambda: 7.5,
        sp_base_fn: Callable[[], float] = lambda: 6.5,
        poll_interval_sec: float | None = None,
        max_cycles: int | None = None,
        on_cycle: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        period = self.interface.dt if poll_interval_sec is None else float(poll_interval_sec)
        logs: list[dict[str, Any]] = []
        cycle = 0
        next_tick = time.monotonic()

        while max_cycles is None or cycle < max_cycles:
            sample = self.interface.read_live_measurement()
            pv = float(sample["y"])
            sp_a = float(sp_acid_fn())
            sp_b = float(sp_base_fn())
            ctrl = self.controller.compute(measurement=pv, sp_acid=sp_a, sp_base=sp_b)
            ack = self.interface.write_pid_output(
                ua=ctrl["ua"],
                ub=ctrl["ub"],
                pid_params=self.last_tune_result,
            )
            record = {
                "cycle": cycle,
                "timestamp": sample.get("timestamp", time.time()),
                "y": pv,
                "sp_acid": sp_a,
                "sp_base": sp_b,
                "ua": ctrl["ua"],
                "ub": ctrl["ub"],
                "zone": ctrl["zone"],
                "ack": ack,
            }
            logs.append(record)
            if on_cycle is not None:
                on_cycle(record)

            cycle += 1
            if max_cycles is not None and cycle >= max_cycles:
                break
            next_tick += period
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            else:
                next_tick = time.monotonic()
        return logs


def load_interface_from_spec(
    spec: str,
    dt: float | None = None,
    lookback_hours: float = 8.0,
) -> PlantDataInterface:
    if not spec or spec.strip().lower() == "simulated":
        return SimulatedPlantInterface(
            dt=0.5 if dt is None else float(dt),
            lookback_hours=lookback_hours,
        )
    if ":" not in spec:
        raise ValueError(
            f"Invalid --provider '{spec}'. Expected 'simulated' or 'module_name:ClassName'."
        )
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    cls = getattr(mod, cls_name.strip())
    iface_dt = 5.0 if dt is None else float(dt)
    instance = cls(dt=iface_dt, lookback_hours=lookback_hours)
    if not isinstance(instance, PlantDataInterface):
        raise TypeError(f"{spec} must inherit from PlantDataInterface.")
    return instance
