"""Pluggable plant data interface separating VRFT/PID logic from the data source.

Default:
    SimulatedPlantInterface  -> wraps the random unknown FOPDT ProcessGymEnv.

Production / Online (5-second live loop + 8-hour historical closed-loop pull):
    OnlinePlantInterface     -> subclass or pass callbacks for PLC/SCADA/OPC-UA/DB.
    OnlineControlLoop        -> standalone 5-second control & 8-hour re-tuning runner.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import importlib
import math
import time
from typing import Any

import numpy as np

from pid_controller import PIDConfig, PIDController
from plant_env import ProcessGymEnv, default_initial_pid, generate_closed_loop_data
from vrft_tuner import vrft_tune


class PlantDataInterface(ABC):
    """Abstract interface between the VRFT/PID platform and a plant or data source."""

    name: str = "abstract"
    dt: float = 0.5
    is_simulated: bool = False
    lookback_hours: float = 8.0

    @property
    def delay_steps(self) -> int:
        return 1

    @abstractmethod
    def fetch_historical_closed_loop(
        self, lookback_hours: float = 8.0, **kwargs: Any
    ) -> dict[str, Any]:
        """Fetch historical closed-loop operational data.

        Expected return dict keys:
            dt (float), t (list[float]), y (list[float]), u (list[float]),
            r (optional list[float]), u_delayed (optional list[float]),
            disturbance (optional list[float]), initial_pid (optional dict),
            n_samples (int).
        """

    @abstractmethod
    def read_live_measurement(self) -> dict[str, Any]:
        """Read the latest plant measurement (called every `dt` seconds).

        Expected return dict keys:
            y (float), sp (optional float), u_feedback (optional float),
            disturbance (optional float), timestamp (optional float).
        """

    @abstractmethod
    def write_pid_output(
        self,
        u: float,
        pid_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send computed valve opening `u` (and optional updated PID gains) online."""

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
            "delay_steps": self.delay_steps,
        }


class SimulatedPlantInterface(PlantDataInterface):
    """Default interface wrapping the random unknown FOPDT ProcessGymEnv."""

    def __init__(
        self,
        seed: int | None = None,
        dt: float = 0.5,
        noise_std: float = 0.25,
        lookback_hours: float = 8.0,
    ) -> None:
        self.name = "simulated_fopdt"
        self.dt = float(dt)
        self.noise_std = float(noise_std)
        self.is_simulated = True
        self.lookback_hours = float(lookback_hours)
        self.seed = seed
        self.env = ProcessGymEnv(seed=seed, dt=self.dt, noise_std=self.noise_std)
        self._last_obs = 0.0
        self._last_info: dict[str, Any] = {}

    @property
    def delay_steps(self) -> int:
        return self.env.delay_steps

    def reset(
        self,
        seed: int | None = None,
        initial_y: float = 0.0,
        initial_u: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        obs, info = self.env.reset(
            seed=seed, initial_y=initial_y, initial_u=initial_u
        )
        self._last_obs = obs
        self._last_info = info
        return {"obs": obs, "info": info}

    def fetch_historical_closed_loop(
        self,
        lookback_hours: float = 8.0,
        duration: float = 300.0,
        seed: int | None = None,
        initial_pid: dict[str, float] | None = None,
        include_quiet_margins: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return generate_closed_loop_data(
            self.env,
            duration=float(duration),
            seed=seed,
            initial_pid=initial_pid,
            noise_std=self.noise_std,
            disturbance_std=0.4,
            include_quiet_margins=include_quiet_margins,
        )

    def read_live_measurement(self) -> dict[str, Any]:
        return {
            "y": float(self._last_obs),
            "timestamp": float(self._last_info.get("t", 0.0)),
        }

    def write_pid_output(
        self,
        u: float,
        pid_params: dict[str, Any] | None = None,
        disturbance: float | None = None,
        auto_disturbance: bool = False,
        disturbance_scale: float = 1.0,
        add_noise: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        next_obs, reward, terminated, truncated, info = self.env.step(
            action=u,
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
    """Adapter template for connecting live 5-second online data & 8-hour history.

    Either pass callables:
        iface = OnlinePlantInterface(
            fetch_history_fn=my_query_8h_history,
            read_live_fn=my_read_pv_5s,
            write_output_fn=my_write_valve_5s,
            dt=5.0,
            lookback_hours=8.0,
        )
    Or subclass `OnlinePlantInterface` and override the three methods.
    """

    def __init__(
        self,
        dt: float = 5.0,
        lookback_hours: float = 8.0,
        name: str = "online_plant",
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
                "to pull the past 8 hours of closed-loop (y, u, r) data."
            )
        raw = self._fetch_history_fn(lookback_hours=hours, dt=self.dt, **kwargs)
        y_list = [float(v) for v in raw["y"]]
        u_list = [float(v) for v in raw["u"]]
        n = len(y_list)
        dt_val = float(raw.get("dt", self.dt))
        t_list = (
            [float(v) for v in raw["t"]]
            if "t" in raw and raw["t"] is not None
            else [round(k * dt_val, 3) for k in range(n)]
        )
        r_list = (
            [float(v) for v in raw["r"]]
            if "r" in raw and raw["r"] is not None
            else y_list[:]
        )
        u_del = (
            [float(v) for v in raw["u_delayed"]]
            if "u_delayed" in raw and raw["u_delayed"] is not None
            else u_list[:]
        )
        d_list = (
            [float(v) for v in raw["disturbance"]]
            if "disturbance" in raw and raw["disturbance"] is not None
            else [0.0] * n
        )
        return {
            "dt": dt_val,
            "t": t_list,
            "r": r_list,
            "y": y_list,
            "u": u_list,
            "u_delayed": u_del,
            "disturbance": d_list,
            "initial_pid": raw.get("initial_pid", default_initial_pid(dt=dt_val)),
            "n_samples": n,
        }

    def read_live_measurement(self) -> dict[str, Any]:
        if self._read_live_fn is None:
            raise NotImplementedError(
                "Implement read_live_measurement() or pass read_live_fn "
                "to read the latest online PV every 5 seconds."
            )
        sample = self._read_live_fn()
        return {
            "y": float(sample["y"]),
            "sp": float(sample["sp"]) if "sp" in sample and sample["sp"] is not None else None,
            "disturbance": float(sample.get("disturbance", 0.0)),
            "timestamp": float(sample.get("timestamp", time.time())),
        }

    def write_pid_output(
        self,
        u: float,
        pid_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._write_output_fn is None:
            raise NotImplementedError(
                "Implement write_pid_output() or pass write_output_fn "
                "to write valve opening u back to your DCS/PLC/API every 5 seconds."
            )
        self._step_counter += 1
        ack = self._write_output_fn(u=float(u), pid_params=pid_params, **kwargs)
        if pid_params is not None and self._push_pid_params_fn is not None:
            self._push_pid_params_fn(pid_params)
        return {
            "ok": True,
            "u_written": float(u),
            "step": self._step_counter,
            "ack": ack,
        }


class ExampleOnlinePlantInterface(OnlinePlantInterface):
    """Runnable example showing how to connect an 8-hour historian + 5s live loop.

    Replace the simulated body inside `_read_historian` / `read_live_measurement`
    / `write_pid_output` with your OPC-UA, Modbus, SQL, InfluxDB, or REST API client.
    """

    def __init__(self, dt: float = 5.0, lookback_hours: float = 8.0) -> None:
        super().__init__(dt=dt, lookback_hours=lookback_hours, name="example_online_5s")
        self._sim_env = ProcessGymEnv(seed=2026, dt=dt, noise_std=0.2)
        self._sim_y, _ = self._sim_env.reset(seed=2026, initial_y=0.0, initial_u=0.0)
        self._last_u = 0.0
        self._t = 0.0

    def fetch_historical_closed_loop(
        self, lookback_hours: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        # Example: 8 hours at 5s sampling -> 5760 samples (mostly quiet + excited window)
        hours = self.lookback_hours if lookback_hours is None else float(lookback_hours)
        n_total = max(200, int(round(hours * 3600.0 / self.dt)))
        # Build synthetic 8h log: idle -> 1.5h excited -> idle
        excited_len = min(n_total, max(160, int(round(1.5 * 3600.0 / self.dt))))
        lead_len = max(0, (n_total - excited_len) // 2)
        data = generate_closed_loop_data(
            self._sim_env,
            duration=excited_len * self.dt,
            seed=202601,
            initial_pid={"kp": 0.2, "ki": 0.02, "kd": 0.0, "output_high_limit": 100.0},
            noise_std=0.2,
            disturbance_std=0.35,
            include_quiet_margins=False,
        )
        tail_len = n_total - lead_len - len(data["y"])
        idle_y = [round(35.0 + 0.15 * math.sin(k * 0.05), 3) for k in range(lead_len)]
        idle_u = [round(25.0 + 0.08 * math.cos(k * 0.05), 3) for k in range(lead_len)]
        tail_y = [round(35.0 + 0.15 * math.sin(k * 0.05), 3) for k in range(tail_len)]
        tail_u = [round(25.0 + 0.08 * math.cos(k * 0.05), 3) for k in range(tail_len)]
        y_all = idle_y + data["y"] + tail_y
        u_all = idle_u + data["u"] + tail_u
        r_all = [35.0] * lead_len + data["r"] + [35.0] * tail_len
        t_all = [round(k * self.dt, 2) for k in range(len(y_all))]
        return {
            "dt": self.dt,
            "t": t_all,
            "r": r_all,
            "y": y_all,
            "u": u_all,
            "u_delayed": u_all,
            "disturbance": [0.0] * len(y_all),
            "initial_pid": data["initial_pid"],
            "n_samples": len(y_all),
        }

    def read_live_measurement(self) -> dict[str, Any]:
        return {"y": float(self._sim_y), "timestamp": self._t}

    def write_pid_output(
        self, u: float, pid_params: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        self._last_u = float(u)
        next_obs, _, _, _, info = self._sim_env.step(
            action=self._last_u, auto_disturbance=True, add_noise=True
        )
        self._sim_y = next_obs
        self._t = float(info["t"])
        return {"ok": True, "u_written": self._last_u, "y_next": next_obs, "t": self._t}


class OnlineControlLoop:
    """Headless production loop: tune from 8h history, then step PID every 5 seconds."""

    def __init__(
        self,
        interface: PlantDataInterface,
        initial_pid: dict[str, float] | None = None,
    ) -> None:
        self.interface = interface
        cfg = default_initial_pid(dt=interface.dt)
        if initial_pid:
            cfg.update(initial_pid)
        self.controller = PIDController(
            PIDConfig(
                kp=float(cfg["kp"]),
                ki=float(cfg["ki"]),
                kd=float(cfg["kd"]),
                dt=interface.dt,
                output_low_limit=float(cfg.get("output_low_limit", 0.0)),
                output_high_limit=float(cfg.get("output_high_limit", 100.0)),
                deriv_filter_alpha=float(cfg.get("deriv_filter_alpha", 0.5)),
            )
        )
        self.last_tune_result: dict[str, Any] | None = None

    def tune_from_history(
        self,
        bounds: Sequence[Sequence[float]],
        lookback_hours: float = 8.0,
        allow_integral: bool = False,
        select_excited_window: bool = True,
        tau_m: float | None = None,
    ) -> dict[str, Any]:
        hist = self.interface.fetch_historical_closed_loop(lookback_hours=lookback_hours)
        res = vrft_tune(
            y=np.asarray(hist["y"], dtype=float),
            u=np.asarray(hist["u"], dtype=float),
            bounds=bounds,
            dt=float(hist.get("dt", self.interface.dt)),
            r=np.asarray(hist["r"], dtype=float) if hist.get("r") is not None else None,
            tau_m=tau_m,
            allow_integral=allow_integral,
            select_excited_window=select_excited_window,
        )
        self.controller.update_params(
            kp=res["kp"],
            ki=res["ki"],
            kd=res["kd"],
            output_high_limit=res["output_high_limit"],
            output_low_limit=res["output_low_limit"],
            bumpless=True,
        )
        self.last_tune_result = res
        return res

    def run_forever(
        self,
        setpoint_fn: Callable[[], float],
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
            sp = float(setpoint_fn())
            ctrl = self.controller.compute(setpoint=sp, measurement=pv)
            ack = self.interface.write_pid_output(
                u=ctrl["u"], pid_params=self.last_tune_result
            )
            record = {
                "cycle": cycle,
                "timestamp": sample.get("timestamp", time.time()),
                "sp": sp,
                "y": pv,
                "u": ctrl["u"],
                "output_high_limit": ctrl["output_high_limit"],
                "saturated_high": ctrl["saturated_high"],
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
    """Dynamically load a PlantDataInterface from `"simulated"` or `"module:ClassName"`."""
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
