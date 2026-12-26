"""HTTP backend bridging PlantDataInterface (Simulated FOPDT or Online 5s/8h),
PIDController, VRFTTuner, and the interactive index.html visualization dashboard.

Run (default simulated plant):
    python server.py

Run (custom online 5-second live + 8-hour historical provider):
    python server.py --provider my_online_adapter:MyPlantInterface --dt 5.0 --lookback-hours 8.0
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import threading
from typing import Any
from urllib.parse import urlparse

from data_interface import (
    PlantDataInterface,
    SimulatedPlantInterface,
    load_interface_from_spec,
)
from pid_controller import (
    ClosedLoopRunner,
    PIDConfig,
    PIDController,
    compute_trajectory_kpis,
)
from plant_env import build_comparison_profile, default_initial_pid
from vrft_tuner import VRFTResult, VRFTTuner


BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"


class SimulationSession:
    """Thread-safe holder for the active data interface, training data, and live loop."""

    def __init__(self, data_interface: PlantDataInterface | None = None) -> None:
        self.lock = threading.Lock()
        self.interface: PlantDataInterface = (
            SimulatedPlantInterface(dt=0.5, lookback_hours=8.0)
            if data_interface is None
            else data_interface
        )
        self.dt = float(self.interface.dt)
        self.plant_seed: int | None = None
        self.training_data: dict[str, Any] | None = None
        self.initial_pid_cfg: dict[str, Any] = default_initial_pid(dt=self.dt)
        self.vrft_result: VRFTResult | None = None
        self.comparison: dict[str, Any] | None = None
        self.live_controller: PIDController | None = None
        self.live_mode: str = "initial_pid"
        self.current_y: float = 0.0
        self.last_u: float = 0.0
        self.last_error: float = 0.0
        self.live_history: dict[str, list[Any]] = {
            "t": [],
            "sp": [],
            "y": [],
            "u": [],
            "u_delayed": [],
            "disturbance": [],
            "saturated_high": [],
        }
        self._tuner = VRFTTuner(deriv_filter_alpha=0.5)

        if self.interface.is_simulated:
            self.create_new_plant(seed=None, auto_collect=True)
        else:
            self.reset_live_sim()
            try:
                self.collect_training_data(
                    lookback_hours=self.interface.lookback_hours
                )
            except NotImplementedError:
                pass

    def _make_controller(self, cfg_dict: dict[str, Any]) -> PIDController:
        return PIDController(
            PIDConfig(
                kp=float(cfg_dict["kp"]),
                ki=float(cfg_dict["ki"]),
                kd=float(cfg_dict["kd"]),
                dt=self.dt,
                output_low_limit=float(cfg_dict.get("output_low_limit", 0.0)),
                output_high_limit=float(cfg_dict.get("output_high_limit", 100.0)),
                deriv_filter_alpha=float(cfg_dict.get("deriv_filter_alpha", 0.5)),
            )
        )

    def _clear_live_history(self) -> None:
        self.live_history = {
            "t": [],
            "sp": [],
            "y": [],
            "u": [],
            "u_delayed": [],
            "disturbance": [],
            "saturated_high": [],
        }

    def create_new_plant(
        self, seed: int | None = None, auto_collect: bool = True
    ) -> dict[str, Any]:
        if not self.interface.is_simulated:
            # In online mode, just refresh historical data from the connected interface
            self.collect_training_data(lookback_hours=self.interface.lookback_hours)
            return self.get_state_dict()

        if seed is None:
            seed = random.SystemRandom().randint(1, 999999)
        else:
            seed = int(seed)

        self.plant_seed = seed
        self.interface = SimulatedPlantInterface(
            seed=seed,
            dt=self.dt,
            noise_std=0.25,
            lookback_hours=self.interface.lookback_hours,
        )
        self.initial_pid_cfg = default_initial_pid(dt=self.dt)
        self.vrft_result = None
        self.comparison = None
        self.training_data = None
        self.live_mode = "initial_pid"
        self.reset_live_sim()

        if auto_collect:
            self.collect_training_data(duration=300.0, seed=seed + 101)

        return self.get_state_dict()

    def collect_training_data(
        self,
        duration: float = 300.0,
        lookback_hours: float | None = None,
        seed: int | None = None,
        initial_pid: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if initial_pid:
            merged = default_initial_pid(dt=self.dt)
            merged.update(initial_pid)
            self.initial_pid_cfg = merged

        hours = (
            self.interface.lookback_hours
            if lookback_hours is None
            else float(lookback_hours)
        )
        data_seed = (
            seed if seed is not None else random.SystemRandom().randint(1, 999999)
        )
        self.training_data = self.interface.fetch_historical_closed_loop(
            lookback_hours=hours,
            duration=float(duration),
            seed=data_seed,
            initial_pid=self.initial_pid_cfg,
            include_quiet_margins=True,
        )
        self.initial_pid_cfg = dict(
            self.training_data.get("initial_pid", default_initial_pid(dt=self.dt))
        )
        self.initial_pid_cfg["dt"] = float(self.training_data.get("dt", self.dt))
        return self.training_data

    def tune_vrft(
        self,
        tau_m: float | None = None,
        target_max_sp: float | None = None,
        allow_integral: bool = False,
        bounds: list[list[float]] | None = None,
        select_excited_window: bool = True,
    ) -> dict[str, Any]:
        if self.training_data is None:
            self.collect_training_data()
        assert self.training_data is not None

        td = self.training_data
        result = self._tuner.tune(
            u=td["u"],
            y=td["y"],
            dt=td["dt"],
            r=td.get("r"),
            bounds=bounds,
            tau_m=tau_m,
            target_max_sp=target_max_sp,
            output_low_limit=0.0,
            allow_integral=bool(allow_integral),
            select_excited_window=bool(select_excited_window),
        )
        self.vrft_result = result

        # Synchronized Before vs After comparison (available in simulated mode)
        env_template = self.interface.clone_for_comparison(
            seed=(self.plant_seed or 42) + 505
        )
        if env_template is not None:
            comp_seed = (self.plant_seed or 42) + 505
            setpoints, disturbances = build_comparison_profile(
                duration=180.0,
                dt=self.dt,
                seed=comp_seed,
                disturbance_scale=1.0,
            )

            env_init = env_template.clone_with_same_plant(seed=comp_seed + 1)
            ctrl_init = self._make_controller(self.initial_pid_cfg)
            ep_init = ClosedLoopRunner(env_init, ctrl_init).run_episode(
                setpoints=setpoints,
                disturbances=disturbances,
                add_noise=True,
                seed=comp_seed + 1,
            )

            env_vrft = env_template.clone_with_same_plant(seed=comp_seed + 1)
            ctrl_vrft = self._make_controller(result.to_dict())
            ep_vrft = ClosedLoopRunner(env_vrft, ctrl_vrft).run_episode(
                setpoints=setpoints,
                disturbances=disturbances,
                add_noise=True,
                seed=comp_seed + 1,
            )

            iae_init = ep_init["kpis"]["iae"]
            iae_vrft = ep_vrft["kpis"]["iae"]
            iae_improv = (
                round(100.0 * (iae_init - iae_vrft) / max(iae_init, 1e-6), 1)
                if iae_init > 0
                else 0.0
            )

            rmse_init = ep_init["kpis"]["rmse"]
            rmse_vrft = ep_vrft["kpis"]["rmse"]
            rmse_improv = (
                round(100.0 * (rmse_init - rmse_vrft) / max(rmse_init, 1e-6), 1)
                if rmse_init > 0
                else 0.0
            )

            self.comparison = {
                "t": ep_init["t"],
                "sp": setpoints,
                "disturbance": disturbances,
                "initial": ep_init,
                "vrft": ep_vrft,
                "improvements": {
                    "iae_reduction_pct": iae_improv,
                    "rmse_reduction_pct": rmse_improv,
                },
            }
        else:
            self.comparison = None

        return {
            "vrft_result": result.to_dict(),
            "comparison": self.comparison,
            "initial_pid": self.initial_pid_cfg,
        }

    def reset_live_sim(self) -> dict[str, Any]:
        live_seed = (self.plant_seed or 1) + 9001
        res = self.interface.reset(seed=live_seed, initial_y=0.0, initial_u=0.0)
        info = res.get("info", {})
        obs = float(res.get("obs", 0.0))
        if not self.interface.is_simulated:
            try:
                sample = self.interface.read_live_measurement()
                obs = float(sample["y"])
            except Exception:
                obs = 0.0

        self.current_y = obs
        self.last_u = 0.0
        self.last_error = 0.0
        active_cfg = (
            self.vrft_result.to_dict()
            if (self.live_mode == "vrft_pid" and self.vrft_result is not None)
            else self.initial_pid_cfg
        )
        self.live_controller = self._make_controller(active_cfg)
        self.live_controller.reset(initial_output=0.0)
        self._clear_live_history()
        buf = info.get("delay_buffer", [0.0] * self.interface.delay_steps)
        return {
            "y": round(obs, 4),
            "u": 0.0,
            "u_delayed": 0.0,
            "t": 0.0,
            "delay_steps": self.interface.delay_steps,
            "delay_buffer": [round(float(v), 2) for v in buf],
            "mode": self.live_mode,
        }

    def _apply_mode_controller(
        self, mode: str, custom_pid: dict[str, Any] | None, setpoint: float
    ) -> None:
        assert self.live_controller is not None
        prev_mode = self.live_mode
        self.live_mode = mode

        if mode == "open_loop":
            return

        if mode == "vrft_pid" and self.vrft_result is not None:
            cfg = self.vrft_result.to_dict()
        elif mode == "custom_pid" and custom_pid is not None:
            cfg = dict(self.initial_pid_cfg)
            cfg.update(custom_pid)
        else:
            cfg = self.initial_pid_cfg

        if prev_mode == "open_loop":
            self.live_controller.update_params(
                kp=cfg["kp"],
                ki=cfg["ki"],
                kd=cfg["kd"],
                output_high_limit=cfg.get("output_high_limit", 100.0),
                output_low_limit=cfg.get("output_low_limit", 0.0),
                deriv_filter_alpha=cfg.get("deriv_filter_alpha", 0.5),
                bumpless=False,
            )
            self.live_controller.sync_manual_output(
                self.last_u, error=(setpoint - self.current_y)
            )
        else:
            self.live_controller.update_params(
                kp=cfg["kp"],
                ki=cfg["ki"],
                kd=cfg["kd"],
                output_high_limit=cfg.get("output_high_limit", 100.0),
                output_low_limit=cfg.get("output_low_limit", 0.0),
                deriv_filter_alpha=cfg.get("deriv_filter_alpha", 0.5),
                bumpless=(prev_mode != mode),
            )

    def step_live(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.live_controller is not None
        mode = str(payload.get("mode", self.live_mode))
        setpoint = float(payload.get("setpoint", 50.0))
        manual_u = float(payload.get("manual_u", self.last_u))
        auto_dist = bool(payload.get("auto_disturbance", False))
        dist_scale = float(payload.get("disturbance_scale", 1.0))
        manual_dist = payload.get("manual_disturbance", None)
        custom_pid = payload.get("custom_pid", None)
        n_steps = max(1, min(10, int(payload.get("n_steps", 1))))

        self._apply_mode_controller(mode, custom_pid, setpoint)

        steps_out: list[dict[str, Any]] = []
        for idx in range(n_steps):
            dist_arg: float | None = None
            if manual_dist is not None and idx == 0:
                dist_arg = float(manual_dist)

            if not self.interface.is_simulated:
                sample = self.interface.read_live_measurement()
                self.current_y = float(sample["y"])
                if sample.get("sp") is not None:
                    setpoint = float(sample["sp"])

            if mode == "open_loop":
                u_cmd = min(max(manual_u, 0.0), 100.0)
                u_raw = u_cmd
                err = setpoint - self.current_y
                p_term = 0.0
                i_term = 0.0
                d_term = 0.0
                sat_high = False
                sat_low = False
                high_lim = 100.0
                active_params = None
            else:
                ctrl = self.live_controller.compute(
                    setpoint=setpoint, measurement=self.current_y
                )
                u_cmd = ctrl["u"]
                u_raw = ctrl["u_raw"]
                err = ctrl["error"]
                p_term = ctrl["p_term"]
                i_term = ctrl["i_term"]
                d_term = ctrl["d_term"]
                sat_high = bool(ctrl["saturated_high"])
                sat_low = bool(ctrl["saturated_low"])
                high_lim = float(ctrl["output_high_limit"])
                active_params = self.live_controller.config.to_dict()

            write_res = self.interface.write_pid_output(
                u=u_cmd,
                pid_params=active_params,
                disturbance=dist_arg,
                auto_disturbance=auto_dist,
                disturbance_scale=dist_scale,
                add_noise=True,
            )

            if self.interface.is_simulated:
                info = write_res["info"]
                next_obs = float(write_res["y"])
                reward = float(write_res["reward"])
                terminated = bool(write_res["terminated"])
                truncated = bool(write_res["truncated"])
                t_val = round(float(info["t"]), 4)
                step_num = int(info["step"])
                y_clean = round(float(info["y_clean"]), 4)
                u_del = round(float(info["u_delayed"]), 4)
                dist_val = round(float(info["disturbance"]), 4)
                delay_buf = [round(float(v), 2) for v in info["delay_buffer"]]
            else:
                next_obs = float(write_res.get("y_next", self.current_y))
                reward = -abs(next_obs - setpoint)
                terminated = False
                truncated = False
                step_num = int(write_res.get("step", len(self.live_history["t"]) + 1))
                t_val = round(float(write_res.get("t", step_num * self.dt)), 4)
                y_clean = round(next_obs, 4)
                u_del = round(u_cmd, 4)
                dist_val = 0.0
                delay_buf = [round(u_cmd, 2)]

            self.current_y = next_obs
            self.last_u = u_cmd
            self.last_error = err

            rec = {
                "t": t_val,
                "step": step_num,
                "mode": mode,
                "sp": round(setpoint, 3),
                "y": round(next_obs, 4),
                "y_clean": y_clean,
                "u": round(u_cmd, 4),
                "u_raw": round(u_raw, 4),
                "u_delayed": u_del,
                "disturbance": dist_val,
                "error": round(err, 4),
                "p_term": round(p_term, 3),
                "i_term": round(i_term, 3),
                "d_term": round(d_term, 3),
                "saturated_high": sat_high,
                "saturated_low": sat_low,
                "output_high_limit": round(high_lim, 2),
                "reward": round(reward, 4),
                "terminated": terminated,
                "truncated": truncated,
                "delay_buffer": delay_buf,
            }
            steps_out.append(rec)

            h = self.live_history
            h["t"].append(rec["t"])
            h["sp"].append(rec["sp"])
            h["y"].append(rec["y"])
            h["u"].append(rec["u"])
            h["u_delayed"].append(rec["u_delayed"])
            h["disturbance"].append(rec["disturbance"])
            h["saturated_high"].append(rec["saturated_high"])
            max_hist = 400
            if len(h["t"]) > max_hist:
                for key in h:
                    del h[key][:-max_hist]

        h = self.live_history
        kpis = compute_trajectory_kpis(
            t=h["t"],
            sp=h["sp"],
            y=h["y"],
            u=h["u"],
            saturated_high=h["saturated_high"],
            dt=self.dt,
        )
        return {
            "steps": steps_out,
            "kpis": kpis,
            "delay_steps": self.interface.delay_steps,
            "mode": mode,
        }

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "plant_seed": self.plant_seed,
            "has_plant": True,
            "data_source": self.interface.info_dict(),
            "delay_steps": self.interface.delay_steps,
            "initial_pid": self.initial_pid_cfg,
            "vrft_result": self.vrft_result.to_dict() if self.vrft_result else None,
            "has_training_data": self.training_data is not None,
            "training_data": self.training_data,
            "comparison": self.comparison,
            "live_mode": self.live_mode,
            "current_y": round(self.current_y, 4),
            "last_u": round(self.last_u, 4),
            "live_steps": len(self.live_history["t"]),
        }

    def reveal_plant(self) -> dict[str, Any]:
        revealed = self.interface.reveal_true_params()
        return revealed if revealed is not None else {}


SESSION: SimulationSession = SimulationSession()


class VRFTRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving index.html and JSON API endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        content_len = int(self.headers.get("Content-Length", "0"))
        if content_len <= 0:
            return {}
        raw = self.rfile.read(content_len).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": "index.html not found"}
                )
                return
            html_bytes = INDEX_HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if path == "/api/state":
            with SESSION.lock:
                self._send_json(HTTPStatus.OK, SESSION.get_state_dict())
            return

        if path == "/api/reveal_plant":
            with SESSION.lock:
                self._send_json(HTTPStatus.OK, SESSION.reveal_plant())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"}
            )
            return

        try:
            with SESSION.lock:
                if path == "/api/new_plant":
                    raw_seed = body.get("seed", None)
                    seed = int(raw_seed) if raw_seed not in (None, "") else None
                    auto_collect = bool(body.get("auto_collect", True))
                    res = SESSION.create_new_plant(
                        seed=seed, auto_collect=auto_collect
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/collect_data":
                    duration = float(body.get("duration", 300.0))
                    raw_hours = body.get("lookback_hours", None)
                    lookback_hours = (
                        float(raw_hours) if raw_hours not in (None, "") else None
                    )
                    raw_seed = body.get("seed", None)
                    seed = int(raw_seed) if raw_seed not in (None, "") else None
                    initial_pid = body.get("initial_pid", None)
                    td = SESSION.collect_training_data(
                        duration=duration,
                        lookback_hours=lookback_hours,
                        seed=seed,
                        initial_pid=initial_pid,
                    )
                    self._send_json(HTTPStatus.OK, {"training_data": td})
                    return

                if path == "/api/tune_vrft":
                    raw_tau_m = body.get("tau_m", None)
                    tau_m = float(raw_tau_m) if raw_tau_m not in (None, "") else None
                    raw_max_sp = body.get("target_max_sp", None)
                    target_max_sp = (
                        float(raw_max_sp) if raw_max_sp not in (None, "") else None
                    )
                    allow_i = bool(body.get("allow_integral", False))
                    bounds = body.get("bounds", None)
                    select_pe = bool(body.get("select_excited_window", True))
                    res = SESSION.tune_vrft(
                        tau_m=tau_m,
                        target_max_sp=target_max_sp,
                        allow_integral=allow_i,
                        bounds=bounds,
                        select_excited_window=select_pe,
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/reset_sim":
                    res = SESSION.reset_live_sim()
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/step":
                    res = SESSION.step_live(body)
                    self._send_json(HTTPStatus.OK, res)
                    return

        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})


def main() -> None:
    global SESSION
    parser = argparse.ArgumentParser(description="VRFT PID/PD Tuning Web Server")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="TCP port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--provider",
        default="simulated",
        help="Data provider: 'simulated' (default) or 'module_name:ClassName'",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Sampling period in seconds (default: 0.5 for simulated, 5.0 for online)",
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=8.0,
        help="Historical lookback window in hours for online mode (default: 8.0)",
    )
    args = parser.parse_args()

    iface = load_interface_from_spec(
        spec=args.provider,
        dt=args.dt,
        lookback_hours=args.lookback_hours,
    )
    SESSION = SimulationSession(data_interface=iface)

    server = ThreadingHTTPServer((args.host, args.port), VRFTRequestHandler)
    print(f"VRFT PID/PD Workbench running at http://{args.host}:{args.port}")
    print(
        f"Data provider: {iface.name} "
        f"(simulated={iface.is_simulated}, dt={iface.dt}s, lookback={iface.lookback_hours}h)"
    )
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
