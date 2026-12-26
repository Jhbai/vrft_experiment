"""HTTP backend for Dual-Side Acid-Base pH Gap Control & IV-VRFT Workbench.

Default (random unknown dual-side pH plant):
    python server.py

Online 5-second live + 8-hour historical data:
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
    DualClosedLoopRunner,
    DualGapPIDController,
    GapControllerConfig,
    PIDConfig,
    compute_gap_kpis,
)
from plant_env import build_comparison_profile, default_initial_dual_pid
from vrft_tuner import DualVRFTResult, DualVRFTTuner


BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"


class SimulationSession:
    """Thread-safe holder for dual-side pH plant, training data, and live Gap Control."""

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
        self.initial_pid_cfg: dict[str, Any] = default_initial_dual_pid(dt=self.dt)
        self.vrft_result: DualVRFTResult | None = None
        self.comparison: dict[str, Any] | None = None
        self.live_controller: DualGapPIDController | None = None
        self.live_mode: str = "initial_pid"
        self.current_y: float = 7.0
        self.last_ua: float = 0.0
        self.last_ub: float = 0.0
        self.live_acid_area: float = 0.0
        self.live_base_area: float = 0.0
        self.live_history: dict[str, list[Any]] = self._empty_history()
        self._tuner = DualVRFTTuner(deriv_filter_alpha=0.5)

        if self.interface.is_simulated:
            self.create_new_plant(seed=None, auto_collect=True)
        else:
            self.reset_live_sim()
            try:
                self.collect_training_data(lookback_hours=self.interface.lookback_hours)
            except NotImplementedError:
                pass

    def _empty_history(self) -> dict[str, list[Any]]:
        return {
            "t": [],
            "y": [],
            "sp_acid": [],
            "sp_base": [],
            "ua": [],
            "ub": [],
            "ua_delayed": [],
            "ub_delayed": [],
            "disturbance": [],
            "saturated_high_a": [],
            "saturated_high_b": [],
        }

    def _make_dual_controller(
        self,
        acid_cfg: dict[str, Any],
        base_cfg: dict[str, Any],
        sp_acid: float = 7.5,
        sp_base: float = 6.5,
    ) -> DualGapPIDController:
        return DualGapPIDController(
            GapControllerConfig(
                acid=PIDConfig(
                    kp=float(acid_cfg["kp"]),
                    ki=float(acid_cfg["ki"]),
                    kd=float(acid_cfg["kd"]),
                    dt=self.dt,
                    output_low_limit=float(acid_cfg.get("output_low_limit", 0.0)),
                    output_high_limit=float(acid_cfg.get("output_high_limit", 100.0)),
                    deriv_filter_alpha=float(acid_cfg.get("deriv_filter_alpha", 0.5)),
                ),
                base=PIDConfig(
                    kp=float(base_cfg["kp"]),
                    ki=float(base_cfg["ki"]),
                    kd=float(base_cfg["kd"]),
                    dt=self.dt,
                    output_low_limit=float(base_cfg.get("output_low_limit", 0.0)),
                    output_high_limit=float(base_cfg.get("output_high_limit", 100.0)),
                    deriv_filter_alpha=float(base_cfg.get("deriv_filter_alpha", 0.5)),
                ),
                sp_acid=float(sp_acid),
                sp_base=float(sp_base),
            )
        )

    def create_new_plant(
        self, seed: int | None = None, auto_collect: bool = True
    ) -> dict[str, Any]:
        if not self.interface.is_simulated:
            self.collect_training_data(lookback_hours=self.interface.lookback_hours)
            return self.get_state_dict()

        seed = random.SystemRandom().randint(1, 999999) if seed is None else int(seed)
        self.plant_seed = seed
        self.interface = SimulatedPlantInterface(
            seed=seed,
            dt=self.dt,
            noise_std=0.03,
            lookback_hours=self.interface.lookback_hours,
        )
        self.initial_pid_cfg = default_initial_dual_pid(dt=self.dt)
        self.vrft_result = None
        self.comparison = None
        self.training_data = None
        self.live_mode = "initial_pid"
        self.reset_live_sim()

        if auto_collect:
            self.collect_training_data(duration=720.0, seed=seed + 101)
        return self.get_state_dict()

    def collect_training_data(
        self,
        duration: float = 720.0,
        lookback_hours: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        hours = self.interface.lookback_hours if lookback_hours is None else float(lookback_hours)
        data_seed = seed if seed is not None else random.SystemRandom().randint(1, 999999)
        self.training_data = self.interface.fetch_historical_closed_loop(
            lookback_hours=hours,
            duration=float(duration),
            seed=data_seed,
            initial_pid=self.initial_pid_cfg,
            include_quiet_margins=True,
        )
        if self.training_data.get("initial_pid"):
            self.initial_pid_cfg = self.training_data["initial_pid"]
        return self.training_data

    def tune_vrft(
        self,
        bounds: list[list[float]] | None = None,
        allow_integral_acid: bool = False,
        allow_integral_base: bool = False,
        select_excited_window: bool = True,
        tau_m_acid: float | None = None,
        tau_m_base: float | None = None,
        pd_dc_gain_acid: float | None = None,
        pd_dc_gain_base: float | None = None,
        sp_acid: float = 7.5,
        sp_base: float = 6.5,
    ) -> dict[str, Any]:
        if self.training_data is None:
            self.collect_training_data()
        assert self.training_data is not None

        td = self.training_data
        result = self._tuner.tune(
            y=td["y"],
            ua=td["ua"],
            ub=td["ub"],
            dt=td["dt"],
            bounds=bounds,
            sp_acid=sp_acid,
            sp_base=sp_base,
            ra=td.get("ra"),
            rb=td.get("rb"),
            tau_m_acid=tau_m_acid,
            tau_m_base=tau_m_base,
            pd_dc_gain_acid=pd_dc_gain_acid,
            pd_dc_gain_base=pd_dc_gain_base,
            allow_integral_acid=allow_integral_acid,
            allow_integral_base=allow_integral_base,
            select_excited_window=select_excited_window,
        )
        self.vrft_result = result

        # Synchronized Before vs After Gap Control comparison (simulated mode)
        env_tpl = self.interface.clone_for_comparison(seed=(self.plant_seed or 42) + 505)
        if env_tpl is not None:
            comp_seed = (self.plant_seed or 42) + 505
            spa_seq, spb_seq, dist_seq = build_comparison_profile(
                duration=220.0,
                dt=self.dt,
                seed=comp_seed,
                disturbance_scale=1.0,
                sp_acid=sp_acid,
                sp_base=sp_base,
            )

            env_init = env_tpl.clone_with_same_plant(seed=comp_seed + 1)
            ctrl_init = self._make_dual_controller(
                self.initial_pid_cfg["acid"],
                self.initial_pid_cfg["base"],
                sp_acid=sp_acid,
                sp_base=sp_base,
            )
            ep_init = DualClosedLoopRunner(env_init, ctrl_init).run_episode(
                sp_acid_seq=spa_seq,
                sp_base_seq=spb_seq,
                disturbances=dist_seq,
                add_noise=True,
                seed=comp_seed + 1,
            )

            env_vrft = env_tpl.clone_with_same_plant(seed=comp_seed + 1)
            ctrl_vrft = self._make_dual_controller(
                result.acid.to_dict(),
                result.base.to_dict(),
                sp_acid=sp_acid,
                sp_base=sp_base,
            )
            ep_vrft = DualClosedLoopRunner(env_vrft, ctrl_vrft).run_episode(
                sp_acid_seq=spa_seq,
                sp_base_seq=spb_seq,
                disturbances=dist_seq,
                add_noise=True,
                seed=comp_seed + 1,
            )

            iae_i = ep_init["kpis"]["gap_iae"]
            iae_v = ep_vrft["kpis"]["gap_iae"]
            rmse_i = ep_init["kpis"]["gap_rmse"]
            rmse_v = ep_vrft["kpis"]["gap_rmse"]
            use_i = ep_init["kpis"]["total_usage"]
            use_v = ep_vrft["kpis"]["total_usage"]

            self.comparison = {
                "t": ep_init["t"],
                "sp_acid": spa_seq,
                "sp_base": spb_seq,
                "disturbance": dist_seq,
                "initial": ep_init,
                "vrft": ep_vrft,
                "improvements": {
                    "gap_iae_reduction_pct": round(100.0 * (iae_i - iae_v) / max(iae_i, 1e-6), 1) if iae_i > 0 else 0.0,
                    "gap_rmse_reduction_pct": round(100.0 * (rmse_i - rmse_v) / max(rmse_i, 1e-6), 1) if rmse_i > 0 else 0.0,
                    "total_usage_reduction_pct": round(100.0 * (use_i - use_v) / max(use_i, 1e-6), 1) if use_i > 0 else 0.0,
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
        res = self.interface.reset(
            seed=live_seed, initial_y=7.0, initial_ua=0.0, initial_ub=0.0
        )
        info = res.get("info", {})
        obs = float(res.get("obs", 7.0))
        if not self.interface.is_simulated:
            try:
                sample = self.interface.read_live_measurement()
                obs = float(sample["y"])
            except Exception:
                obs = 7.0

        self.current_y = obs
        self.last_ua = 0.0
        self.last_ub = 0.0
        self.live_acid_area = 0.0
        self.live_base_area = 0.0
        if self.live_mode == "vrft_pid" and self.vrft_result is not None:
            a_cfg = self.vrft_result.acid.to_dict()
            b_cfg = self.vrft_result.base.to_dict()
            sp_a = self.vrft_result.sp_acid
            sp_b = self.vrft_result.sp_base
        else:
            a_cfg = self.initial_pid_cfg["acid"]
            b_cfg = self.initial_pid_cfg["base"]
            sp_a = self.initial_pid_cfg["sp_acid"]
            sp_b = self.initial_pid_cfg["sp_base"]

        self.live_controller = self._make_dual_controller(a_cfg, b_cfg, sp_a, sp_b)
        self.live_controller.reset()
        self.live_history = self._empty_history()
        return {
            "y": round(obs, 4),
            "ua": 0.0,
            "ub": 0.0,
            "t": 0.0,
            "delay_steps_a": self.interface.delay_steps_a,
            "delay_steps_b": self.interface.delay_steps_b,
            "delay_buffer_a": [round(float(v), 2) for v in info.get("delay_buffer_a", [0.0] * self.interface.delay_steps_a)],
            "delay_buffer_b": [round(float(v), 2) for v in info.get("delay_buffer_b", [0.0] * self.interface.delay_steps_b)],
            "mode": self.live_mode,
        }

    def _apply_mode(self, mode: str, sp_acid: float, sp_base: float) -> None:
        assert self.live_controller is not None
        prev_mode = self.live_mode
        self.live_mode = mode
        if mode == "open_loop":
            return

        if mode == "vrft_pid" and self.vrft_result is not None:
            a_cfg = self.vrft_result.acid.to_dict()
            b_cfg = self.vrft_result.base.to_dict()
        else:
            a_cfg = self.initial_pid_cfg["acid"]
            b_cfg = self.initial_pid_cfg["base"]

        if prev_mode == "open_loop":
            self.live_controller.update_params(
                acid_cfg=a_cfg, base_cfg=b_cfg, sp_acid=sp_acid, sp_base=sp_base, bumpless=False
            )
            self.live_controller.sync_manual_output(self.last_ua, self.last_ub, self.current_y)
        else:
            self.live_controller.update_params(
                acid_cfg=a_cfg, base_cfg=b_cfg, sp_acid=sp_acid, sp_base=sp_base, bumpless=(prev_mode != mode)
            )

    def step_live(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.live_controller is not None
        mode = str(payload.get("mode", self.live_mode))
        sp_base = float(payload.get("sp_base", 6.5))
        sp_acid = max(sp_base + 0.1, float(payload.get("sp_acid", 7.5)))
        manual_ua = float(payload.get("manual_ua", self.last_ua))
        manual_ub = float(payload.get("manual_ub", self.last_ub))
        auto_dist = bool(payload.get("auto_disturbance", False))
        dist_scale = float(payload.get("disturbance_scale", 1.0))
        manual_dist = payload.get("manual_disturbance", None)
        n_steps = max(1, min(10, int(payload.get("n_steps", 1))))

        self._apply_mode(mode, sp_acid, sp_base)

        steps_out: list[dict[str, Any]] = []
        for idx in range(n_steps):
            dist_arg = float(manual_dist) if (manual_dist is not None and idx == 0) else None

            if not self.interface.is_simulated:
                sample = self.interface.read_live_measurement()
                self.current_y = float(sample["y"])
                if sample.get("sp_acid") is not None:
                    sp_acid = float(sample["sp_acid"])
                if sample.get("sp_base") is not None:
                    sp_base = float(sample["sp_base"])

            if mode == "open_loop":
                ua_cmd = min(max(manual_ua, 0.0), 100.0)
                ub_cmd = min(max(manual_ub, 0.0), 100.0)
                sat_a = sat_b = False
                hi_a = hi_b = 100.0
                zone = "open_loop"
                active_params = None
            else:
                ctrl = self.live_controller.compute(
                    measurement=self.current_y, sp_acid=sp_acid, sp_base=sp_base
                )
                ua_cmd = ctrl["ua"]
                ub_cmd = ctrl["ub"]
                sat_a = bool(ctrl["saturated_high_a"])
                sat_b = bool(ctrl["saturated_high_b"])
                hi_a = float(ctrl["output_high_limit_a"])
                hi_b = float(ctrl["output_high_limit_b"])
                zone = str(ctrl["zone"])
                active_params = self.live_controller.config.to_dict()

            write_res = self.interface.write_pid_output(
                ua=ua_cmd,
                ub=ub_cmd,
                pid_params=active_params,
                disturbance=dist_arg,
                auto_disturbance=auto_dist,
                disturbance_scale=dist_scale,
                add_noise=True,
            )

            if self.interface.is_simulated:
                info = write_res["info"]
                next_obs = float(write_res["y"])
                t_val = round(float(info["t"]), 4)
                step_num = int(info["step"])
                ua_del = round(float(info["ua_delayed"]), 4)
                ub_del = round(float(info["ub_delayed"]), 4)
                dist_val = round(float(info["disturbance"]), 4)
                buf_a = [round(float(v), 2) for v in info["delay_buffer_a"]]
                buf_b = [round(float(v), 2) for v in info["delay_buffer_b"]]
            else:
                next_obs = float(write_res.get("y_next", self.current_y))
                step_num = int(write_res.get("step", len(self.live_history["t"]) + 1))
                t_val = round(float(write_res.get("t", step_num * self.dt)), 4)
                ua_del = round(ua_cmd, 4)
                ub_del = round(ub_cmd, 4)
                dist_val = 0.0
                buf_a = [round(ua_cmd, 2)]
                buf_b = [round(ub_cmd, 2)]

            self.current_y = next_obs
            self.last_ua = ua_cmd
            self.last_ub = ub_cmd
            self.live_acid_area += ua_cmd * self.dt
            self.live_base_area += ub_cmd * self.dt

            rec = {
                "t": t_val,
                "step": step_num,
                "mode": mode,
                "y": round(next_obs, 4),
                "sp_acid": round(sp_acid, 3),
                "sp_base": round(sp_base, 3),
                "ua": round(ua_cmd, 4),
                "ub": round(ub_cmd, 4),
                "ua_delayed": ua_del,
                "ub_delayed": ub_del,
                "disturbance": dist_val,
                "acid_area": round(self.live_acid_area, 2),
                "base_area": round(self.live_base_area, 2),
                "total_area": round(self.live_acid_area + self.live_base_area, 2),
                "zone": zone,
                "saturated_high_a": sat_a,
                "saturated_high_b": sat_b,
                "output_high_limit_a": round(hi_a, 2),
                "output_high_limit_b": round(hi_b, 2),
                "delay_buffer_a": buf_a,
                "delay_buffer_b": buf_b,
            }
            steps_out.append(rec)

            h = self.live_history
            for k in ("t", "y", "sp_acid", "sp_base", "ua", "ub", "ua_delayed", "ub_delayed", "disturbance", "saturated_high_a", "saturated_high_b"):
                h[k].append(rec[k])
            if len(h["t"]) > 400:
                for k in h:
                    del h[k][:-400]

        h = self.live_history
        kpis = compute_gap_kpis(
            t=h["t"],
            y=h["y"],
            sp_acid=h["sp_acid"],
            sp_base=h["sp_base"],
            ua=h["ua"],
            ub=h["ub"],
            sat_high_a=h["saturated_high_a"],
            sat_high_b=h["saturated_high_b"],
            dt=self.dt,
        )
        return {
            "steps": steps_out,
            "kpis": kpis,
            "delay_steps_a": self.interface.delay_steps_a,
            "delay_steps_b": self.interface.delay_steps_b,
            "mode": mode,
        }

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "plant_seed": self.plant_seed,
            "data_source": self.interface.info_dict(),
            "delay_steps_a": self.interface.delay_steps_a,
            "delay_steps_b": self.interface.delay_steps_b,
            "initial_pid": self.initial_pid_cfg,
            "vrft_result": self.vrft_result.to_dict() if self.vrft_result else None,
            "has_training_data": self.training_data is not None,
            "training_data": self.training_data,
            "comparison": self.comparison,
            "live_mode": self.live_mode,
        }

    def reveal_plant(self) -> dict[str, Any]:
        rev = self.interface.reveal_true_params()
        return rev if rev is not None else {}


SESSION: SimulationSession = SimulationSession()


class VRFTRequestHandler(BaseHTTPRequestHandler):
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
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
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
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        try:
            with SESSION.lock:
                if path == "/api/new_plant":
                    raw_seed = body.get("seed", None)
                    seed = int(raw_seed) if raw_seed not in (None, "") else None
                    res = SESSION.create_new_plant(seed=seed, auto_collect=bool(body.get("auto_collect", True)))
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/collect_data":
                    duration = float(body.get("duration", 720.0))
                    raw_hours = body.get("lookback_hours", None)
                    hours = float(raw_hours) if raw_hours not in (None, "") else None
                    raw_seed = body.get("seed", None)
                    seed = int(raw_seed) if raw_seed not in (None, "") else None
                    td = SESSION.collect_training_data(duration=duration, lookback_hours=hours, seed=seed)
                    self._send_json(HTTPStatus.OK, {"training_data": td})
                    return

                if path == "/api/tune_vrft":
                    raw_tma = body.get("tau_m_acid", None)
                    raw_tmb = body.get("tau_m_base", None)
                    raw_mua = body.get("pd_dc_gain_acid", None)
                    raw_mub = body.get("pd_dc_gain_base", None)
                    res = SESSION.tune_vrft(
                        bounds=body.get("bounds", None),
                        allow_integral_acid=bool(body.get("allow_integral_acid", False)),
                        allow_integral_base=bool(body.get("allow_integral_base", False)),
                        select_excited_window=bool(body.get("select_excited_window", True)),
                        tau_m_acid=float(raw_tma) if raw_tma not in (None, "") else None,
                        tau_m_base=float(raw_tmb) if raw_tmb not in (None, "") else None,
                        pd_dc_gain_acid=float(raw_mua) if raw_mua not in (None, "") else None,
                        pd_dc_gain_base=float(raw_mub) if raw_mub not in (None, "") else None,
                        sp_acid=float(body.get("sp_acid", 7.5)),
                        sp_base=float(body.get("sp_base", 6.5)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/reset_sim":
                    self._send_json(HTTPStatus.OK, SESSION.reset_live_sim())
                    return

                if path == "/api/step":
                    self._send_json(HTTPStatus.OK, SESSION.step_live(body))
                    return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})


def main() -> None:
    global SESSION
    parser = argparse.ArgumentParser(description="Dual-Side Acid-Base pH VRFT Workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--provider", default="simulated", help="'simulated' or 'module:ClassName'")
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--lookback-hours", type=float, default=8.0)
    args = parser.parse_args()

    iface = load_interface_from_spec(args.provider, dt=args.dt, lookback_hours=args.lookback_hours)
    SESSION = SimulationSession(data_interface=iface)

    server = ThreadingHTTPServer((args.host, args.port), VRFTRequestHandler)
    print(f"Dual-Side Acid-Base pH VRFT Workbench running at http://{args.host}:{args.port}")
    print(f"Provider: {iface.name} (simulated={iface.is_simulated}, dt={iface.dt}s, lookback={iface.lookback_hours}h)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
