"""Comprehensive verification suite for:
1. Pipe delay exactness
2. 10-seed IV-VRFT with quiet margins & PE window detection (PID and PD modes)
3. Direct `vrft_tune(y, u, bounds)` Python API with numpy arrays & tight box bounds
4. 8-hour (5760-sample @ 5s) historian PE segment detection speed & accuracy
5. OnlinePlantInterface + OnlineControlLoop integration (mock 5s live / 8h history)
6. Anti-windup, Output High Limit, and PD (Ki=0) controller behavior
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from data_interface import (
    ExampleOnlinePlantInterface,
    OnlineControlLoop,
    OnlinePlantInterface,
)
from pid_controller import ClosedLoopRunner, PIDConfig, PIDController
from plant_env import (
    ProcessGymEnv,
    build_comparison_profile,
    default_initial_pid,
    generate_closed_loop_data,
)
from vrft_tuner import VRFTTuner, find_excited_segment, vrft_tune


def test_pipe_delay_exactness() -> None:
    env = ProcessGymEnv(seed=123, dt=0.5, noise_std=0.0)
    true_p = env.reveal_true_params()
    d = int(true_p["delay_steps"])
    env.reset(seed=123, initial_y=0.0, initial_u=0.0)

    ys: list[float] = []
    for _ in range(d + 3):
        obs, _, _, _, _ = env.step(action=1.0, disturbance=0.0, add_noise=False)
        ys.append(obs)

    for k in range(d):
        assert ys[k] == 0.0, f"Expected y[{k}] == 0.0 during delay d={d}, got {ys[k]}"
    assert ys[d] > 0.0, f"Expected y[{d}] > 0.0 after delay d={d}, got {ys[d]}"
    print(f"[PASS] Test 1: Pipe delay exactness (d={d} steps, first y[{d}]={ys[d]:.5f})")


def test_multi_seed_vrft_pid_and_pd() -> None:
    seeds = [1, 7, 13, 21, 42, 77, 108, 256, 512, 999]
    tuner = VRFTTuner(deriv_filter_alpha=0.5)
    exact_delays = 0

    print("\nSeed | True (K, tau, d)    | Est (K, d) | PE Window        | R2    | PID (Kp, Ki, Kd)      | PD Ki=0 (Kp, Kd) | PID ΔIAE")
    print("-" * 124)

    for seed in seeds:
        env = ProcessGymEnv(seed=seed, dt=0.5, noise_std=0.25)
        tp = env.reveal_true_params()
        init_pid = default_initial_pid(dt=0.5)
        td = generate_closed_loop_data(
            env,
            duration=300.0,
            seed=seed + 101,
            initial_pid=init_pid,
            noise_std=0.25,
            disturbance_std=0.4,
            include_quiet_margins=True,
        )

        # PID mode (I ON, D ON) with automatic PE selection
        res_pid = tuner.tune(
            u=td["u"],
            y=td["y"],
            dt=td["dt"],
            r=td["r"],
            allow_integral=True,
            select_excited_window=True,
        )
        ex = res_pid.excitation
        assert ex["enabled"] and ex["selected_samples"] < ex["total_samples"], (
            f"Seed {seed}: PE detector failed to trim quiet margins "
            f"({ex['selected_samples']}/{ex['total_samples']})"
        )
        d_err = abs(res_pid.estimated_delay_steps - tp["delay_steps"])
        assert d_err <= 1, (
            f"Seed {seed}: delay est {res_pid.estimated_delay_steps} vs true {tp['delay_steps']}"
        )
        if d_err == 0:
            exact_delays += 1
        assert res_pid.vrft_fit_r2 >= 0.85, f"Seed {seed}: low R2={res_pid.vrft_fit_r2}"

        # PD mode (I OFF, D ON)
        res_pd = tuner.tune(
            u=td["u"],
            y=td["y"],
            dt=td["dt"],
            r=td["r"],
            allow_integral=False,
            select_excited_window=True,
        )
        assert res_pd.ki == 0.0, f"Seed {seed}: PD mode returned non-zero Ki={res_pd.ki}"
        assert res_pd.kd >= 0.0 and res_pd.kp > 0.0, f"Seed {seed}: invalid PD gains"

        sp_seq, dist_seq = build_comparison_profile(
            duration=180.0, dt=0.5, seed=seed + 505, disturbance_scale=1.0
        )

        env_i = env.clone_with_same_plant(seed=seed + 600)
        ep_i = ClosedLoopRunner(
            env_i,
            PIDController(
                PIDConfig(
                    kp=init_pid["kp"],
                    ki=init_pid["ki"],
                    kd=init_pid["kd"],
                    dt=0.5,
                    output_low_limit=0.0,
                    output_high_limit=init_pid["output_high_limit"],
                    deriv_filter_alpha=init_pid["deriv_filter_alpha"],
                )
            ),
        ).run_episode(sp_seq, dist_seq, add_noise=True, seed=seed + 600)

        env_v = env.clone_with_same_plant(seed=seed + 600)
        ep_v = ClosedLoopRunner(
            env_v,
            PIDController(
                PIDConfig(
                    kp=res_pid.kp,
                    ki=res_pid.ki,
                    kd=res_pid.kd,
                    dt=0.5,
                    output_low_limit=res_pid.output_low_limit,
                    output_high_limit=res_pid.output_high_limit,
                    deriv_filter_alpha=res_pid.deriv_filter_alpha,
                )
            ),
        ).run_episode(sp_seq, dist_seq, add_noise=True, seed=seed + 600)

        env_pd = env.clone_with_same_plant(seed=seed + 600)
        ep_pd = ClosedLoopRunner(
            env_pd,
            PIDController(
                PIDConfig(
                    kp=res_pd.kp,
                    ki=0.0,
                    kd=res_pd.kd,
                    dt=0.5,
                    output_low_limit=0.0,
                    output_high_limit=res_pd.output_high_limit,
                    deriv_filter_alpha=res_pd.deriv_filter_alpha,
                )
            ),
        ).run_episode(sp_seq, dist_seq, add_noise=True, seed=seed + 600)
        assert all(math.isfinite(val) for val in ep_pd["y"]), f"Seed {seed}: PD unstable"

        iae_i = ep_i["kpis"]["iae"]
        iae_v = ep_v["kpis"]["iae"]
        pct = 100.0 * (iae_i - iae_v) / max(iae_i, 1e-6)
        assert pct >= 25.0, f"Seed {seed}: PID IAE reduction {pct:.1f}% < 25%"

        print(
            f"{seed:4d} | ({tp['gain']:.2f}, {tp['tau']:5.2f}, {tp['delay_steps']:2d}) | "
            f"({res_pid.estimated_dc_gain:.2f}, {res_pid.estimated_delay_steps:2d})  | "
            f"[{ex['selected_start']:3d}:{ex['selected_end']:3d}]/{ex['total_samples']:3d}  | "
            f"{res_pid.vrft_fit_r2:.3f} | "
            f"({res_pid.kp:.3f}, {res_pid.ki:.3f}, {res_pid.kd:.3f}) | "
            f"({res_pd.kp:.3f}, {res_pd.kd:.3f})   | "
            f"{pct:+5.1f}%"
        )

    print(
        f"\n[PASS] Test 2: 10/10 seeds passed PID + PD + PE trimming "
        f"(exact delay: {exact_delays}/10)"
    )


def test_direct_vrft_tune_api_and_bounds() -> None:
    env = ProcessGymEnv(seed=42, dt=0.5, noise_std=0.2)
    td = generate_closed_loop_data(env, duration=300.0, seed=143)
    y_np = np.asarray(td["y"], dtype=float)
    u_np = np.asarray(td["u"], dtype=float)
    r_np = np.asarray(td["r"], dtype=float)

    # Deliberately tight box bounds using user's exact schema:
    # [[kp_low, kp_limit], [ki_low, ki_limit], [kd_low, kd_limit], [HighLimit_high, HighLimit_low]]
    bounds = [
        [0.2, 0.8],
        [0.01, 0.06],
        [0.05, 0.5],
        [75.0, 55.0],
    ]
    res = vrft_tune(
        y=y_np,
        u=u_np,
        bounds=bounds,
        dt=0.5,
        r=r_np,
        allow_integral=True,
        select_excited_window=True,
    )
    assert 0.2 <= res["kp"] <= 0.8, f"Kp out of bounds: {res['kp']}"
    assert 0.01 <= res["ki"] <= 0.06, f"Ki out of bounds: {res['ki']}"
    assert 0.05 <= res["kd"] <= 0.5, f"Kd out of bounds: {res['kd']}"
    assert 55.0 <= res["output_high_limit"] <= 75.0, (
        f"HighLimit out of bounds: {res['output_high_limit']}"
    )

    # Test PD mode via allow_integral=False (overrides Ki to 0 even if ki_high > 0)
    res_pd = vrft_tune(
        y=y_np,
        u=u_np,
        bounds=bounds,
        dt=0.5,
        r=r_np,
        allow_integral=False,
        select_excited_window=True,
    )
    assert res_pd["ki"] == 0.0, f"Expected Ki=0 in PD mode, got {res_pd['ki']}"
    assert 0.05 <= res_pd["kd"] <= 0.5, f"PD Kd out of bounds: {res_pd['kd']}"
    assert 55.0 <= res_pd["output_high_limit"] <= 75.0
    print(
        f"[PASS] Test 3: vrft_tune(y, u, bounds) API "
        f"(PID=({res['kp']:.3f}, {res['ki']:.3f}, {res['kd']:.3f}), HiLim={res['output_high_limit']}%; "
        f"PD=({res_pd['kp']:.3f}, 0.0, {res_pd['kd']:.3f}))"
    )


def test_8h_historian_pe_detection() -> None:
    iface = ExampleOnlinePlantInterface(dt=5.0, lookback_hours=8.0)
    hist = iface.fetch_historical_closed_loop(lookback_hours=8.0)
    assert hist["n_samples"] == 5760, f"Expected 5760 samples for 8h@5s, got {hist['n_samples']}"

    y_np = np.asarray(hist["y"], dtype=float)
    u_np = np.asarray(hist["u"], dtype=float)
    r_np = np.asarray(hist["r"], dtype=float)

    t0 = time.perf_counter()
    ex = find_excited_segment(u=u_np, y=y_np, dt=5.0, r=r_np)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"PE search too slow on 5760 samples: {elapsed:.3f}s"
    assert ex["is_sufficient"], f"Expected sufficient excitation, got {ex}"
    # Excited block was placed in the middle: indices ~2340..3420
    assert 1900 <= ex["selected_start"] <= 2700, f"Unexpected PE start: {ex['selected_start']}"
    assert 2800 <= ex["selected_end"] <= 3600, f"Unexpected PE end: {ex['selected_end']}"

    res = vrft_tune(
        y=y_np,
        u=u_np,
        bounds=[[0.0, 5.0], [0.0, 0.5], [0.0, 5.0], [100.0, 40.0]],
        dt=5.0,
        r=r_np,
        allow_integral=True,
        select_excited_window=True,
    )
    assert res["kp"] > 0.0 and res["diagnostics"]["vrft_fit_r2"] > 0.7
    print(
        f"[PASS] Test 4: 8h historian (5760 @ 5s) PE search in {elapsed*1000:.1f} ms "
        f"(window [{ex['selected_start']}:{ex['selected_end']}], R²={res['diagnostics']['vrft_fit_r2']:.3f})"
    )


def test_online_interface_and_loop() -> None:
    written: list[float] = []
    sim_pv = {"y": 30.0}

    def fake_hist(lookback_hours: float, dt: float) -> dict:
        env = ProcessGymEnv(seed=77, dt=dt, noise_std=0.2)
        td = generate_closed_loop_data(env, duration=600.0, seed=770)
        return td

    def fake_read() -> dict:
        return {"y": sim_pv["y"], "timestamp": time.time()}

    def fake_write(u: float, pid_params=None) -> dict:
        written.append(u)
        sim_pv["y"] = 0.85 * sim_pv["y"] + 0.15 * (1.1 * u)
        return {"ok": True}

    iface = OnlinePlantInterface(
        dt=5.0,
        lookback_hours=8.0,
        fetch_history_fn=fake_hist,
        read_live_fn=fake_read,
        write_output_fn=fake_write,
    )
    loop = OnlineControlLoop(iface)
    tuned = loop.tune_from_history(
        bounds=[[0.05, 3.0], [0.0, 0.2], [0.0, 2.0], [90.0, 40.0]],
        lookback_hours=8.0,
        allow_integral=False,
    )
    assert tuned["ki"] == 0.0
    logs = loop.run_forever(
        setpoint_fn=lambda: 50.0,
        poll_interval_sec=0.01,
        max_cycles=3,
    )
    assert len(logs) == 3 and len(written) == 3
    assert all(0.0 <= u <= tuned["output_high_limit"] + 1e-6 for u in written)
    print(f"[PASS] Test 5: OnlinePlantInterface + OnlineControlLoop (3 cycles, u={[round(v, 2) for v in written]})")


def test_anti_windup_and_pd_mode() -> None:
    high_limit = 65.0
    ctrl = PIDController(
        PIDConfig(
            kp=1.5,
            ki=0.4,
            kd=0.1,
            dt=0.5,
            output_low_limit=0.0,
            output_high_limit=high_limit,
            deriv_filter_alpha=0.5,
        )
    )
    ctrl.reset(initial_output=0.0)
    for _ in range(40):
        out = ctrl.compute(setpoint=100.0, measurement=20.0)
        assert out["u"] <= high_limit + 1e-9
        assert out["saturated_high"]
    out_drop = ctrl.compute(setpoint=20.0, measurement=30.0)
    assert out_drop["u"] < high_limit

    # Switch integral OFF -> pure PD mode with i_term == 0
    ctrl.update_params(ki=0.0, bumpless=True)
    out_pd = ctrl.compute(setpoint=50.0, measurement=40.0)
    assert out_pd["i_term"] == 0.0, f"Expected zero integral term in PD mode, got {out_pd['i_term']}"
    print(
        f"[PASS] Test 6: Anti-windup & PD switch (drop u={out_drop['u']:.2f}%, PD i_term={out_pd['i_term']})"
    )


def main() -> int:
    test_pipe_delay_exactness()
    test_multi_seed_vrft_pid_and_pd()
    test_direct_vrft_tune_api_and_bounds()
    test_8h_historian_pe_detection()
    test_online_interface_and_loop()
    test_anti_windup_and_pd_mode()
    print("\nAll 6 verification suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
