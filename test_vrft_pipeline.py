"""Verification suite for Dual-Side Acid-Base pH Gap Control & IV-VRFT."""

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
from pid_controller import (
    DualClosedLoopRunner,
    DualGapPIDController,
    GapControllerConfig,
    PIDConfig,
)
from plant_env import (
    ProcessGymEnv,
    build_comparison_profile,
    default_initial_dual_pid,
    generate_closed_loop_data,
)
from vrft_tuner import DualVRFTTuner, find_excited_segment, vrft_tune


def test_dual_pipe_delay_and_signs() -> None:
    env = ProcessGymEnv(seed=123, dt=0.5, noise_std=0.0)
    tp = env.reveal_true_params()
    da, db = int(tp["delay_steps_a"]), int(tp["delay_steps_b"])

    # Acid step (ua=20, ub=0) must keep pH=7.0 for da steps, then DECREASE pH
    env.reset(seed=123, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
    ys_a = [env.step((20.0, 0.0), disturbance=0.0, add_noise=False)[0] for _ in range(da + 3)]
    for k in range(da):
        assert abs(ys_a[k] - 7.0) < 1e-9, f"Acid delay violated at k={k}: {ys_a[k]}"
    assert ys_a[da] < 7.0, f"Expected Acid to LOWER pH after da={da}, got {ys_a[da]}"

    # Base step (ua=0, ub=20) must keep pH=7.0 for db steps, then INCREASE pH
    env.reset(seed=123, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
    ys_b = [env.step((0.0, 20.0), disturbance=0.0, add_noise=False)[0] for _ in range(db + 3)]
    for k in range(db):
        assert abs(ys_b[k] - 7.0) < 1e-9, f"Base delay violated at k={k}: {ys_b[k]}"
    assert ys_b[db] > 7.0, f"Expected Base to RAISE pH after db={db}, got {ys_b[db]}"

    print(
        f"[PASS] Test 1: Dual pipe delay & signs "
        f"(Acid da={da} -> {ys_a[da]:.4f}<7, Base db={db} -> {ys_b[db]:.4f}>7)"
    )


def test_gap_deadband_interlock_and_anti_windup() -> None:
    cfg = GapControllerConfig(
        acid=PIDConfig(kp=8.0, ki=1.0, kd=0.5, dt=0.5, output_low_limit=0.0, output_high_limit=60.0),
        base=PIDConfig(kp=8.0, ki=1.0, kd=0.5, dt=0.5, output_low_limit=0.0, output_high_limit=65.0),
        sp_acid=7.5,
        sp_base=6.5,
    )
    ctrl = DualGapPIDController(cfg)
    ctrl.reset()

    # Inside Deadband -> both valves OFF
    out_db = ctrl.compute(measurement=7.0)
    assert out_db["zone"] == "deadband" and out_db["ua"] == 0.0 and out_db["ub"] == 0.0

    # High pH (alkaline) -> Acid active, Base locked OFF, obeys Acid High Limit 60%
    for _ in range(25):
        out_a = ctrl.compute(measurement=9.5)
        assert out_a["ua"] <= 60.0 + 1e-9 and out_a["ub"] == 0.0 and out_a["zone"] == "acid_active"

    # Low pH (acidic) -> Base active, Acid locked OFF, obeys Base High Limit 65%
    for _ in range(25):
        out_b = ctrl.compute(measurement=4.5)
        assert out_b["ub"] <= 65.0 + 1e-9 and out_b["ua"] == 0.0 and out_b["zone"] == "base_active"

    # Switch both to PD (Ki=0) -> inside deadband must output strictly 0 and zero i_term
    ctrl.update_params(acid_cfg={"ki": 0.0}, base_cfg={"ki": 0.0}, bumpless=True)
    out_pd = ctrl.compute(measurement=7.2)
    assert out_pd["ua"] == 0.0 and out_pd["ub"] == 0.0
    assert out_pd["acid_terms"]["i"] == 0.0 and out_pd["base_terms"]["i"] == 0.0
    print("[PASS] Test 2: Gap Deadband, mutual-exclusion interlock, High Limits & PD Ki=0")


def test_10_seed_dual_vrft() -> None:
    seeds = [1, 7, 13, 21, 42, 77, 108, 256, 512, 999]
    tuner = DualVRFTTuner(deriv_filter_alpha=0.5)

    print("\nSeed | Acid d(T/E) R2   | Base d(T/E) R2   | Acid PID (Kp,Ki,Kd,HL)      | Base PID (Kp,Ki,Kd,HL)      | Gap IAE Δ%")
    print("-" * 124)

    for seed in seeds:
        env = ProcessGymEnv(seed=seed, dt=0.5, noise_std=0.03)
        tp = env.reveal_true_params()
        init_pid = default_initial_dual_pid(dt=0.5)
        td = generate_closed_loop_data(
            env, duration=720.0, seed=seed + 101, initial_pid=init_pid, include_quiet_margins=True
        )

        res_pid = tuner.tune(
            y=td["y"], ua=td["ua"], ub=td["ub"], dt=td["dt"],
            sp_acid=7.5, sp_base=6.5, ra=td["ra"], rb=td["rb"],
            allow_integral_acid=True, allow_integral_base=True,
            select_excited_window=True,
        )
        res_pd = tuner.tune(
            y=td["y"], ua=td["ua"], ub=td["ub"], dt=td["dt"],
            sp_acid=7.5, sp_base=6.5, ra=td["ra"], rb=td["rb"],
            allow_integral_acid=False, allow_integral_base=False,
            select_excited_window=True,
        )

        a, b = res_pid.acid, res_pid.base
        assert abs(a.estimated_delay_steps - tp["delay_steps_a"]) <= 1, (
            f"Seed {seed}: acid delay {a.estimated_delay_steps} vs {tp['delay_steps_a']}"
        )
        assert abs(b.estimated_delay_steps - tp["delay_steps_b"]) <= 1, (
            f"Seed {seed}: base delay {b.estimated_delay_steps} vs {tp['delay_steps_b']}"
        )
        assert a.vrft_fit_r2 >= 0.80, f"Seed {seed}: acid R2={a.vrft_fit_r2}"
        assert b.vrft_fit_r2 >= 0.80, f"Seed {seed}: base R2={b.vrft_fit_r2}"
        assert res_pd.acid.ki == 0.0 and res_pd.base.ki == 0.0

        spa, spb, dist = build_comparison_profile(duration=220.0, dt=0.5, seed=seed + 505)
        e_i = DualClosedLoopRunner(
            env.clone_with_same_plant(seed=seed + 600),
            DualGapPIDController(GapControllerConfig(
                acid=PIDConfig(**init_pid["acid"]), base=PIDConfig(**init_pid["base"]),
                sp_acid=7.5, sp_base=6.5
            )),
        ).run_episode(spa, spb, dist, add_noise=True, seed=seed + 600)

        e_v = DualClosedLoopRunner(
            env.clone_with_same_plant(seed=seed + 600),
            DualGapPIDController(GapControllerConfig(
                acid=PIDConfig(kp=a.kp, ki=a.ki, kd=a.kd, dt=0.5, output_high_limit=a.output_high_limit),
                base=PIDConfig(kp=b.kp, ki=b.ki, kd=b.kd, dt=0.5, output_high_limit=b.output_high_limit),
                sp_acid=7.5, sp_base=6.5
            )),
        ).run_episode(spa, spb, dist, add_noise=True, seed=seed + 600)

        e_pd = DualClosedLoopRunner(
            env.clone_with_same_plant(seed=seed + 600),
            DualGapPIDController(GapControllerConfig(
                acid=PIDConfig(kp=res_pd.acid.kp, ki=0.0, kd=res_pd.acid.kd, dt=0.5, output_high_limit=res_pd.acid.output_high_limit),
                base=PIDConfig(kp=res_pd.base.kp, ki=0.0, kd=res_pd.base.kd, dt=0.5, output_high_limit=res_pd.base.output_high_limit),
                sp_acid=7.5, sp_base=6.5
            )),
        ).run_episode(spa, spb, dist, add_noise=True, seed=seed + 600)
        assert all(math.isfinite(v) for v in e_pd["y"])

        iae_i, iae_v = e_i["kpis"]["gap_iae"], e_v["kpis"]["gap_iae"]
        pct = 100.0 * (iae_i - iae_v) / max(iae_i, 1e-6)
        assert pct >= 25.0, f"Seed {seed}: Gap IAE reduction {pct:.1f}% < 25%"

        print(
            f"{seed:4d} | {tp['delay_steps_a']:2d}/{a.estimated_delay_steps:2d}  R²={a.vrft_fit_r2:.3f} | "
            f"{tp['delay_steps_b']:2d}/{b.estimated_delay_steps:2d}  R²={b.vrft_fit_r2:.3f} | "
            f"({a.kp:5.2f},{a.ki:.2f},{a.kd:.2f},{a.output_high_limit:4.1f}) | "
            f"({b.kp:5.2f},{b.ki:.2f},{b.kd:.2f},{b.output_high_limit:4.1f}) | "
            f"{pct:+5.1f}%"
        )

    print("\n[PASS] Test 3: 10/10 seeds passed dual Acid+Base VRFT (PID + PD + Dual PE)")


def test_direct_dual_vrft_tune_api() -> None:
    env = ProcessGymEnv(seed=42, dt=0.5, noise_std=0.03)
    td = generate_closed_loop_data(env, duration=720.0, seed=143)
    y = np.asarray(td["y"], dtype=float)
    ua = np.asarray(td["ua"], dtype=float)
    ub = np.asarray(td["ub"], dtype=float)
    ra = np.asarray(td["ra"], dtype=float)
    rb = np.asarray(td["rb"], dtype=float)

    bounds = [
        [2.0, 12.0], [0.1, 0.8], [0.2, 2.0], [50.0, 82.0],   # Acid
        [1.5, 10.0], [0.05, 0.6], [0.1, 1.8], [45.0, 78.0],  # Base
    ]
    res = vrft_tune(y=y, ua=ua, ub=ub, bounds=bounds, dt=0.5, ra=ra, rb=rb)
    a, b = res["acid"], res["base"]
    assert 2.0 <= a["kp"] <= 12.0 and 0.1 <= a["ki"] <= 0.8 and 0.2 <= a["kd"] <= 2.0 and 50.0 <= a["output_high_limit"] <= 82.0
    assert 1.5 <= b["kp"] <= 10.0 and 0.05 <= b["ki"] <= 0.6 and 0.1 <= b["kd"] <= 1.8 and 45.0 <= b["output_high_limit"] <= 78.0

    # Also verify OLS fallback when ra/rb omitted
    res_no_r = vrft_tune(y=y, ua=ua, ub=ub, bounds=bounds, dt=0.5, allow_integral_acid=False, allow_integral_base=False)
    assert res_no_r["acid"]["ki"] == 0.0 and res_no_r["base"]["ki"] == 0.0
    print(
        f"[PASS] Test 4: vrft_tune(y, ua, ub, bounds) 8-row API "
        f"(Acid=({a['kp']:.2f},{a['ki']:.2f},{a['kd']:.2f},HL={a['output_high_limit']}), "
        f"Base=({b['kp']:.2f},{b['ki']:.2f},{b['kd']:.2f},HL={b['output_high_limit']}))"
    )


def test_8h_dual_pe_and_online_loop() -> None:
    iface = ExampleOnlinePlantInterface(dt=5.0, lookback_hours=8.0)
    hist = iface.fetch_historical_closed_loop(lookback_hours=8.0)
    assert hist["n_samples"] == 5760

    y = np.asarray(hist["y"], dtype=float)
    ua = np.asarray(hist["ua"], dtype=float)
    ub = np.asarray(hist["ub"], dtype=float)
    ra = np.asarray(hist["ra"], dtype=float)
    rb = np.asarray(hist["rb"], dtype=float)

    t0 = time.perf_counter()
    ea = find_excited_segment(u=ua, y=14.0 - y, dt=5.0, r=14.0 - ra, u_other=ub)
    eb = find_excited_segment(u=ub, y=y, dt=5.0, r=rb, u_other=ua)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"Dual PE search too slow: {elapsed:.3f}s"
    assert ea["is_sufficient"] and eb["is_sufficient"]
    assert ea["other_active_ratio"] < 0.05 and eb["other_active_ratio"] < 0.05
    # Acid and Base PE windows must be non-overlapping!
    assert ea["selected_end"] <= eb["selected_start"] or eb["selected_end"] <= ea["selected_start"], (
        f"Acid {ea['selected_start']}:{ea['selected_end']} overlapped Base {eb['selected_start']}:{eb['selected_end']}"
    )

    loop = OnlineControlLoop(iface)
    tuned = loop.tune_from_history(
        bounds=[[0.0, 40.0], [0.0, 3.0], [0.0, 10.0], [40.0, 100.0],
                [0.0, 40.0], [0.0, 3.0], [0.0, 10.0], [40.0, 100.0]],
        lookback_hours=8.0,
        allow_integral_acid=True,
        allow_integral_base=True,
    )
    logs = loop.run_forever(poll_interval_sec=0.01, max_cycles=3)
    assert len(logs) == 3
    print(
        f"[PASS] Test 5: 8h (5760@5s) Dual PE in {elapsed*1000:.1f} ms "
        f"(Acid [{ea['selected_start']}:{ea['selected_end']}] R²={tuned['acid']['diagnostics']['vrft_fit_r2']:.3f}, "
        f"Base [{eb['selected_start']}:{eb['selected_end']}] R²={tuned['base']['diagnostics']['vrft_fit_r2']:.3f}) + OnlineControlLoop"
    )


def main() -> int:
    test_dual_pipe_delay_and_signs()
    test_gap_deadband_interlock_and_anti_windup()
    test_10_seed_dual_vrft()
    test_direct_dual_vrft_tune_api()
    test_8h_dual_pe_and_online_loop()
    print("\nAll 5 Dual-Side Acid-Base pH VRFT suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
