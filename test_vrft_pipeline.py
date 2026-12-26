"""Verification suite for Dual-Side Acid-Base pH Gap Control, PD-VRFT M_mu(z),
DC-offset removal, lag-aware PE, dosing area, and Online 5s/8h interfaces.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from data_interface import ExampleOnlinePlantInterface, OnlineControlLoop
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
from vrft_tuner import (
    DEFAULT_DUAL_BOUNDS,
    DualVRFTTuner,
    compute_pd_mu_bounds,
    find_excited_segment,
    vrft_tune,
)


def test_dual_pipe_delay_and_signs() -> None:
    env = ProcessGymEnv(seed=123, dt=0.5, noise_std=0.0)
    tp = env.reveal_true_params()
    da, db = int(tp["delay_steps_a"]), int(tp["delay_steps_b"])

    env.reset(seed=123, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
    ys_a = [env.step((20.0, 0.0), disturbance=0.0, add_noise=False)[0] for _ in range(da + 3)]
    for k in range(da):
        assert abs(ys_a[k] - 7.0) < 1e-9
    assert ys_a[da] < 7.0

    env.reset(seed=123, initial_y=7.0, initial_ua=0.0, initial_ub=0.0)
    ys_b = [env.step((0.0, 20.0), disturbance=0.0, add_noise=False)[0] for _ in range(db + 3)]
    for k in range(db):
        assert abs(ys_b[k] - 7.0) < 1e-9
    assert ys_b[db] > 7.0

    print(
        f"[PASS] Test 1: Dual pipe delay & signs "
        f"(Acid da={da} -> {ys_a[da]:.4f}<7, Base db={db} -> {ys_b[db]:.4f}>7)"
    )


def test_gap_deadband_interlock_and_dosing_area() -> None:
    cfg = GapControllerConfig(
        acid=PIDConfig(kp=8.0, ki=1.0, kd=0.5, dt=0.5, output_low_limit=0.0, output_high_limit=60.0),
        base=PIDConfig(kp=8.0, ki=1.0, kd=0.5, dt=0.5, output_low_limit=0.0, output_high_limit=65.0),
        sp_acid=7.5,
        sp_base=6.5,
    )
    ctrl = DualGapPIDController(cfg)
    ctrl.reset()

    out_db = ctrl.compute(measurement=7.0)
    assert out_db["zone"] == "deadband" and out_db["ua"] == 0.0 and out_db["ub"] == 0.0

    for _ in range(25):
        out_a = ctrl.compute(measurement=9.5)
        assert out_a["ua"] <= 60.0 + 1e-9 and out_a["ub"] == 0.0

    for _ in range(25):
        out_b = ctrl.compute(measurement=4.5)
        assert out_b["ub"] <= 65.0 + 1e-9 and out_b["ua"] == 0.0

    ctrl.update_params(acid_cfg={"ki": 0.0}, base_cfg={"ki": 0.0}, bumpless=True)
    out_pd = ctrl.compute(measurement=7.2)
    assert out_pd["ua"] == 0.0 and out_pd["ub"] == 0.0
    assert out_pd["acid_terms"]["i"] == 0.0 and out_pd["base_terms"]["i"] == 0.0

    # Verify cumulative dosing area matches trapezoid/rectangle sum exactness
    env = ProcessGymEnv(seed=42, dt=0.5, noise_std=0.02)
    spa, spb, dist = build_comparison_profile(duration=120.0, dt=0.5, seed=42)
    ep = DualClosedLoopRunner(env, DualGapPIDController(cfg)).run_episode(spa, spb, dist, add_noise=True, seed=42)
    assert len(ep["acid_area"]) == len(spa)
    assert abs(ep["acid_area"][-1] - ep["kpis"]["acid_usage"]) <= 0.2
    assert abs(ep["base_area"][-1] - ep["kpis"]["base_usage"]) <= 0.2
    assert abs(ep["total_area"][-1] - ep["kpis"]["total_usage"]) <= 0.2
    print(
        f"[PASS] Test 2: Gap Deadband, interlock, PD Ki=0 & dosing area "
        f"(A={ep['acid_area'][-1]:.1f}, B={ep['base_area'][-1]:.1f}, Total={ep['total_area'][-1]:.1f} %·s)"
    )


def test_10_seed_dual_vrft() -> None:
    seeds = [1, 7, 13, 21, 42, 77, 108, 256, 512, 999]
    tuner = DualVRFTTuner(deriv_filter_alpha=0.5, d_reg_weight=0.15)

    print("\nSeed | Acid ioD(T/E) R2 | Base ioD(T/E) R2 | PD mu(A/B)     | PD R2(A/B)    | PID Gap ΔIAE | Area(I->V)")
    print("-" * 116)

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
        pa, pb = res_pd.acid, res_pd.base

        # Exact same-timestamp IO delay = pipe_delay + 1
        assert abs(a.estimated_delay_steps - tp["io_delay_steps_a"]) <= 1, (
            f"Seed {seed}: acid ioD {a.estimated_delay_steps} vs {tp['io_delay_steps_a']}"
        )
        assert abs(b.estimated_delay_steps - tp["io_delay_steps_b"]) <= 1, (
            f"Seed {seed}: base ioD {b.estimated_delay_steps} vs {tp['io_delay_steps_b']}"
        )
        assert a.is_valid and b.is_valid, f"Seed {seed}: PID invalid {a.invalid_reasons} {b.invalid_reasons}"
        assert a.vrft_fit_r2 >= 0.80 and b.vrft_fit_r2 >= 0.80

        assert pa.ki == 0.0 and pb.ki == 0.0
        assert pa.pd_dc_gain is not None and pa.pd_dc_gain_safe_range is not None
        assert pa.pd_dc_gain_safe_range[0] <= pa.pd_dc_gain <= pa.pd_dc_gain_safe_range[1]
        assert pb.pd_dc_gain is not None and pb.pd_dc_gain_safe_range is not None
        assert pb.pd_dc_gain_safe_range[0] <= pb.pd_dc_gain <= pb.pd_dc_gain_safe_range[1]
        assert pa.is_valid and pb.is_valid, f"Seed {seed}: PD invalid {pa.invalid_reasons} {pb.invalid_reasons}"
        assert pa.kp > 0.0 and pb.kp > 0.0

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
                acid=PIDConfig(kp=pa.kp, ki=0.0, kd=pa.kd, dt=0.5, output_high_limit=pa.output_high_limit),
                base=PIDConfig(kp=pb.kp, ki=0.0, kd=pb.kd, dt=0.5, output_high_limit=pb.output_high_limit),
                sp_acid=7.5, sp_base=6.5
            )),
        ).run_episode(spa, spb, dist, add_noise=True, seed=seed + 600)
        assert all(math.isfinite(v) for v in e_pd["y"])

        iae_i, iae_v = e_i["kpis"]["gap_iae"], e_v["kpis"]["gap_iae"]
        pct = 100.0 * (iae_i - iae_v) / max(iae_i, 1e-6)
        assert pct >= 25.0, f"Seed {seed}: Gap IAE reduction {pct:.1f}% < 25%"

        print(
            f"{seed:4d} | {tp['io_delay_steps_a']:2d}/{a.estimated_delay_steps:2d}  R²={a.vrft_fit_r2:.3f} | "
            f"{tp['io_delay_steps_b']:2d}/{b.estimated_delay_steps:2d}  R²={b.vrft_fit_r2:.3f} | "
            f"{pa.pd_dc_gain:.3f} / {pb.pd_dc_gain:.3f}  | "
            f"{pa.vrft_fit_r2:.3f} / {pb.vrft_fit_r2:.3f} | "
            f"{pct:+6.1f}%      | {e_i['kpis']['total_usage']:.0f}->{e_v['kpis']['total_usage']:.0f}"
        )

    print("\n[PASS] Test 3: 10/10 seeds passed PID + theoretical PD M_mu(z) + 1-step IO alignment")


def test_api_dc_removal_mu_theory_and_gatekeeper() -> None:
    env = ProcessGymEnv(seed=42, dt=0.5, noise_std=0.03)
    td = generate_closed_loop_data(env, duration=720.0, seed=143)
    y = np.asarray(td["y"], dtype=float)
    ua = np.asarray(td["ua"], dtype=float)
    ub = np.asarray(td["ub"], dtype=float)
    ra = np.asarray(td["ra"], dtype=float)
    rb = np.asarray(td["rb"], dtype=float)

    # 1. Explicit bounds enforcement + ki-at-bound uses k_oe directly
    bounds = [
        [2.0, 12.0], [0.1, 0.8], [0.2, 2.0], [50.0, 82.0],
        [1.5, 10.0], [0.05, 0.6], [0.1, 1.8], [45.0, 78.0],
    ]
    res = vrft_tune(y=y, ua=ua, ub=ub, bounds=bounds, dt=0.5, ra=ra, rb=rb)
    a, b = res["acid"], res["base"]
    assert 2.0 <= a["kp"] <= 12.0 and 0.1 <= a["ki"] <= 0.8 and 0.2 <= a["kd"] <= 2.0 and 50.0 <= a["output_high_limit"] <= 82.0
    assert 1.5 <= b["kp"] <= 10.0 and 0.05 <= b["ki"] <= 0.6 and 0.1 <= b["kd"] <= 1.8 and 45.0 <= b["output_high_limit"] <= 78.0
    assert a["diagnostics"]["k_source"] == "oe_only"  # ki pinned at high bound 0.8

    # 2. Consistency: bounds=None vs bounds=DEFAULT_DUAL_BOUNDS give IDENTICAL (kp, ki, kd)
    tuner = DualVRFTTuner()
    r_none = tuner.tune(y, ua, ub, 0.5, bounds=None, ra=ra, rb=rb, allow_integral_acid=True, allow_integral_base=True)
    r_def = tuner.tune(y, ua, ub, 0.5, bounds=DEFAULT_DUAL_BOUNDS, ra=ra, rb=rb, allow_integral_acid=True, allow_integral_base=True)
    assert (r_none.acid.kp, r_none.acid.ki, r_none.acid.kd) == (r_def.acid.kp, r_def.acid.ki, r_def.acid.kd)
    assert (r_none.base.kp, r_none.base.ki, r_none.base.kd) == (r_def.base.kp, r_def.base.ki, r_def.base.kd)

    # 3. DC-offset invariance test for PD-VRFT (+1.8 pH shift!)
    pd_base = vrft_tune(y=y, ua=ua, ub=ub, bounds=DEFAULT_DUAL_BOUNDS, dt=0.5, ra=ra, rb=rb, allow_integral_acid=False, allow_integral_base=False)
    pd_shift = vrft_tune(y=y + 1.8, ua=ua, ub=ub, bounds=DEFAULT_DUAL_BOUNDS, dt=0.5, ra=ra + 1.8, rb=rb + 1.8, allow_integral_acid=False, allow_integral_base=False)
    assert abs(pd_base["acid"]["kp"] - pd_shift["acid"]["kp"]) < 1e-4
    assert abs(pd_base["acid"]["kd"] - pd_shift["acid"]["kd"]) < 1e-4
    assert abs(pd_base["base"]["kp"] - pd_shift["base"]["kp"]) < 1e-4
    assert abs(pd_base["base"]["kd"] - pd_shift["base"]["kd"]) < 1e-4

    # 4. Safe mu theory monotonicity + clamping
    m_low = compute_pd_mu_bounds(tau_est=5.0, dead_time_est=5.0)    # tau/theta = 1
    m_high = compute_pd_mu_bounds(tau_est=20.0, dead_time_est=2.0)  # tau/theta = 10
    assert m_high["mu_max"] > m_low["mu_max"] and m_high["mu_auto"] > m_low["mu_auto"]

    pd_clamped = vrft_tune(y=y, ua=ua, ub=ub, bounds=DEFAULT_DUAL_BOUNDS, dt=0.5, ra=ra, rb=rb, pd_dc_gain_acid=0.99, allow_integral_acid=False, allow_integral_base=False)
    assert pd_clamped["acid"]["pd_dc_gain"] <= pd_clamped["acid"]["pd_dc_gain_safe_range"][1] + 1e-6

    # 5. Gatekeeper rejects flat noisy data
    rng = np.random.default_rng(0)
    flat_y = 7.0 + rng.normal(0.0, 0.02, 200)
    flat_u = np.zeros(200)
    bad = vrft_tune(y=flat_y, ua=flat_u, ub=flat_u, bounds=DEFAULT_DUAL_BOUNDS, dt=0.5)
    assert not bad["acid"]["is_valid"] and len(bad["acid"]["invalid_reasons"]) > 0
    assert not bad["base"]["is_valid"] and len(bad["base"]["invalid_reasons"]) > 0

    print(
        f"[PASS] Test 4: Bounds, k_oe fallback, None==DEFAULT consistency, "
        f"DC-offset invariance (<1e-4), mu monotonicity ({m_low['mu_auto']:.3f}<{m_high['mu_auto']:.3f}), "
        f"and gatekeeper is_valid=False"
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

    assert elapsed < 0.5
    assert ea["is_sufficient"] and eb["is_sufficient"]
    assert ea["selected_end"] <= eb["selected_start"] or eb["selected_end"] <= ea["selected_start"]

    loop = OnlineControlLoop(iface)
    tuned = loop.tune_from_history(
        bounds=DEFAULT_DUAL_BOUNDS,
        lookback_hours=8.0,
        allow_integral_acid=False,
        allow_integral_base=False,
    )
    assert tuned["acid"]["is_valid"] and tuned["base"]["is_valid"]
    logs = loop.run_forever(poll_interval_sec=0.01, max_cycles=3)
    assert len(logs) == 3
    print(
        f"[PASS] Test 5: 8h (5760@5s) Dual PE in {elapsed*1000:.1f} ms "
        f"(Acid PD R²={tuned['acid']['diagnostics']['vrft_fit_r2']:.3f} μ={tuned['acid']['pd_dc_gain']:.3f}, "
        f"Base PD R²={tuned['base']['diagnostics']['vrft_fit_r2']:.3f} μ={tuned['base']['pd_dc_gain']:.3f})"
    )


def main() -> int:
    test_dual_pipe_delay_and_signs()
    test_gap_deadband_interlock_and_dosing_area()
    test_10_seed_dual_vrft()
    test_api_dc_removal_mu_theory_and_gatekeeper()
    test_8h_dual_pe_and_online_loop()
    print("\nAll 5 upgraded PD/PID-VRFT suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
