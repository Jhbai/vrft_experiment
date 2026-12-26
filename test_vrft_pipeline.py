"""Verification suite for unknown FOPDT plant delay, PID anti-windup,
and 10-seed IV-VRFT PID + Output High Limit optimization.
"""

from __future__ import annotations

import math
import sys

from pid_controller import ClosedLoopRunner, PIDConfig, PIDController
from plant_env import (
    ProcessGymEnv,
    build_comparison_profile,
    default_initial_pid,
    generate_closed_loop_data,
)
from vrft_tuner import VRFTTuner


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
        assert ys[k] == 0.0, f"Expected y[{k}] == 0.0 during pipe delay d={d}, got {ys[k]}"
    assert ys[d] > 0.0, f"Expected y[{d}] > 0.0 right after pipe delay d={d}, got {ys[d]}"
    print(f"[PASS] Test 1: Pipe delay exactness (d={d} steps, first response y[{d}]={ys[d]:.5f})")


def test_anti_windup_and_high_limit() -> None:
    high_limit = 65.0
    cfg = PIDConfig(
        kp=1.5,
        ki=0.4,
        kd=0.1,
        dt=0.5,
        output_low_limit=0.0,
        output_high_limit=high_limit,
        deriv_filter_alpha=0.5,
    )
    ctrl = PIDController(cfg)
    ctrl.reset(initial_output=0.0)

    # Hold large positive error to force saturation
    for _ in range(40):
        out = ctrl.compute(setpoint=100.0, measurement=20.0)
        assert out["u"] <= high_limit + 1e-9, f"Exceeded high limit: {out['u']} > {high_limit}"
        assert out["saturated_high"], "Expected saturated_high flag during windup test"

    # Drop setpoint sharply below measurement; controller must unwind promptly
    out_drop = ctrl.compute(setpoint=20.0, measurement=30.0)
    assert out_drop["u"] < high_limit, (
        f"Controller stayed pinned at high limit ({out_drop['u']}) despite negative error"
    )
    print(
        f"[PASS] Test 3: Anti-windup & Output High Limit "
        f"(limit={high_limit}%, dropped immediately to u={out_drop['u']:.2f}%)"
    )


def test_multi_seed_vrft_optimization() -> None:
    seeds = [1, 7, 13, 21, 42, 77, 108, 256, 512, 999]
    tuner = VRFTTuner(deriv_filter_alpha=0.5)
    exact_delays = 0

    print("\nSeed | True (K, tau, d)    | Est (K, d)    | R2     | PID (Kp, Ki, Kd)       | HiLim | IAE Init -> VRFT (Δ%)")
    print("-" * 112)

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
        )

        res = tuner.tune(
            u=td["u"],
            y=td["y"],
            dt=td["dt"],
            r=td["r"],
            tau_m=None,
            target_max_sp=None,
            allow_derivative=True,
        )

        d_err = abs(res.estimated_delay_steps - tp["delay_steps"])
        assert d_err <= 1, (
            f"Seed {seed}: delay est {res.estimated_delay_steps} vs true {tp['delay_steps']}"
        )
        if d_err == 0:
            exact_delays += 1

        assert res.kp > 0.0, f"Seed {seed}: kp <= 0 ({res.kp})"
        assert res.ki > 0.0, f"Seed {seed}: ki <= 0 ({res.ki})"
        assert res.kd >= 0.0, f"Seed {seed}: kd < 0 ({res.kd})"
        assert 30.0 <= res.output_high_limit <= 100.0, (
            f"Seed {seed}: invalid high limit {res.output_high_limit}"
        )

        # Synchronized noisy + disturbed comparison run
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
                    kp=res.kp,
                    ki=res.ki,
                    kd=res.kd,
                    dt=0.5,
                    output_low_limit=res.output_low_limit,
                    output_high_limit=res.output_high_limit,
                    deriv_filter_alpha=res.deriv_filter_alpha,
                )
            ),
        ).run_episode(sp_seq, dist_seq, add_noise=True, seed=seed + 600)

        assert all(math.isfinite(val) for val in ep_v["y"]), f"Seed {seed}: NaN/Inf in PV"
        assert max(ep_v["u"]) <= res.output_high_limit + 1e-6, (
            f"Seed {seed}: VRFT exceeded high limit"
        )

        iae_i = ep_i["kpis"]["iae"]
        iae_v = ep_v["kpis"]["iae"]
        pct = 100.0 * (iae_i - iae_v) / max(iae_i, 1e-6)
        print(
            f"{seed:4d} | ({tp['gain']:.2f}, {tp['tau']:5.2f}, {tp['delay_steps']:2d}) | "
            f"({res.estimated_dc_gain:.2f}, {res.estimated_delay_steps:2d})   | "
            f"{res.vrft_fit_r2:6.3f} | "
            f"({res.kp:.3f}, {res.ki:.3f}, {res.kd:.3f}) | "
            f"{res.output_high_limit:5.1f} | "
            f"{iae_i:6.1f} -> {iae_v:6.1f} ({pct:+5.1f}%)"
        )
        gain_rel_err = abs(res.estimated_dc_gain - tp["gain"]) / max(tp["gain"], 1e-6)
        assert gain_rel_err <= 0.10, (
            f"Seed {seed}: DC gain est {res.estimated_dc_gain} vs true {tp['gain']} ({gain_rel_err:.1%})"
        )
        assert res.vrft_fit_r2 >= 0.85, (
            f"Seed {seed}: low VRFT fit R2 ({res.vrft_fit_r2})"
        )
        assert iae_v < iae_i and pct >= 25.0, (
            f"Seed {seed}: VRFT IAE ({iae_v}) vs Initial ({iae_i}), Δ={pct:.1f}% < 25%"
        )

    print(
        f"\n[PASS] Test 2: 10/10 seeds within ±1 delay step, <=10% gain err, "
        f"R²>=0.85, >=25% IAE reduction (exact delay: {exact_delays}/10)"
    )


def main() -> int:
    test_pipe_delay_exactness()
    test_multi_seed_vrft_optimization()
    test_anti_windup_and_high_limit()
    print("\nAll VRFT pipeline tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
