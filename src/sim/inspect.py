"""Inspect everything the Unity simulator exposes through mlagents.

Lists all behaviors, all observation specs (name, shape, dtype), and prints
one sample observation per channel. Run once to discover hidden features
beyond the raycast vector we currently use.

Usage:
    python -m src.sim.inspect --sim sim/BuildLinux/RacingSimulator.x86_64
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from mlagents_envs.environment import UnityEnvironment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", type=str, required=True, help="Path to sim binary")
    parser.add_argument(
        "--config", type=str, default="config/agents.json",
        help="Agent config JSON",
    )
    parser.add_argument("--port", type=int, default=5004)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)  # quiet mlagents internals

    env = UnityEnvironment(
        file_name=args.sim,
        base_port=args.port,
        additional_args=["--config-path", str(Path(args.config).resolve())],
    )
    env.reset()

    print("=" * 70)
    print(f"BEHAVIORS exposed by the sim: {len(env.behavior_specs)}")
    print("=" * 70)

    for name, spec in env.behavior_specs.items():
        print(f"\n▶ Behavior name: {name!r}")
        print(f"  observation_specs : {len(spec.observation_specs)} channel(s)")
        for i, obs_spec in enumerate(spec.observation_specs):
            print(f"    [{i}] name={obs_spec.name!r}")
            print(f"        shape           = {obs_spec.shape}")
            print(f"        dtype/observation_type = {obs_spec.observation_type}")
            print(f"        dimension_property = {obs_spec.dimension_property}")
        print(f"  action_spec       :")
        print(f"        continuous_size = {spec.action_spec.continuous_size}")
        print(f"        discrete_branches = {spec.action_spec.discrete_branches}")

        # Pull one frame so we can show actual values per channel
        decision_steps, _ = env.get_steps(name)
        if len(decision_steps) == 0:
            # No active agent yet — step once to wake them up
            env.step()
            decision_steps, _ = env.get_steps(name)

        if len(decision_steps) > 0:
            print(f"\n  Sample observations (agent {decision_steps.agent_id[0]}):")
            for i, obs_array in enumerate(decision_steps.obs):
                vals = obs_array[0]
                print(f"    [{i}] shape={vals.shape}  "
                      f"min={vals.min():.3f}  max={vals.max():.3f}  "
                      f"mean={vals.mean():.3f}")
                # Show first 8 values to spot patterns
                preview = np.array2string(
                    vals.flatten()[:8], precision=3, separator=", "
                )
                print(f"        first 8 values: {preview}")
            print(f"  Sample reward: {decision_steps.reward[0]:.4f}")

    env.close()
    print("\n" + "=" * 70)
    print("Done. Look at observation_specs[1+] above — those are the channels")
    print("we currently ignore in client.py (only obs[0] is read).")
    print("=" * 70)


if __name__ == "__main__":
    main()
