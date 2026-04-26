#!/usr/bin/env python3
"""Robocar Racing Simulator — manual driving & data collection.

Usage:
    python main.py                         # connect to running simulator
    python main.py --sim path/to/binary    # launch simulator binary
    python main.py --record                # enable data recording
    python main.py --time-scale 2.0        # speed up simulation

Controls (arrow keys are layout-independent and recommended):
    ↑ / Z / W       accelerate
    ↓ / S           reverse
    ← / Q / A       steer left
    → / D           steer right
    SPACE           commit current buffer (validate clean lap(s) so far)
    ESC             quit — uncommitted buffer is DISCARDED (press SPACE first if you want to keep it)
"""

import argparse
import logging
import sys
import time

import numpy as np

from src.client import SimulatorClient
from src.input_handler import KeyboardHandler
from src.data_collector import DataCollector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robocar Racing Simulator client")
    parser.add_argument("--sim", type=str, default=None, help="Path to simulator binary")
    parser.add_argument(
        "--config", type=str, default="config/agents.json", help="Agent config JSON"
    )
    parser.add_argument("--port", type=int, default=5004, help="Simulator port")
    parser.add_argument("--record", action="store_true", help="Record driving data")
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        help="Track name (tagged into the recorded CSV filename)",
    )
    parser.add_argument(
        "--time-scale", type=float, default=1.0, help="Simulation speed multiplier"
    )
    parser.add_argument(
        "--debug-keys",
        action="store_true",
        help="Log every captured keypress (diagnose layout issues)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with SimulatorClient(
        simulator_path=args.sim,
        config_path=args.config,
        base_port=args.port,
        time_scale=args.time_scale,
    ) as client:
        logger.info(
            "Agent: fov=%d (config), rays=%d (live, config wanted %d)",
            client.fov,
            client.num_rays,
            client.configured_num_rays,
        )
        if client.num_rays != client.configured_num_rays:
            logger.warning(
                "Simulator did not honour --config-path (got %d rays, expected %d). "
                "Continuing with live shape.",
                client.num_rays,
                client.configured_num_rays,
            )

        keyboard = KeyboardHandler(debug_keys=args.debug_keys)
        collector = (
            DataCollector(client.num_rays, track=args.track) if args.record else None
        )

        with keyboard:
            if collector:
                collector.start()
            logger.info("Ready — drive the car! (ESC to quit)")

            step = 0
            try:
                while not keyboard.should_quit:
                    active, terminal = client.get_states()

                    if terminal:
                        reward = terminal[0].reward
                        logger.info("Episode ended (reward=%.2f). Resetting.", reward)
                        if collector:
                            collector.drop_buffer(reason=f"crash (reward={reward:.2f})")
                        client.reset()
                        continue

                    if not active:
                        client.step()
                        continue

                    action = keyboard.get_action()

                    # Send same action to all active agents
                    actions = {state.agent_id: action for state in active}
                    client.send_actions(actions)

                    # Detect sim-internal reset (track-line crossing) BEFORE
                    # recording: the brutal raycast jump is the only signal
                    # the sim leaks. If detected, drop the buffer so the
                    # crash trajectory doesn't pollute the dataset.
                    reset_detected = False
                    for state in active:
                        is_reset, l1 = client.detect_reset(state)
                        if is_reset:
                            reset_detected = True
                            logger.info(
                                "Sim reset detected at step %d (agent=%d, L1=%.0f)",
                                step, state.agent_id, l1,
                            )
                            break
                    if reset_detected and collector:
                        collector.drop_buffer(reason="sim reset (raycast L1 jump)")

                    # Manual commit on SPACE: user validates the current buffer
                    # as a clean run (e.g., "I just finished a clean lap").
                    if collector and keyboard.consume_commit():
                        collector.commit_buffer(reason="manual (SPACE)")

                    # Record data for each agent (frame is now part of the
                    # new post-reset / post-commit segment)
                    if collector:
                        for state in active:
                            collector.record(state.observations, action)

                    client.step()
                    step += 1

                    if step % 500 == 0:
                        if collector:
                            logger.info(
                                "Step %d | kept: %d | pending in buffer: %d",
                                step, collector.sample_count, collector.buffer_size,
                            )
                        else:
                            logger.info("Step %d", step)

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
            finally:
                if collector:
                    collector.stop()

    logger.info("Done.")


if __name__ == "__main__":
    main()
