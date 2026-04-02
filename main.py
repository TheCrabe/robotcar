#!/usr/bin/env python3
"""Robocar Racing Simulator — manual driving & data collection.

Usage:
    python main.py                         # connect to running simulator
    python main.py --sim path/to/binary    # launch simulator binary
    python main.py --record                # enable data recording
    python main.py --time-scale 2.0        # speed up simulation

Controls (AZERTY/QWERTY):
    Z/W     accelerate
    S       brake / reverse
    Q/A     steer left
    D       steer right
    SPACE   emergency brake
    ESC     quit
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
        "--time-scale", type=float, default=1.0, help="Simulation speed multiplier"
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
            "Agent config: fov=%d, rays=%d", client.fov, client.num_rays
        )

        keyboard = KeyboardHandler()
        collector = DataCollector(client.num_rays) if args.record else None

        with keyboard:
            if collector:
                collector.start()
            logger.info("Ready — drive the car! (ESC to quit)")

            step = 0
            try:
                while not keyboard.should_quit:
                    active, terminal = client.get_states()

                    if terminal:
                        logger.info(
                            "Episode ended (reward=%.2f). Resetting.",
                            terminal[0].reward,
                        )
                        client.reset()
                        continue

                    if not active:
                        client.step()
                        continue

                    action = keyboard.get_action()

                    # Send same action to all active agents
                    actions = {state.agent_id: action for state in active}
                    client.send_actions(actions)

                    # Record data for each agent
                    if collector:
                        for state in active:
                            collector.record(state.observations, action)

                    client.step()
                    step += 1

                    if step % 500 == 0:
                        samples = collector.sample_count if collector else 0
                        logger.info("Step %d | samples recorded: %d", step, samples)

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
            finally:
                if collector:
                    collector.stop()

    logger.info("Done.")


if __name__ == "__main__":
    main()
