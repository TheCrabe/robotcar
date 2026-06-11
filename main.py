#!/usr/bin/env python3
"""Robocar Racing Simulator — manual driving, data collection & inference.

Usage:
    python main.py --sim path/to/binary                  # manual driving
    python main.py --sim ... --record --track Track1     # collect data
    python main.py --sim ... --model models/best.pt      # let the model drive
    python main.py --sim ... --time-scale 2.0            # speed up sim

Controls (manual mode only):
    ↑ / Z / W       accelerate
    ↓ / S           reverse
    ← / Q / A       steer left
    → / D           steer right
    SPACE           commit current buffer (validate clean lap(s) so far)
    ESC             quit — uncommitted buffer is DISCARDED
"""

import argparse
import logging

from src.sim.client import SimulatorClient
from src.sim.input_handler import KeyboardHandler
from src.sim.data_collector import DataCollector
from src.ml.inference import ModelDriver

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
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to a trained checkpoint. If set, the model drives instead "
             "of the keyboard (record/track flags are ignored).",
    )
    parser.add_argument(
        "--accel-cap",
        type=float,
        default=None,
        help="Cap acceleration (e.g. 0.7) for BOTH keyboard and model. "
             "Use the same value at record-time and inference-time so the "
             "training distribution matches what the model will encounter.",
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

        driver: ModelDriver | None = None
        collector: DataCollector | None = None
        if args.model:
            driver = ModelDriver(args.model)
            if args.record:
                logger.warning("--record ignored in model-inference mode")
        elif args.record:
            collector = DataCollector(client.num_rays, track=args.track)

        if args.accel_cap is not None:
            logger.info("Acceleration capped at %.2f (applies to both keyboard and model)", args.accel_cap)

        with keyboard:
            if collector:
                collector.start()
            if driver:
                logger.info("Model is driving — ESC to quit.")
            else:
                logger.info("Ready — drive the car! (ESC to quit)")

            step = 0
            try:
                while not keyboard.should_quit:
                    active, _ = client.get_states()
                    # Note: the sim doesn't emit terminal steps on track-line
                    # crossings (validated empirically). Crash detection is
                    # done via client.detect_reset() below, on the L1 jump
                    # in raycasts.

                    if not active:
                        client.step()
                        continue

                    # Build actions: model decides per-agent from its own
                    # observations; keyboard issues one action shared across
                    # all active agents.
                    if driver:
                        actions = {
                            state.agent_id: driver.get_action(state.observations)
                            for state in active
                        }
                    else:
                        manual = keyboard.get_action()
                        actions = {state.agent_id: manual for state in active}

                    # Single source of truth for the speed governor: applies
                    # to both keyboard input and model output, so the training
                    # distribution matches inference-time behavior.
                    if args.accel_cap is not None:
                        for action in actions.values():
                            if action[0] > args.accel_cap:
                                action[0] = args.accel_cap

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
                    if reset_detected:
                        if collector:
                            collector.drop_buffer(reason="sim reset (raycast L1 jump)")
                        if driver:
                            # Drop the model's temporal buffer too — past
                            # frames belong to the pre-teleport trajectory
                            # and would mislead the next prediction.
                            driver.reset()

                    # Manual commit on SPACE: user validates the current buffer
                    # as a clean run (e.g., "I just finished a clean lap").
                    if collector and keyboard.consume_commit():
                        collector.commit_buffer(reason="manual (SPACE)")

                    # Record data for each agent (frame is now part of the
                    # new post-reset / post-commit segment)
                    if collector:
                        for state in active:
                            collector.record(state.observations, actions[state.agent_id])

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
