"""Client for connecting to the Robocar Racing Simulator via mlagents."""

import json
import logging
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "config" / "agents.json"

# L1 distance between two consecutive raycast vectors above which we consider
# the sim has silently teleported the car (= track-line crossing).
# Empirical baseline on 5099-frame Track1 session: typical ~10, worst real
# turn ~250, observed reset jumps ~1000-1900. 500 leaves ~2x margin both ways.
DEFAULT_RESET_L1_THRESHOLD = 500.0

# Frames during which detect_reset() is suppressed:
#   - on first sight of an agent (sim still booting up; first obs is noisy)
#   - immediately after a reset is detected (the teleport itself takes ~2
#     frames to settle, would otherwise trigger a duplicate detection)
RESET_SUPPRESSION_FRAMES = 5


@dataclass
class AgentState:
    """Snapshot of one agent's state at a given step."""

    agent_id: int
    observations: np.ndarray  # raycast: -1 = no hit, positive = distance to wall
    reward: float


class SimulatorClient:
    """Manages the connection to the Unity Racing Simulator."""

    def __init__(
        self,
        simulator_path: str | None = None,
        config_path: str | Path = DEFAULT_CONFIG,
        base_port: int = 5004,
        time_scale: float = 1.0,
    ):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.engine_channel = EngineConfigurationChannel()

        additional_args = ["--config-path", str(self.config_path.resolve())]
        logger.info(
            "Connecting to simulator (port %d, config: %s)", base_port, self.config_path
        )

        self.env = UnityEnvironment(
            file_name=simulator_path,
            base_port=base_port,
            additional_args=additional_args,
            side_channels=[self.engine_channel],
        )
        self.env.reset()

        # Per-agent state for detect_reset:
        # - _last_obs: previous frame's observation, for L1 comparison
        # - _suppress_frames: countdown of frames during which detection is
        #   muted (used for both startup warmup and post-reset cooldown)
        self._last_obs: dict[int, np.ndarray] = {}
        self._suppress_frames: dict[int, int] = {}

        self.engine_channel.set_configuration_parameters(time_scale=time_scale)

        # Discover behavior (agent group) exposed by the simulator
        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        self.spec = self.env.behavior_specs[self.behavior_name]

        obs_shape = self.spec.observation_specs[0].shape
        action_size = self.spec.action_spec.continuous_size
        logger.info(
            "Connected — behavior=%s, obs_shape=%s, action_size=%d",
            self.behavior_name,
            obs_shape,
            action_size,
        )

    def _load_config(self) -> dict:
        with open(self.config_path) as f:
            return json.load(f)

    @property
    def num_rays(self) -> int:
        # Trust the actual observation shape reported by Unity, not the JSON config:
        # the simulator currently ignores --config-path and falls back to 50 rays.
        return int(self.spec.observation_specs[0].shape[0])

    @property
    def configured_num_rays(self) -> int:
        # NOTE: agents.json may declare up to 2 agents per the PDF spec, but
        # we currently handle only agents[0]. Multi-agent would need changes
        # in the main loop (one buffer per agent) and DataCollector (one CSV
        # per agent or per-agent columns).
        return self.config["agents"][0]["nbRay"]

    @property
    def fov(self) -> int:
        return self.config["agents"][0]["fov"]

    def get_states(self) -> tuple[list[AgentState], list[AgentState]]:
        """Get current agent states.

        Returns (active_states, terminal_states).
        Active states are agents awaiting an action.
        Terminal states are agents whose episode just ended.
        """
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)

        active = [
            AgentState(
                agent_id=int(decision_steps.agent_id[i]),
                observations=decision_steps.obs[0][i],
                reward=float(decision_steps.reward[i]),
            )
            for i in range(len(decision_steps))
        ]

        terminal = [
            AgentState(
                agent_id=int(terminal_steps.agent_id[i]),
                observations=terminal_steps.obs[0][i],
                reward=float(terminal_steps.reward[i]),
            )
            for i in range(len(terminal_steps))
        ]

        return active, terminal

    def send_actions(self, actions: dict[int, np.ndarray]) -> None:
        """Send actions for specific agents.

        Args:
            actions: mapping of agent_id -> action array [acceleration, steering]
                (the Unity simulator expects throttle in slot 0, steering in slot 1)
        """
        for agent_id, action in actions.items():
            arr = np.array(action, dtype=np.float32).reshape(1, -1)
            self.env.set_action_for_agent(
                self.behavior_name,
                agent_id,
                ActionTuple(continuous=arr),
            )

    def step(self) -> None:
        """Advance the simulation by one step."""
        self.env.step()

    def reset(self) -> None:
        """Reset the simulation."""
        self.env.reset()
        # Discard detection state so the post-reset jump doesn't trigger a
        # false-positive, and the warmup re-applies on the next observations.
        self._last_obs.clear()
        self._suppress_frames.clear()

    def detect_reset(
        self,
        state: AgentState,
        threshold: float = DEFAULT_RESET_L1_THRESHOLD,
    ) -> tuple[bool, float]:
        """Detect a sim-internal reset by spotting a brutal jump in raycasts.

        The sim never emits a terminal step or a reward signal when the car
        crosses a track line — it just teleports the car back to the start.
        We catch this by measuring the L1 distance between consecutive
        raycast vectors for the same agent.

        Detection is suppressed during the first few frames after seeing an
        agent (sim startup noise) and during a few frames after a confirmed
        reset (the teleport takes ~2 frames to settle and would otherwise
        cause a duplicate detection).

        Returns (is_reset, l1_distance).
        """
        prev = self._last_obs.get(state.agent_id)
        self._last_obs[state.agent_id] = state.observations

        # First time we see this agent: arm the warmup
        if state.agent_id not in self._suppress_frames:
            self._suppress_frames[state.agent_id] = RESET_SUPPRESSION_FRAMES

        suppress = self._suppress_frames[state.agent_id]
        if suppress > 0:
            self._suppress_frames[state.agent_id] = suppress - 1
            return False, 0.0

        if prev is None or prev.shape != state.observations.shape:
            return False, 0.0

        l1 = float(np.abs(state.observations - prev).sum())
        if l1 >= threshold:
            # Re-arm suppression: skip the next few frames while the sim
            # finishes settling the teleported state.
            self._suppress_frames[state.agent_id] = RESET_SUPPRESSION_FRAMES
            return True, l1
        return False, l1

    def close(self) -> None:
        """Disconnect from the simulator."""
        self.env.close()
        logger.info("Disconnected from simulator")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
