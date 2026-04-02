"""Client for connecting to the Robocar Racing Simulator via mlagents."""

import json
import logging
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).parent.parent / "config" / "agents.json"


@dataclass
class AgentState:
    """Snapshot of one agent's state at a given step."""

    agent_id: int
    observations: np.ndarray  # raycast values [0, 1]
    reward: float
    done: bool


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
                done=False,
            )
            for i in range(len(decision_steps))
        ]

        terminal = [
            AgentState(
                agent_id=int(terminal_steps.agent_id[i]),
                observations=terminal_steps.obs[0][i],
                reward=float(terminal_steps.reward[i]),
                done=True,
            )
            for i in range(len(terminal_steps))
        ]

        return active, terminal

    def send_actions(self, actions: dict[int, np.ndarray]) -> None:
        """Send actions for specific agents.

        Args:
            actions: mapping of agent_id -> action array [steering, acceleration]
        """
        for agent_id, action in actions.items():
            self.env.set_action_for_agent(
                self.behavior_name,
                agent_id,
                np.array(action, dtype=np.float32).reshape(1, -1),
            )

    def step(self) -> None:
        """Advance the simulation by one step."""
        self.env.step()

    def reset(self) -> None:
        """Reset the simulation."""
        self.env.reset()

    def close(self) -> None:
        """Disconnect from the simulator."""
        self.env.close()
        logger.info("Disconnected from simulator")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
