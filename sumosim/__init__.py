"""JetBot Sumo Wrestling Gymnasium Environment."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym

from sumosim.env import JetBotSumoEnv
from sumosim.opponents import (
    BotState,
    MixedOpponent,
    PpoBaselineOpponent,
    RandomOpponent,
    ScriptedSumoOpponent,
    StationaryOpponent,
    load_ppo_baseline,
)

gym.register(
    id="JetBotSumo-v0",
    entry_point="sumosim.env:JetBotSumoEnv",
    max_episode_steps=300,
)

__all__ = [
    "JetBotSumoEnv",
    "BotState",
    "MixedOpponent",
    "StationaryOpponent",
    "RandomOpponent",
    "ScriptedSumoOpponent",
    "PpoBaselineOpponent",
    "load_ppo_baseline",
]
