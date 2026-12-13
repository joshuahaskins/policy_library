"""Algorithm configs and model construction for SAC, TD3 and DDPG.

One shared config plus one small file per algorithm. Everything the three
have in common (replay, update schedule, network sizes, evaluation) lives in
``shared.yaml``, so the only differences between runs are the ones the
algorithm files spell out.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ALGORITHM_CONFIG_DIR = (
    Path(__file__).resolve().parents[3] / "configs" / "algorithms"
)

ALGORITHMS = ("sac", "td3", "ddpg")

# Keys passed straight to the Stable Baselines3 constructor.
SB3_SHARED_KEYS = (
    "learning_starts",
    "buffer_size",
    "batch_size",
    "gamma",
    "tau",
    "learning_rate",
    "train_freq",
    "gradient_steps",
)

# Keys the trainer itself reads.
TRAINER_KEYS = (
    "total_timesteps",
    "net_arch",
    "activation",
    "eval",
    "checkpoint_every_steps",
    "target_success",
    "video",
    "resume_every_steps",
    "diagnostics_every_steps",
    "retention_every_steps",
    "retention_episodes",
    "probe_env",
)

SHARED_KEYS = frozenset(SB3_SHARED_KEYS + TRAINER_KEYS)

ALGORITHM_KEYS = {
    "sac": frozenset({"ent_coef", "target_entropy", "use_sde"}),
    "td3": frozenset(
        {"policy_delay", "target_policy_noise", "target_noise_clip", "action_noise"}
    ),
    "ddpg": frozenset({"action_noise"}),
}

ACTION_NOISE_TYPES = ("normal", "ornstein_uhlenbeck", "none")

INT_KEYS = (
    "total_timesteps",
    "learning_starts",
    "buffer_size",
    "batch_size",
    "train_freq",
    "gradient_steps",
    "checkpoint_every_steps",
    "resume_every_steps",
    "diagnostics_every_steps",
    "retention_every_steps",
    "retention_episodes",
    "policy_delay",
)
FLOAT_KEYS = (
    "gamma",
    "tau",
    "learning_rate",
    "target_policy_noise",
    "target_noise_clip",
)


def _coerce_numbers(config: dict[str, Any]) -> None:
    """YAML 1.1 reads 3e-4 as a string; turn numeric keys into numbers."""
    for key in INT_KEYS:
        if key in config and not isinstance(config[key], bool):
            value = float(config[key])

            if value != int(value):
                raise ValueError(f"{key} must be a whole number, got {config[key]!r}.")

            config[key] = int(value)

    for key in FLOAT_KEYS:
        if key in config:
            config[key] = float(config[key])


def _activation(name: str):
    import torch.nn as nn

    table = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU}

    if name not in table:
        raise ValueError(
            f"Unknown activation {name!r}; expected one of {sorted(table)}."
        )

    return table[name]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping.")

    return data


def load_algorithm_config(
    algorithm: str,
    config_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge shared.yaml, <algorithm>.yaml and command-line overrides.

    Returns the resolved config with two bookkeeping keys:
    ``shared_overrides`` (shared keys the algorithm file changed) and
    ``cli_overrides`` (keys set on the command line). Both go into the run's
    metadata, so any difference between algorithms is on the record.
    """
    algorithm = algorithm.lower()

    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}."
        )

    directory = Path(config_dir) if config_dir else ALGORITHM_CONFIG_DIR
    shared = _load_yaml(directory / "shared.yaml")
    specific = _load_yaml(directory / f"{algorithm}.yaml")

    unknown_shared = set(shared) - SHARED_KEYS

    if unknown_shared:
        raise ValueError(f"Unknown keys in shared.yaml: {sorted(unknown_shared)}")

    declared = specific.pop("algorithm", algorithm)

    if declared != algorithm:
        raise ValueError(
            f"{algorithm}.yaml declares algorithm {declared!r}."
        )

    allowed = SHARED_KEYS | ALGORITHM_KEYS[algorithm]
    unknown = set(specific) - allowed

    if unknown:
        raise ValueError(
            f"Unknown keys in {algorithm}.yaml: {sorted(unknown)}. "
            f"Allowed: {sorted(ALGORITHM_KEYS[algorithm])} plus shared keys."
        )

    shared_overrides = sorted(set(specific) & SHARED_KEYS)

    if shared_overrides:
        warnings.warn(
            f"{algorithm}.yaml overrides shared keys {shared_overrides}; "
            "the comparison between algorithms is no longer like for like "
            "on those keys.",
            stacklevel=2,
        )

    config = copy.deepcopy(shared)
    config.update(copy.deepcopy(specific))

    overrides = dict(overrides or {})
    unknown_cli = set(overrides) - allowed

    if unknown_cli:
        raise ValueError(
            f"Unknown override keys for {algorithm}: {sorted(unknown_cli)}"
        )

    config.update(overrides)
    config["algorithm"] = algorithm
    config["shared_overrides"] = shared_overrides
    config["cli_overrides"] = sorted(overrides)

    _coerce_numbers(config)
    _validate(config)

    return config


def _validate(config: dict[str, Any]) -> None:
    for key in ("total_timesteps", "buffer_size", "batch_size"):
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be positive.")

    if int(config["learning_starts"]) < 0:
        raise ValueError("learning_starts must be zero or more.")

    noise = config.get("action_noise")

    if noise is not None:
        if noise.get("type", "normal") not in ACTION_NOISE_TYPES:
            raise ValueError(
                f"action_noise.type must be one of {ACTION_NOISE_TYPES}."
            )

    video = config.get("video")

    if video is not None:
        allowed = {
            "train_every_episodes", "eval_every", "eval_episodes", "final_episodes",
            "cameras", "width", "height", "fps", "lidar",
        }
        unknown = set(video) - allowed

        if unknown:
            raise ValueError(f"Unknown video keys: {sorted(unknown)}. Allowed: {sorted(allowed)}.")

        for key in ("train_every_episodes", "eval_every", "eval_episodes", "final_episodes"):
            if int(video.get(key, 0)) < 0:
                raise ValueError(f"video.{key} must be zero or more.")

    net_arch = config.get("net_arch", {})

    if not isinstance(net_arch, dict) or set(net_arch) != {"pi", "qf"}:
        raise ValueError("net_arch must be a mapping with exactly 'pi' and 'qf'.")


def model_class(algorithm: str):
    from stable_baselines3 import DDPG, SAC, TD3

    return {"sac": SAC, "td3": TD3, "ddpg": DDPG}[algorithm.lower()]


def build_action_noise(noise: dict[str, Any] | None, action_dim: int):
    if not noise or noise.get("type", "normal") == "none":
        return None

    from stable_baselines3.common.noise import (
        NormalActionNoise,
        OrnsteinUhlenbeckActionNoise,
    )

    sigma = float(noise.get("sigma", 0.1)) * np.ones(action_dim)
    mean = np.zeros(action_dim)

    if noise.get("type", "normal") == "ornstein_uhlenbeck":
        return OrnsteinUhlenbeckActionNoise(mean=mean, sigma=sigma)

    return NormalActionNoise(mean=mean, sigma=sigma)


def sb3_kwargs(config: dict[str, Any], action_dim: int) -> dict[str, Any]:
    """Constructor keyword arguments for the configured algorithm."""
    algorithm = config["algorithm"]
    kwargs = {key: config[key] for key in SB3_SHARED_KEYS}
    kwargs["policy_kwargs"] = {
        "net_arch": {
            "pi": list(config["net_arch"]["pi"]),
            "qf": list(config["net_arch"]["qf"]),
        },
        "activation_fn": _activation(config["activation"]),
    }

    if algorithm == "sac":
        for key in ("ent_coef", "target_entropy", "use_sde"):
            if key in config:
                kwargs[key] = config[key]
    else:
        kwargs["action_noise"] = build_action_noise(
            config.get("action_noise"), action_dim
        )

        if algorithm == "td3":
            for key in ("policy_delay", "target_policy_noise", "target_noise_clip"):
                if key in config:
                    kwargs[key] = config[key]

    return kwargs


def build_model(
    config: dict[str, Any],
    env,
    *,
    seed: int,
    device: str = "auto",
    tensorboard_log: str | None = None,
    verbose: int = 0,
):
    cls = model_class(config["algorithm"])
    action_dim = int(np.prod(env.action_space.shape))

    return cls(
        "MlpPolicy",
        env,
        seed=seed,
        device=device,
        tensorboard_log=tensorboard_log,
        verbose=verbose,
        **sb3_kwargs(config, action_dim),
    )


def describe_config_for_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """A JSON-safe copy of the resolved config."""
    return yaml.safe_load(yaml.safe_dump(config))
