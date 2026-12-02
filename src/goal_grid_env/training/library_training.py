"""Library + learner training: one wrapper for SAC, TD3 and DDPG.

Each step the candidates are every frozen skill's deterministic action plus,
for ``library_learner``, the learner's own (exploring) action. The model's own
critic (trained on the new task, so its values are comparable) scores every
candidate, taking the minimum over its Q-networks; the best one acts and goes
into the replay buffer. With probability ``epsilon`` a random candidate acts
instead, so early on, while the critic knows nothing, every skill gets tried.
Training itself is stock SB3: the critic and the learner learn off-policy from
whatever acted.

    library_learner   candidates = skills + learner (can improve on the library)
    library_select    candidates = skills only; the critic learns which to use
                      (the actor still trains, for the critic's targets, but never acts)

``predict`` (evaluation, learning checks) selects the same way with no epsilon,
and with the learner's deterministic action.

``attach_library`` turns a built or loaded model into its library version by
swapping in a subclass of its own class, so the same code serves all three
algorithms and resumed runs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

LEARNER = "learner"
_CLASSES: dict[type, type] = {}


class LibraryMixin:
    """Overrides action choice only; see the module docstring.

    Not used as a base class: attach_library copies these methods into a
    direct subclass of the model's own class (SAC, TD3 or DDPG), because only
    a plain subclass keeps the memory layout that lets an existing model's
    class be swapped. Hence no super() below.
    """

    _is_library_class = True
    _library_skills: list = []
    _library_learner: bool = True
    _library_epsilon: float = 0.0
    _last_choice: list[int] | None = None

    @property
    def candidate_names(self) -> list[str]:
        names = [skill.name for skill in self._library_skills]

        return [*names, LEARNER] if self._library_learner else names

    def _excluded_save_params(self) -> list[str]:
        # The frozen skills are separate runs; they are not part of this model.
        return [*type(self).__mro__[1]._excluded_save_params(self), "_library_skills", "_last_choice"]

    def _select(self, obs: np.ndarray, learner_scaled: np.ndarray | None, *, explore: bool):
        """Scaled actions (n_envs, act_dim) and the chosen candidate per env."""
        import torch

        obs_tensor, _ = self.policy.obs_to_tensor(obs)
        candidates = []

        with torch.no_grad():
            for skill in self._library_skills:
                skill_obs, _ = skill.model.policy.obs_to_tensor(obs)
                action = skill.model.policy._predict(skill_obs, deterministic=True)
                candidates.append(action.to(self.device).clamp(-1.0, 1.0))

            if learner_scaled is not None:
                candidates.append(torch.as_tensor(learner_scaled, dtype=torch.float32, device=self.device))

            stacked = torch.stack(candidates)  # (K, n, act)
            k, n = stacked.shape[:2]
            values = self.critic(obs_tensor.repeat(k, 1), stacked.reshape(k * n, -1))
            q = torch.min(torch.cat(values, dim=1), dim=1).values.reshape(k, n)
            choice = torch.argmax(q, dim=0).cpu().numpy()

        if explore and self._library_epsilon > 0:
            for env in range(n):
                if np.random.random() < self._library_epsilon:
                    choice[env] = np.random.randint(k)

        actions = stacked.cpu().numpy()[choice, np.arange(n)]
        self._last_choice = [int(c) for c in choice]

        return actions, choice

    def _sample_action(self, learning_starts: int, action_noise=None, n_envs: int = 1):
        learner_scaled = None

        if self._library_learner:
            if self.num_timesteps < learning_starts and not (self.use_sde and self.use_sde_at_warmup):
                unscaled = np.array([self.action_space.sample() for _ in range(n_envs)])
            else:
                unscaled, _ = self.policy.predict(self._last_obs, deterministic=False)

            learner_scaled = self.policy.scale_action(unscaled)

            if action_noise is not None:
                learner_scaled = np.clip(learner_scaled + action_noise(), -1, 1)

        scaled, _ = self._select(np.asarray(self._last_obs), learner_scaled, explore=True)

        return self.policy.unscale_action(scaled), scaled

    def predict(self, observation, state=None, episode_start=None, deterministic: bool = False):
        obs = np.asarray(observation)
        single = obs.ndim == 1
        batch = obs.reshape(1, -1) if single else obs
        learner_scaled = None

        if self._library_learner:
            unscaled, _ = self.policy.predict(batch, deterministic=deterministic)
            learner_scaled = self.policy.scale_action(unscaled)

        scaled, _ = self._select(batch, learner_scaled, explore=False)
        action = self.policy.unscale_action(scaled)

        return (action[0] if single else action), state


def attach_library(model, skills, *, learner: bool, epsilon: float):
    """Make ``model`` (SAC, TD3 or DDPG, new or loaded) choose among the skills."""
    base = type(model)

    if getattr(base, "_is_library_class", False):
        base = base.__mro__[1]

    if base not in _CLASSES:
        methods = {k: v for k, v in vars(LibraryMixin).items() if not k.startswith("__")}
        _CLASSES[base] = type(f"Library{base.__name__}", (base,), methods)

    model.__class__ = _CLASSES[base]
    model._library_skills = list(skills)
    model._library_learner = bool(learner)
    model._library_epsilon = float(epsilon)
    model._last_choice = None

    return model


class SelectionLogger(BaseCallback):
    """Per training episode: the share of steps each candidate acted, and how
    often the choice switched -> metrics/selection.csv (and W&B)."""

    def __init__(self, path: Path, names: list[str], *, append: bool = False):
        super().__init__()
        self.path = Path(path)
        self.names = list(names)
        self._append = append
        self._counts = np.zeros(len(self.names))
        self._switches = 0
        self._previous = None
        self._episode = 0
        self._file = None
        self._writer = None

    def _on_training_start(self) -> None:
        if self._file is None:
            resume = self._append and self.path.exists()
            self._file = self.path.open("a" if resume else "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)

            if not resume:
                self._writer.writerow(["episode", "timesteps", "switches", *[f"share_{n}" for n in self.names]])

    def _on_step(self) -> bool:
        choice = getattr(self.model, "_last_choice", None)

        if choice:
            self._counts[choice[0]] += 1
            self._switches += int(self._previous is not None and choice[0] != self._previous)
            self._previous = choice[0]

        if bool(np.asarray(self.locals.get("dones", [False]))[0]):
            self._episode += 1
            shares = self._counts / max(1.0, self._counts.sum())
            self._writer.writerow([self._episode, self.num_timesteps, self._switches, *[round(float(s), 4) for s in shares]])
            self._file.flush()
            _log({f"selection/share_{n}": float(s) for n, s in zip(self.names, shares)} | {"selection/switches": self._switches},
                 self.num_timesteps)
            self._counts[:] = 0
            self._switches = 0
            self._previous = None

        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.flush()


def _log(values: dict[str, Any], step: int) -> None:
    try:
        import wandb
    except ImportError:  # pragma: no cover
        return

    if wandb.run is not None:
        wandb.log(values, step=step)
