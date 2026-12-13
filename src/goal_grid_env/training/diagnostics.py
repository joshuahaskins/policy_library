"""Watching a policy change during training: forgetting, plasticity, critic vs actor.

DiagnosticsCallback (``diagnostics_every_steps``): a fixed probe set of states,
recorded at the start by the starting policy on the training course and on
the probe courses (default: the 11 skill courses), is pushed through the
current networks every N steps. Per probe group (``course`` = the training
course, ``skills`` = the probe courses) it logs to metrics/diagnostics.csv:

    q_mean / q_min / q_max     critic value of the current action (min of the Q-nets)
    q_start_action             critic value of the STARTING policy's action
    action_drift               RMS change of the action from the starting policy's
    action_saturation          share of action components at |a| > 0.99
and for the networks:
    actor_dormant / critic_dormant   share of hidden units that are dormant
                                     (Sokar et al. 2023: mean activation < 2.5% of
                                     the layer's mean, on the probe states)
    actor_srank / critic_srank       effective rank of the last hidden layer
                                     (Kumar et al. 2021, delta = 0.01)
    actor_norm / critic_norm         parameter L2 norm
    actor_loss / critic_loss         SB3's last logged training losses

RetentionCallback (``retention_every_steps``): success on each probe course
(default: the 11 skill courses) every N steps, starting before the first
update -> metrics/retention.csv. Falling there while the training course
improves (or collapses) is forgetting.

freeze_hidden_layers / ActorWarmup: the "cheap fixes" -- keep the first N
hidden layers of actor and critics fixed, or keep the whole actor fixed for
the first K steps so the critic adapts to the new reward first.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

DEFAULT_PROBE_ENV = "generalist/G_all_skills"


# --- networks -------------------------------------------------------------------


def _sequentials(model):
    """(actor MLP, [critic MLPs]) for SAC / TD3 / DDPG."""
    actor = model.actor
    actor_net = getattr(actor, "mu", None) or actor.latent_pi  # TD3/DDPG: mu; SAC: latent_pi

    return actor_net, list(model.critic.q_networks)


def _hidden_linears(seq):
    import torch.nn as nn

    layers = [m for m in seq if isinstance(m, nn.Linear)]
    # A TD3 actor / critic ends in an output Linear; SAC's latent_pi is all hidden.
    return layers[:-1] if any(isinstance(m, nn.Tanh) for m in seq) or layers[-1].out_features == 1 else layers


def freeze_hidden_layers(model, count: int) -> list[str]:
    """Stop training the first ``count`` hidden layers of the actor and of every
    critic (their targets then settle on the frozen values)."""
    actor_net, critics = _sequentials(model)
    frozen = []

    for name, seq in [("actor", actor_net)] + [(f"critic{i}", q) for i, q in enumerate(critics)]:
        for index, layer in enumerate(_hidden_linears(seq)[:count]):
            for param in layer.parameters():
                param.requires_grad_(False)

            frozen.append(f"{name}.layer{index}")

    return frozen


class ActorWarmup(BaseCallback):
    """Keep the actor fixed for the first ``steps`` steps of this run."""

    def __init__(self, steps: int):
        super().__init__()
        self.steps = int(steps)
        self._released = False

    def _set(self, trainable: bool) -> None:
        for param in self.model.actor.parameters():
            param.requires_grad_(trainable)

    def _on_training_start(self) -> None:
        if not self._released and self.num_timesteps < self.steps:
            self._set(False)

    def _on_step(self) -> bool:
        if not self._released and self.num_timesteps >= self.steps:
            self._set(True)
            self._released = True

        return True


def _activations(seq, x):
    """Post-ReLU activations of each hidden layer of an MLP."""
    import torch.nn as nn

    out = []

    for module in seq:
        x = module(x)

        if isinstance(module, nn.ReLU):
            out.append(x)

    return out


def dormant_share(acts, tau: float = 0.025) -> float:
    """Share of hidden units whose mean activation is below tau x layer mean."""
    dormant = total = 0

    for a in acts:
        score = a.abs().mean(dim=0)
        score = score / (score.mean() + 1e-9)
        dormant += int((score <= tau).sum())
        total += score.numel()

    return dormant / max(1, total)


def srank(features, delta: float = 0.01) -> int:
    """Smallest k whose top-k singular values hold 1 - delta of the sum."""
    import torch

    s = torch.linalg.svdvals(features)
    cumulative = torch.cumsum(s, 0) / (s.sum() + 1e-12)

    return int((cumulative < 1 - delta).sum()) + 1


def _norm(module) -> float:
    return float(sum(float((p.detach() ** 2).sum()) for p in module.parameters()) ** 0.5)


# --- probe states -----------------------------------------------------------------


def collect_probe(model, env, *, episodes: int, every: int, limit: int, seed: int) -> np.ndarray:
    """States visited by ``model`` (deterministic) in ``env``, every ``every``th step."""
    states = []

    for index in range(episodes):
        obs, _ = env.reset(seed=seed + index)
        step = 0

        while True:
            if step % every == 0:
                states.append(np.asarray(obs, dtype=np.float32))

            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            step += 1

            if terminated or truncated:
                break

    states = np.stack(states)

    if len(states) > limit:
        states = states[np.random.default_rng(seed).choice(len(states), limit, replace=False)]

    return states


def course_count(env) -> int:
    from .adaptive import course_count as count

    return count(env)


class DiagnosticsCallback(BaseCallback):
    COLUMNS = (
        "timesteps",
        *[f"{g}_{m}" for g in ("course", "skills") for m in
          ("q_mean", "q_min", "q_max", "q_start_action", "action_drift", "action_saturation")],
        "actor_dormant", "critic_dormant", "actor_srank", "critic_srank",
        "actor_norm", "critic_norm", "actor_loss", "critic_loss",
    )

    def __init__(self, path: Path, probes: dict[str, np.ndarray], every_steps: int, *, append: bool = False,
                 start: dict[str, np.ndarray] | None = None):
        super().__init__()
        self.path = Path(path)
        self.probes = probes
        self.every_steps = int(every_steps)
        self._append = append
        self._start = start  # starting actions per group; set at first measure if None
        self._next = 0
        self._file = None

    def _open(self):
        resume = self._append and self.path.exists()
        self._file = self.path.open("a" if resume else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.COLUMNS, extrasaction="ignore")

        if not resume:
            self._writer.writeheader()

    def _on_training_start(self) -> None:
        if self._file is None:
            self._open()
            self._next = self.num_timesteps

            if self._start is None:
                self._start = {g: self._actions(s) for g, s in self.probes.items()}

            if self.num_timesteps == 0 or not self._append:
                self.measure()

    def _actions(self, states: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            obs = torch.as_tensor(states, device=self.model.device)
            return self.model.actor(obs, deterministic=True).cpu().numpy() if _is_sac(self.model) \
                else self.model.actor(obs).cpu().numpy()

    def _q(self, obs, actions):
        import torch

        values = self.model.critic(obs, torch.as_tensor(actions, device=self.model.device))

        return torch.min(torch.cat(values, dim=1), dim=1).values

    def measure(self) -> dict[str, Any]:
        import torch

        row: dict[str, Any] = {"timesteps": int(self.num_timesteps)}
        actor_net, critics = _sequentials(self.model)

        with torch.no_grad():
            for group, states in self.probes.items():
                obs = torch.as_tensor(states, device=self.model.device)
                actions = self._actions(states)
                q = self._q(obs, actions)
                q_start = self._q(obs, self._start[group])
                drift = np.sqrt(np.mean((actions - self._start[group]) ** 2))
                row.update({
                    f"{group}_q_mean": float(q.mean()), f"{group}_q_min": float(q.min()),
                    f"{group}_q_max": float(q.max()), f"{group}_q_start_action": float(q_start.mean()),
                    f"{group}_action_drift": float(drift),
                    f"{group}_action_saturation": float(np.mean(np.abs(actions) > 0.99)),
                })

            states = np.concatenate(list(self.probes.values()))
            obs = torch.as_tensor(states, device=self.model.device)
            actor_acts = _activations(actor_net, obs)
            critic_input = torch.cat([obs, torch.as_tensor(self._actions(states), device=self.model.device)], dim=1)
            critic_acts = _activations(critics[0], critic_input)
            row.update({
                "actor_dormant": dormant_share(actor_acts), "critic_dormant": dormant_share(critic_acts),
                "actor_srank": srank(actor_acts[-1]), "critic_srank": srank(critic_acts[-1]),
                "actor_norm": _norm(self.model.actor), "critic_norm": _norm(self.model.critic),
            })

        logged = getattr(self.model.logger, "name_to_value", {}) or {}
        row["actor_loss"] = logged.get("train/actor_loss")
        row["critic_loss"] = logged.get("train/critic_loss")
        self._writer.writerow(row)
        self._file.flush()
        _wandb({f"diag/{k}": v for k, v in row.items() if k != "timesteps" and v is not None}, row["timesteps"])

        return row

    def _on_step(self) -> bool:
        if self.every_steps > 0 and self.num_timesteps >= self._next + self.every_steps:
            self._next = self.num_timesteps
            self.measure()

        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.flush()


def _is_sac(model) -> bool:
    return hasattr(model.actor, "latent_pi")


class RetentionCallback(BaseCallback):
    """Success on each probe course every N steps -> metrics/retention.csv."""

    def __init__(self, path: Path, env, every_steps: int, episodes_per_course: int, *, seed: int, append: bool = False):
        super().__init__()
        self.path = Path(path)
        self.env = env
        self.every_steps = int(every_steps)
        self.episodes = int(episodes_per_course)
        self.seed = int(seed)
        self._append = append
        self._next = None
        self._file = None

    def _on_training_start(self) -> None:
        if self._file is None:
            resume = self._append and self.path.exists()
            self._file = self.path.open("a" if resume else "w", newline="", encoding="utf-8")
            self._writer = None
            self._resume = resume
            self._next = self.num_timesteps

            if not resume:
                self.measure()

    def measure(self) -> dict[str, Any]:
        from .evaluation import run_episodes

        records = run_episodes(self.model, self.env, episodes=self.episodes * course_count(self.env), seed=self.seed)
        by_course: dict[str, list[bool]] = {}

        for record in records:
            by_course.setdefault(str(record.get("course_id")), []).append(bool(record["success"]))

        row = {"timesteps": int(self.num_timesteps),
               "mean_success": float(np.mean([np.mean(v) for v in by_course.values()]))}
        row.update({course: float(np.mean(v)) for course, v in sorted(by_course.items())})

        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row))

            if not self._resume:
                self._writer.writeheader()

        self._writer.writerow(row)
        self._file.flush()
        _wandb({f"retention/{k}": v for k, v in row.items() if k != "timesteps"}, row["timesteps"])

        return row

    def _on_step(self) -> bool:
        if self.every_steps > 0 and self.num_timesteps >= self._next + self.every_steps:
            self._next = self.num_timesteps
            self.measure()

        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.flush()


def _wandb(values: dict[str, Any], step: int) -> None:
    try:
        import wandb
    except ImportError:  # pragma: no cover
        return

    if wandb.run is not None:
        wandb.log(values, step=step)
