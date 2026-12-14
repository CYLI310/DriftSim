"""Online PPO for the residual traction-control policy, in its own process (never stalls the control loop).

Starts from a zero policy (= the plain PI controller) or from an earlier run's ``best.pt``. Same guard as
``driftsim-live``: every policy version drives ``rollback_episodes`` throttle applications before it is
judged, and one whose mean return falls ``rollback_margin`` below the best version's is thrown away (back
to the best, learning rate halved). ``best.pt`` / ``policy.pt`` are written to the run folder.
"""
from __future__ import annotations

import json
import queue
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import RLConfig, from_dict, to_dict


def build_nets(n_in: int, cfg: RLConfig):
    import torch
    from torch import nn

    def mlp(sizes, last_zero):
        layers = []
        for k in range(len(sizes) - 1):
            lin = nn.Linear(sizes[k], sizes[k + 1])
            nn.init.orthogonal_(lin.weight, gain=1.0)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if k < len(sizes) - 2:
                layers.append(nn.Tanh())
        if last_zero:
            nn.init.zeros_(layers[-1].weight)
        return nn.Sequential(*layers)

    torch.manual_seed(cfg.seed)
    actor = mlp([n_in, *cfg.hidden, 2], True)
    critic = mlp([n_in, *cfg.hidden, 1], False)
    return actor, critic


def actor_weights(actor) -> dict[str, np.ndarray]:
    from torch import nn
    lins = [m for m in actor if isinstance(m, nn.Linear)]
    w = {}
    for k, m in enumerate(lins):
        w[f"a{k}_w"] = m.weight.detach().cpu().numpy().astype(np.float32)
        w[f"a{k}_b"] = m.bias.detach().cpu().numpy().astype(np.float32)
    return w


class Learner:
    def __init__(self, n_in: int, cfg: RLConfig, out: Path | None, resume: str | None = None):
        import torch
        self.torch, self.cfg, self.out, self.n_in = torch, cfg, out, n_in
        self.actor, self.critic = build_nets(n_in, cfg)
        self.version = 0
        if resume:
            ck = torch.load(resume, map_location="cpu", weights_only=False)
            if ck.get("n_in") != n_in:
                raise ValueError(f"{resume} was trained with {ck.get('n_in')} observations, this run has {n_in}")
            self.actor.load_state_dict(ck["actor"])
            self.critic.load_state_dict(ck["critic"])
            self.version = int(ck.get("version", 0))
        self.lr = cfg.lr
        self._make_opt()
        self.buffer: list[dict] = []
        self.returns: dict[int, list[float]] = {self.version: []}
        self.snapshots: dict[int, dict] = {self.version: self._state()}
        self.best: tuple[int, float, dict] | None = None
        self.judged: set[int] = set()
        self.rejected: set[int] = set()
        self.paused = False
        self.n_updates = 0

    def _state(self) -> dict:
        return dict(actor={k: v.detach().clone() for k, v in self.actor.state_dict().items()},
                    critic={k: v.detach().clone() for k, v in self.critic.state_dict().items()})

    def _load(self, st: dict) -> None:
        self.actor.load_state_dict(st["actor"])
        self.critic.load_state_dict(st["critic"])

    def _make_opt(self) -> None:
        self.opt = self.torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                         lr=self.lr, eps=1e-5)

    def _new_version(self, v: int) -> None:
        self.version = v
        self.returns[v] = []
        self.snapshots[v] = self._state()
        keep = sorted(self.snapshots)[-6:]
        self.snapshots = {k: s for k, s in self.snapshots.items() if k in keep}

    def weights_msg(self, note: str = "") -> tuple:
        return ("weights", self.version, actor_weights(self.actor), note)

    def save(self, name: str, st: dict, version: int, info: dict) -> None:
        if self.out is None:
            return
        path = self.out / name
        tmp = path.with_suffix(".tmp")
        self.torch.save(dict(actor=st["actor"], critic=st["critic"], version=version, n_in=self.n_in,
                             rl=to_dict(self.cfg), info=info), tmp)
        tmp.replace(path)

    # ------------------------------------------------------------------ episodes
    def add(self, ep: dict) -> list[tuple]:
        out: list[tuple] = []
        v = int(ep["version"])
        if v in self.rejected:
            return out
        self.returns.setdefault(v, []).append(float(ep["ret"]))
        out += self._judge(v)
        if ep.get("explore", True) and not self.paused and v == self.version:
            self.buffer.append(ep)
            proven = self.version in self.judged
            if proven and sum(len(e["rew"]) for e in self.buffer) >= self.cfg.batch_steps:
                out += self.update()
        return out

    def _judge(self, v: int) -> list[tuple]:
        r = self.returns.get(v, [])
        if v in self.judged or len(r) < self.cfg.rollback_episodes:
            return []
        self.judged.add(v)
        mean = float(np.mean(r[: self.cfg.rollback_episodes]))
        if self.best is None or mean >= self.best[1]:
            if v not in self.snapshots:
                return []
            self.best = (v, mean, self.snapshots[v])
            self.save("best.pt", self.best[2], v, dict(mean_return=mean))
            return [("state", dict(best_version=v, best_return=round(mean, 3)))]
        if mean < self.best[1] - self.cfg.rollback_margin * abs(self.best[1]):
            self.rejected.update(k for k in self.returns if k > self.best[0])
            self._load(self.best[2])
            self.lr *= 0.5
            self._make_opt()
            self.buffer = []
            self._new_version(max(self.returns) + 1)
            self.judged.add(self.version)
            note = (f"version {v} averaged {mean:.2f} against {self.best[1]:.2f} of version {self.best[0]}: "
                    f"rolled back, learning rate now {self.lr:.2g}")
            row = dict(update=self.n_updates, version=self.version, rollback=True, note=note, wall=time.time())
            self._log(row)
            return [self.weights_msg(note), ("update", row)]
        return []

    # ------------------------------------------------------------------ PPO
    def update(self) -> list[tuple]:
        torch, c = self.torch, self.cfg
        t0 = time.perf_counter()
        eps, self.buffer = self.buffer, []
        with torch.no_grad():
            obs = torch.as_tensor(np.concatenate([e["obs"] for e in eps]))
            values = self.critic(obs).squeeze(-1).numpy()
            advs, rets, k = [], [], 0
            for e in eps:
                n = len(e["rew"])
                v = values[k:k + n]
                last = 0.0 if e["terminated"] else float(self.critic(torch.as_tensor(e["final_obs"][None]))[0, 0])
                adv, gae = np.zeros(n, dtype=np.float32), 0.0
                for t in reversed(range(n)):
                    nv = last if t == n - 1 else v[t + 1]
                    delta = e["rew"][t] + c.gamma * nv - v[t]
                    gae = delta + c.gamma * c.lam * gae
                    adv[t] = gae
                advs.append(adv)
                rets.append(adv + v)
                k += n
            adv = torch.as_tensor(np.concatenate(advs))
            ret = torch.as_tensor(np.concatenate(rets))
            act = torch.as_tensor(np.concatenate([e["act"] for e in eps]))
            logp_old = torch.as_tensor(np.concatenate([e["logp"] for e in eps]))
        std = c.explore_std
        n_all = len(obs)
        kls, vls, clips = [], [], []
        stop = False
        for _ in range(c.epochs):
            perm = torch.randperm(n_all)
            for s0 in range(0, n_all, c.minibatch):
                j = perm[s0:s0 + c.minibatch]
                mu = self.actor(obs[j])
                logp = (-0.5 * ((act[j] - mu) / std) ** 2).sum(-1) - 2 * (np.log(std) + 0.5 * np.log(2 * np.pi))
                ratio = torch.exp(logp - logp_old[j])
                a = adv[j]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1 - c.clip, 1 + c.clip)).mean()
                v_loss = 0.5 * ((self.critic(obs[j]).squeeze(-1) - ret[j]) ** 2).mean()
                loss = pg + 0.5 * v_loss + c.anchor * (mu ** 2).sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
                self.opt.step()
                with torch.no_grad():
                    kl = float(((ratio - 1) - torch.log(ratio)).mean())
                kls.append(kl)
                vls.append(float(v_loss.detach()))
                clips.append(float(((ratio - 1).abs() > c.clip).float().mean()))
                if kl > c.target_kl:
                    stop = True
                    break
            if stop:
                break
        self.n_updates += 1
        self._new_version(self.version + 1)
        row = dict(update=self.n_updates, version=self.version, steps=n_all, episodes=len(eps),
                   mean_return=round(float(np.mean([e["ret"] for e in eps])), 3),
                   value_loss=round(float(np.mean(vls)), 4), approx_kl=round(float(np.mean(kls)), 5),
                   clip_frac=round(float(np.mean(clips)), 3), early_stop=stop, lr=self.lr,
                   seconds=round(time.perf_counter() - t0, 2), wall=time.time())
        self._log(row)
        self.save("policy.pt", self._state(), self.version, dict(updates=self.n_updates))
        return [self.weights_msg(), ("update", row)]

    def _log(self, row: dict) -> None:
        if self.out is not None:
            with open(self.out / "updates.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")


def learner_main(n_in: int, cfg_dict: dict, out: str | None, resume: str | None, inbox: Any, outbox: Any) -> None:
    """Process entry: episodes in, weights and update rows out, until ("stop",)."""
    import torch
    torch.set_num_threads(2)
    learner = Learner(n_in, from_dict(RLConfig, cfg_dict), Path(out) if out else None, resume)
    outbox.put(learner.weights_msg("learner ready"))
    while True:
        try:
            msg = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        if msg[0] == "stop":
            break
        replies = learner.add(msg[1]) if msg[0] == "episode" else []
        if msg[0] == "pause":
            learner.paused = bool(msg[1])
        for r in replies:
            outbox.put(r)
    outbox.put(("state", dict(learner="stopped")))


class InlineLearner:
    """The same learner in this process (tests, and the stand-in in lockstep): ``send`` / ``poll``."""

    def __init__(self, n_in: int, cfg: RLConfig, out: Path | None, resume: str | None = None):
        self.learner = Learner(n_in, cfg, out, resume)
        self._out: list[tuple] = [self.learner.weights_msg("learner ready")]

    def send(self, msg: tuple) -> None:
        if msg[0] == "episode":
            self._out += self.learner.add(msg[1])
        elif msg[0] == "pause":
            self.learner.paused = bool(msg[1])

    def poll(self) -> list[tuple]:
        out, self._out = self._out, []
        return out

    def close(self) -> None:
        pass


class ProcessLearner:
    """The learner in its own process (the real game: never a stall in the control loop)."""

    def __init__(self, n_in: int, cfg: RLConfig, out: Path | None, resume: str | None = None):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=learner_main, args=(n_in, to_dict(cfg), str(out) if out else None, resume,
                                                           self.inbox, self.outbox), daemon=True)
        self.proc.start()

    def send(self, msg: tuple) -> None:
        self.inbox.put(msg)

    def poll(self) -> list[tuple]:
        out = []
        while True:
            try:
                out.append(self.outbox.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        self.inbox.put(("stop",))
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.terminate()


__all__ = ["Learner", "InlineLearner", "ProcessLearner", "learner_main", "build_nets", "actor_weights"]
