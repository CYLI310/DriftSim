"""The learning half of live RL: PPO fine-tuning of the sim-trained policy on the car's own episodes.

Runs in its own process (``learner_main``), so an update never delays the 50 Hz loop. Starting from the
trained checkpoint:

* the critic: the trained one sees the simulator's state (privileged), which the car does not have, so
  a new critic on the sensor observation replaces it and the first ``critic_warmup`` updates train
  only that critic (the policy stays as it is until the critic is useful). A live checkpoint already
  has a sensor critic and resumes without warm-up;
* the policy: clipped PPO with a small learning rate, early stop at ``target_kl``, the CAPS smoothness
  terms of the original training and an anchor that keeps the mean action near the sim policy's;
* frozen: the observation normalization, the grip estimator (the car has no grip label) and the
  exploration std (``explore`` x the trained std, fixed so the behaviour policy is known);
* the guard: every policy version drives ``rollback_episodes`` episodes before it is judged; one whose
  mean return falls ``rollback_margin`` below the best version's is replaced by the best (and the
  learning rate halves). ``best.pt`` / ``policy.pt`` in the live folder have the trainer's checkpoint
  format, so ``driftsim-export <live folder>`` exports the car-tuned policy like any run.
"""
from __future__ import annotations

import copy
import json
import math
import queue
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import LiveConfig


def checkpoint_path(model: str | Path) -> Path:
    """A run / live folder (best.pt, else policy.pt) or a .pt file."""
    p = Path(model)
    if p.is_dir():
        for name in ("best.pt", "policy.pt"):
            if (p / name).is_file():
                return p / name
        raise FileNotFoundError(f"{p} has no best.pt or policy.pt")
    if p.suffix != ".pt":
        raise ValueError(f"{p}: give the training run folder (or its .pt), not the exported model")
    return p


def deploy_weights(model) -> dict[str, np.ndarray]:
    """The runtime's weight dict (same keys as policy.npz) of an ActorCritic."""
    import torch
    from torch import nn
    w = dict(obs_mean=model.norm.mean.detach().cpu().numpy().astype(np.float32),
             obs_inv_std=(1.0 / torch.sqrt(model.norm.var.detach() + 1e-8)).cpu().numpy().astype(np.float32),
             obs_clip=np.float32(model.norm.clip))
    for prefix, seq in (("actor", model.actor), ("est", model.est)):
        if seq is None:
            continue
        lin = [m for m in seq if isinstance(m, nn.Linear)]
        for k, m in enumerate(lin):
            w[f"{prefix}{k}_w"] = m.weight.detach().cpu().numpy().astype(np.float32)
            w[f"{prefix}{k}_b"] = m.bias.detach().cpu().numpy().astype(np.float32)
    return w


def prepare_model(ckpt: str | Path, cfg: LiveConfig):
    """(model, env config, ppo config, checkpoint dict, warm-up updates) ready for live fine-tuning."""
    import torch
    from ..rl.ppo import _mlp, load_checkpoint
    model, env_cfg, ppo, ck = load_checkpoint(ckpt)
    warmup = 0
    if model.n_priv:                                  # the car has no simulator state: a sensor-only critic
        n_obs = model.norm.mean.shape[0]
        torch.manual_seed(cfg.seed)
        model.critic = _mlp([n_obs, *ppo.hidden, 1], 1.0)
        model.n_priv, model.priv_norm = 0, None
        warmup = cfg.critic_warmup
    live = ck.get("live") or {}
    if not live:                                      # first live run: exploration = a share of the trained std
        with torch.no_grad():
            model.log_std += math.log(max(cfg.explore, 1e-3))
    model.log_std.requires_grad_(False)
    if model.est is not None:
        for p in model.est.parameters():
            p.requires_grad_(False)
    return model.train(), env_cfg, ppo, ck, warmup


def save_live(state_dict: dict, log_std, path: Path, ck: dict, version: int, info: dict) -> None:
    """A checkpoint in the trainer's format (loadable by load_checkpoint, exportable by driftsim-export)."""
    import torch
    out = {k: v for k, v in ck.items() if k not in ("state_dict", "arch", "iteration", "evaluation", "live")}
    est = ck.get("arch", {}).get("estimator", [])
    out.update(state_dict={k: v.detach().cpu() for k, v in state_dict.items()},
               arch=dict(n_priv=0, estimator=est), iteration=version, evaluation=None,
               live=dict(info, version=version, behaviour_log_std=[float(x) for x in log_std]))
    tmp = path.with_suffix(".tmp")
    torch.save(out, tmp)
    tmp.replace(path)


class Learner:
    def __init__(self, ckpt: str | Path, cfg: LiveConfig, out: Path | None):
        import torch
        self.torch = torch
        self.cfg, self.out = cfg, out
        self.model, self.env_cfg, self.ppo, self.ck, self.warmup = prepare_model(ckpt, cfg)
        self.anchor = copy.deepcopy(self.model.actor).eval()
        for p in self.anchor.parameters():
            p.requires_grad_(False)
        self.lr = cfg.lr
        self._make_opt()
        self.version = int((self.ck.get("live") or {}).get("version", 0))
        self.buffer: list[dict] = []
        self.returns: dict[int, list[float]] = {self.version: []}
        self.snapshots: dict[int, dict] = {self.version: self._state()}   # weights of the recent versions
        self.best: tuple[int, float, dict] | None = None   # (version, mean return, state_dict)
        self.judged: set[int] = set()
        self.rejected: set[int] = set()
        self.paused = False
        self.n_updates = 0

    def _state(self) -> dict:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _new_version(self, version: int) -> None:
        self.version = version
        self.returns[version] = []
        self.snapshots[version] = self._state()
        keep = sorted(self.snapshots)[-6:]
        self.snapshots = {k: v for k, v in self.snapshots.items() if k in keep}

    def _make_opt(self) -> None:
        params = [p for p in list(self.model.actor.parameters()) + list(self.model.critic.parameters())]
        self.opt = self.torch.optim.Adam(params, lr=self.lr, eps=1e-5)

    def weights_msg(self, note: str = "") -> tuple:
        return ("weights", self.version, deploy_weights(self.model), self.model.log_std.detach().cpu().numpy(), note)

    # ------------------------------------------------------------- episodes in
    def add(self, ep: dict) -> list[tuple]:
        """Take a finished episode; returns the messages for the actor (new weights, update rows)."""
        out: list[tuple] = []
        v = int(ep["version"])
        if v in self.rejected:
            return out
        self.returns.setdefault(v, []).append(float(ep["ret"]))
        out += self._judge(v)
        if not ep["eval"] and not self.paused and self.cfg.learn and v not in self.rejected:
            self.buffer.append(ep)
            # a new policy version is only made once the one driving now has been judged
            proven = self.version in self.judged or self.n_updates < self.warmup
            if proven and sum(len(e["rew"]) for e in self.buffer) >= self.cfg.batch_steps:
                out += self.update()
        return out

    def _judge(self, v: int) -> list[tuple]:
        r = self.returns.get(v, [])
        if v in self.judged or len(r) < self.cfg.rollback_episodes:
            return []
        self.judged.add(v)
        mean = float(np.mean(r[:self.cfg.rollback_episodes]))
        if self.best is None or mean >= self.best[1]:
            if v not in self.snapshots:
                return []
            self.best = (v, mean, self.snapshots[v])
            if self.out is not None:
                save_live(self.best[2], self.model.log_std.detach().cpu().numpy(), self.out / "best.pt", self.ck, v,
                          dict(mean_return=mean))
            return [("state", dict(best_version=v, best_return=round(mean, 2)))]
        if mean < self.best[1] - self.cfg.rollback_margin * abs(self.best[1]):
            self.rejected.update(k for k in self.returns if k > self.best[0])
            self.model.load_state_dict(self.best[2])
            self.lr *= 0.5
            self._make_opt()
            self.buffer = []
            self._new_version(max(self.returns) + 1)
            self.judged.add(self.version)          # the best policy again: no need to judge it twice
            note = (f"version {v} averaged {mean:.1f} against {self.best[1]:.1f} of version {self.best[0]}: "
                    f"rolled back, learning rate now {self.lr:.2g}")
            row = dict(update=self.n_updates, version=self.version, rollback=True, note=note, wall=time.time())
            self._log(row)
            return [self.weights_msg(note), ("update", row)]
        return []

    def revert(self) -> list[tuple]:
        if self.best is None:
            return [("state", dict(note="nothing to revert to yet"))]
        self.model.load_state_dict(self.best[2])
        self.buffer = []
        self.rejected.update(k for k in self.returns if k > self.best[0])
        self._new_version(max(self.returns) + 1)
        self.judged.add(self.version)
        return [self.weights_msg(f"reverted to version {self.best[0]}")]

    # ------------------------------------------------------------- PPO update
    def update(self) -> list[tuple]:
        torch, m, c, ppo = self.torch, self.model, self.cfg, self.ppo
        t0 = time.perf_counter()
        eps, self.buffer = self.buffer, []
        with torch.no_grad():
            obs = torch.as_tensor(np.concatenate([e["obs"] for e in eps]))
            on = m.norm(obs)
            values = m.value(on)
            adv_l, ret_l, k = [], [], 0
            for e in eps:                           # GAE per episode; time-limit cuts bootstrap from the critic
                n = len(e["rew"])
                v = values[k:k + n].numpy()
                last_v = 0.0 if e["terminated"] else float(m.value(m.norm(torch.as_tensor(e["final_obs"][None])))[0])
                adv, gae = np.zeros(n, dtype=np.float32), 0.0
                for t in reversed(range(n)):
                    nv = last_v if t == n - 1 else v[t + 1]
                    delta = e["rew"][t] + ppo.gamma * nv - v[t]
                    gae = delta + ppo.gamma * ppo.lam * gae
                    adv[t] = gae
                adv_l.append(adv)
                ret_l.append(adv + v)
                k += n
            adv = torch.as_tensor(np.concatenate(adv_l))
            ret = torch.as_tensor(np.concatenate(ret_l))
            act = torch.as_tensor(np.concatenate([e["act"] for e in eps]))
            logp_old = torch.as_tensor(np.concatenate([e["logp"] for e in eps]))
            same = torch.ones(len(obs))
            nxt = torch.empty_like(on)
            k = 0
            for e in eps:                           # next observation in the same episode (CAPS temporal term)
                n = len(e["rew"])
                nxt[k:k + n - 1] = on[k + 1:k + n]
                nxt[k + n - 1] = on[k + n - 1]
                same[k + n - 1] = 0.0
                k += n
        critic_only = self.n_updates < self.warmup
        N = len(obs)
        kls, clips, vls, anchors = [], [], [], []
        stop = False
        for _ in range(c.critic_epochs if critic_only else c.epochs):
            perm = torch.randperm(N)
            for s0 in range(0, N, c.minibatch):
                j = perm[s0:s0 + c.minibatch]
                o_j = on[j]
                v_loss = 0.5 * ((m.value(o_j) - ret[j]) ** 2).mean()
                loss = c.value_coef * v_loss
                if not critic_only:
                    g = m.grip(o_j)
                    d = m.dist(o_j, g)
                    logp = d.log_prob(act[j]).sum(-1)
                    ratio = torch.exp(logp - logp_old[j])
                    a_j = adv[j]
                    a_j = (a_j - a_j.mean()) / (a_j.std() + 1e-8)
                    pg = torch.max(-a_j * ratio, -a_j * torch.clamp(ratio, 1 - c.clip, 1 + c.clip)).mean()
                    mu = d.mean
                    with torch.no_grad():
                        mu0 = self.anchor(m._actor_in(o_j, g))
                    l_anchor = ((mu - mu0) ** 2).sum(-1).mean()
                    loss = loss + pg + c.anchor * l_anchor
                    if ppo.smooth_temporal > 0:
                        o_n = nxt[j]
                        mu_n = m.dist(o_n, m.grip(o_n)).mean
                        w = same[j]
                        loss = loss + ppo.smooth_temporal * (((mu - mu_n) ** 2).sum(-1) * w).sum() / w.sum().clamp(min=1)
                    if ppo.smooth_spatial > 0:
                        o_p = o_j + ppo.smooth_sigma * torch.randn_like(o_j)
                        loss = loss + ppo.smooth_spatial * ((mu - m.dist(o_p, m.grip(o_p)).mean) ** 2).sum(-1).mean()
                    with torch.no_grad():
                        kl = float(((ratio - 1) - torch.log(ratio)).mean())
                    kls.append(kl)
                    clips.append(float(((ratio - 1).abs() > c.clip).float().mean()))
                    anchors.append(float(l_anchor.detach()))
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g_ in self.opt.param_groups for p in g_["params"]], c.max_grad_norm)
                self.opt.step()
                vls.append(float(v_loss.detach()))
                if kls and kls[-1] > c.target_kl:
                    stop = True
                    break
            if stop:
                break
        self.n_updates += 1
        msgs: list[tuple] = []
        if not critic_only:
            self._new_version(self.version + 1)
            msgs.append(self.weights_msg())
        row = dict(update=self.n_updates, version=self.version, critic_only=critic_only, steps=N, episodes=len(eps),
                   mean_return=round(float(np.mean([e["ret"] for e in eps])), 2), value_loss=round(float(np.mean(vls)), 4),
                   approx_kl=round(float(np.mean(kls)), 5) if kls else None,
                   clip_frac=round(float(np.mean(clips)), 3) if clips else None,
                   anchor=round(float(np.mean(anchors)), 5) if anchors else None, early_stop=stop, lr=self.lr,
                   seconds=round(time.perf_counter() - t0, 2), wall=time.time())
        self._log(row)
        if self.out is not None:
            save_live(self.model.state_dict(), self.model.log_std.detach().cpu().numpy(), self.out / "policy.pt", self.ck,
                      self.version, dict(updates=self.n_updates))
        msgs.append(("update", row))
        return msgs

    def _log(self, row: dict) -> None:
        if self.out is not None:
            with open(self.out / "updates.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")


def learner_main(ckpt: str, cfg_dict: dict, out: str | None, inbox: Any, outbox: Any) -> None:
    """Process entry: episodes and controls in, weights and update rows out, until ("stop",)."""
    import torch
    torch.set_num_threads(2)                         # leave the other cores to the 50 Hz loop
    learner = Learner(ckpt, LiveConfig(**cfg_dict), Path(out) if out else None)
    outbox.put(learner.weights_msg("learner ready"))
    outbox.put(("state", dict(learner="ready", warmup=learner.warmup)))
    while True:
        try:
            msg = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        if msg[0] == "stop":
            break
        if msg[0] == "episode":
            replies = learner.add(msg[1])
        elif msg[0] == "control" and msg[1] == "pause":
            learner.paused = bool(msg[2])
            replies = [("state", dict(learning_paused=learner.paused))]
        elif msg[0] == "control" and msg[1] == "revert":
            replies = learner.revert()
        else:
            replies = []
        for r in replies:
            outbox.put(r)
    outbox.put(("state", dict(learner="stopped")))


__all__ = ["Learner", "learner_main", "prepare_model", "deploy_weights", "checkpoint_path", "save_live"]
