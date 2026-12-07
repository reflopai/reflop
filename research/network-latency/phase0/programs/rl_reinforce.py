# SPDX-License-Identifier: Apache-2.0
"""Reinforcement learning with the environment on the Guest: REINFORCE on a cart-pole simulated in plain Python
(the classic equations, written here). Every environment step needs the policy's action as a Python int, so the
policy runs on reFLOP and the action comes back each step. Units: environment steps; the update after each episode
is counted in the same window."""

from __future__ import annotations

import math
import random

import torch

from .common import mlp


class CartPole:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.s = [self.rng.uniform(-0.05, 0.05) for _ in range(4)]
        self.t = 0
        return list(self.s)

    def step(self, a):
        x, dx, th, dth = self.s
        f = 10.0 if a == 1 else -10.0
        ct, st = math.cos(th), math.sin(th)
        tmp = (f + 0.05 * dth * dth * st) / 1.1
        thacc = (9.8 * st - ct * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * ct * ct / 1.1))
        xacc = tmp - 0.05 * thacc * ct / 1.1
        x, dx, th, dth = x + 0.02 * dx, dx + 0.02 * xacc, th + 0.02 * dth, dth + 0.02 * thacc
        self.s = [x, dx, th, dth]
        self.t += 1
        done = abs(x) > 2.4 or abs(th) > 0.2095 or self.t >= 200
        return list(self.s), 1.0, done


def _run(sample_on: str, validate: bool = True):
    def run(dev, tr):
        torch.distributions.Distribution.set_default_validate_args(validate)
        pol = mlp(dev, d_in=4, h=64, n_cls=2)
        opt = torch.optim.Adam(pol.parameters(), lr=1e-2)
        env = CartPole(0)
        state = {"started": False}

        def episode():
            obs, logps, rews, done = env.reset(), [], [], False
            while not done:
                logits = pol(torch.tensor(obs).unsqueeze(0).to(dev))
                dist = torch.distributions.Categorical(logits=logits)
                if sample_on == "server":
                    a = dist.sample()
                    act = int(a.item())
                else:  # read the probabilities, sample on the Guest
                    act = int(torch.multinomial(dist.probs.cpu(), 1).item())
                    a = torch.tensor([act]).to(dev)
                logps.append(dist.log_prob(a))
                obs, r, done = env.step(act)
                rews.append(r)
                if state["started"]:
                    tr.tick()
            ret, g = [], 0.0
            for r in reversed(rews):
                g = r + 0.99 * g
                ret.append(g)
            ret = torch.tensor(ret[::-1])
            ret = ((ret - ret.mean()) / (ret.std() + 1e-8)).to(dev)
            loss = -(torch.stack([lp.squeeze() for lp in logps]) * ret).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        episode()
        import reflop
        reflop.synchronize()
        state["started"] = True
        tr.begin()
        for _ in range(3):
            episode()
        return "env step"
    return run


VARIANTS = {"sample_on_server": _run("server"), "probs_to_guest": _run("guest"),
            "sample_on_server_no_validate": _run("server", False)}
VARIANTS["sample_on_server_no_validate"].__doc__ = ("the same with Distribution.set_default_validate_args(False) "
                                                    "(python -O does the same)")
VARIANTS["sample_on_server"].__doc__ = "Categorical.sample() on reFLOP, action read with .item()"
VARIANTS["probs_to_guest"].__doc__ = "probabilities read with .cpu(), action sampled on the Guest"
