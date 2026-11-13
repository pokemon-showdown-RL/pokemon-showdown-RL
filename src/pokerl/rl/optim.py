
import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from torch import optim

from torch import optim
from pokerl.rl.optim import MasterWeightOptimizer, _clip_and_step


class MasterWeightOptimizer:
    """
    Optimizer wrapper implementing fp32 master weights for a bf16 model.
    """

    def __init__(
        self,
        inner: optim.Optimizer,
        pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    ):
        self.inner = inner
        self.pairs = pairs

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.inner.zero_grad(set_to_none=set_to_none)
        for model_p, _ in self.pairs:
            model_p.grad = None

    def accumulate_grads(self):
        """Transfer model gradients into fp32 master gradients."""
        for model_p, master_p in self.pairs:
            if model_p.grad is None:
                continue

            g = model_p.grad.detach().to(
                device=master_p.device,
                dtype=torch.float32,
            )

            if master_p.grad is None:
                master_p.grad = g.clone()
            else:
                master_p.grad.add_(g)

            model_p.grad = None

    def clip_and_step(self, max_grad_norm: Optional[float] = None):
        """Clip fp32 gradients, update masters, and sync model weights."""
        masters = [m for _, m in self.pairs if m.grad is not None]

        if max_grad_norm is not None and masters:
            nn.utils.clip_grad_norm_(masters, max_grad_norm)

        self.inner.step()

        with torch.no_grad():
            for model_p, master_p in self.pairs:
                model_p.copy_(master_p)

    def step(self):
        self.accumulate_grads()
        self.clip_and_step(None)

    def sync_masters_from_model(self):
        """Synchronize fp32 masters with model parameters."""
        with torch.no_grad():
            for model_p, master_p in self.pairs:
                master_p.copy_(model_p.to(torch.float32))

    def state_dict(self):
        return {
            "inner": self.inner.state_dict(),
            "masters": [
                m.detach().cpu().clone()
                for _, m in self.pairs
            ],
        }

    def load_state_dict(self, sd):
        if "inner" in sd:
            self.inner.load_state_dict(sd["inner"])

            if len(sd["masters"]) != len(self.pairs):
                raise ValueError("Checkpoint master parameter count mismatch")

            with torch.no_grad():
                for (model_p, master_p), saved in zip(
                    self.pairs, sd["masters"]
                ):
                    master_p.copy_(saved.to(
                        device=master_p.device,
                        dtype=torch.float32,
                    ))
                    model_p.copy_(master_p)
        else:
            # Legacy checkpoint: masters must already be initialized
            # from the restored model parameters.
            self.sync_masters_from_model()
            self.inner.load_state_dict(sd)


def _clip_and_step(net: nn.Module, opt, max_grad_norm: float):
    if isinstance(opt, MasterWeightOptimizer):
        opt.accumulate_grads()
        opt.clip_and_step(max_grad_norm)
    else:
        nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        opt.step()
