import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from torch import optim

class MasterWeightOptimizer:
    """
    Optimizer wrapper implementing fp32 master weights for a bf16 model.

    The model keeps bf16 parameters for fast forward/backward passes. The
    inner optimizer (AdamW) steps on persistent fp32 master copies, so small
    updates are not rounded away by bf16 (~8 mantissa bits) and Adam moments
    stay in fp32. After each step the masters are copied back into the bf16
    model params. Gradients are also accumulated in fp32 (call
    accumulate_grads() after each backward) so grad accumulation across
    minibatches doesn't lose precision either.

    pairs: list of (model_param, fp32_master) — trainable params only.
    The inner optimizer's param groups must reference the fp32 masters.
    """

    def __init__(self, inner: optim.Optimizer, pairs: List[Tuple[torch.Tensor, torch.Tensor]]):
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
        """Flush bf16 model grads into fp32 master grads, then clear them."""
        for model_p, master_p in self.pairs:
            if model_p.grad is None:
                continue
            g = model_p.grad.detach().to(torch.float32)
            if master_p.grad is None:
                master_p.grad = g
            else:
                master_p.grad.add_(g)
            model_p.grad = None

    def clip_and_step(self, max_grad_norm: Optional[float] = None):
        """Clip fp32 master grads, step, and round masters back into bf16."""
        masters = [m for _, m in self.pairs if m.grad is not None]
        if max_grad_norm is not None and masters:
            nn.utils.clip_grad_norm_(masters, max_grad_norm)
        self.inner.step()
        with torch.no_grad():
            for model_p, master_p in self.pairs:
                model_p.data.copy_(master_p.data)

    def step(self):
        self.accumulate_grads()
        self.clip_and_step(None)

    def sync_masters_from_model(self):
        """Re-seed masters from model weights (after loading a checkpoint or
        externally mutating model params, e.g. an actor-head reset)."""
        with torch.no_grad():
            for model_p, master_p in self.pairs:
                master_p.data.copy_(model_p.data.to(torch.float32))

    def state_dict(self):
        return {
            "inner": self.inner.state_dict(),
            "masters": [m.detach().cpu() for _, m in self.pairs],
        }

    def load_state_dict(self, sd):
        if "inner" in sd:
            # New-style checkpoint: restore exact fp32 masters.
            self.inner.load_state_dict(sd["inner"])
            with torch.no_grad():
                for (model_p, master_p), saved in zip(self.pairs, sd["masters"]):
                    master_p.data.copy_(saved.to(master_p.device))
                    model_p.data.copy_(master_p.data)
        else:
            # Legacy checkpoint (optimizer stepped bf16 weights directly).
            # torch casts the fp state tensors to the fp32 master dtype on load;
            # masters themselves were already seeded from the model weights.
            self.inner.load_state_dict(sd)


def _clip_and_step(net: nn.Module, opt, max_grad_norm: float):
    if isinstance(opt, MasterWeightOptimizer):
        opt.clip_and_step(max_grad_norm)
    else:
        nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        opt.step()


def _init_optimizer(self):
        """
        Initializes the optimizer applying gradients and learning rates 
        based on the active training mode.
        """
        if self.net is None:
            return
            
        zones = self.net.get_parameter_zones()
        active_grads, lr_mults = self._get_zone_config()
        
        # 1. APPLY GRADIENT TOGGLES
        for zone_name, params in zones.items():
            requires_grad = active_grads[zone_name]
            for _, p in params:
                p.requires_grad = requires_grad
                
        # 2. BUILD PARAMETER GROUPS WITH WEIGHT DECAY LOGIC
        wd_val = float(getattr(self.cfg, "weight_decay", 0.01))
        base_lr = float(self.cfg.lr)
        
        param_groups = []
        master_pairs = []  # (bf16 model param, fp32 master) pairs

        for zone_name, params in zones.items():
            if not active_grads[zone_name]:
                continue # Skip frozen zones entirely

            decay, no_decay = [], []
            for name, p in params:
                # fp32 master copy: AdamW steps this; it is rounded back into
                # the bf16 model param after each step (MasterWeightOptimizer).
                master = p.detach().to(torch.float32).clone()
                master_pairs.append((p, master))

                # Standard Transformer Rule: No decay on LayerNorm, Bias, or 1D tensors
                no_decay_condition = (any(x in name for x in ["_emb", "norm"]) or name.endswith(".bias") or p.ndim == 1)

                if no_decay_condition:
                    no_decay.append(master)
                else:
                    decay.append(master)
                    
            # Pull the mode-specific multiplier from the grid
            target_lr = base_lr * lr_mults[zone_name]
            
            if decay:
                param_groups.append({"params": decay, "lr": target_lr, "weight_decay": wd_val, "name": f"{zone_name}_wd"})
            if no_decay:
                param_groups.append({"params": no_decay, "lr": target_lr, "weight_decay": 0.0, "name": f"{zone_name}_stable"})

        inner = optim.AdamW(param_groups, eps=1e-5)
        self.opt = ppo_core.MasterWeightOptimizer(inner, master_pairs)
        self._init_scheduler()