"""
Battle step buffer for PPO.

Collects steps from *finished* battles until exactly ``capacity`` (default
36,864) steps are held, then deals them out as minibatches for ``ppo_update``.

Layout notes (matched to ppo_core.AsyncEpisodeDataset)
------------------------------------------------------
* Data is stored as 8 flat, time-ordered tensors:
      0 obs  1 act  2 logp  3 val  4 adv  5 ret  6 next_hp  7 ep_ids
  ``obs`` lives on CPU; everything else lives on ``device`` (same convention
  as the original class).
* Steps of one episode stay contiguous and in temporal order. The transformer
  trains on packed sequences with an episodic attention mask, so only whole
  episodes may be shuffled -- never individual steps.
* ``ep_ids`` are relabelled on the way in so they are unique across battles,
  regardless of what the workers send.
* Advantages / returns must already be computed (GAE) per finished battle
  before calling ``add_steps``.

Typical use
-----------
    ds = BattleDataset(capacity=36_864, device="cuda")

    # worker/learner loop
    ready = ds.add_steps(obs, act, logp, val, adv, ret, next_hp, ep_ids)
    if ready:
        ppo_update(net, opt, ds, ...)   # calls ds.iter_minibatches(...)
        ds.clear()                      # frees the buffer for the next round
"""

from __future__ import annotations

import logging
from typing import Iterator, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

DEFAULT_CAPACITY = 36_864  # 36 * 1024


class BattleDataset:
    """Fixed-capacity buffer of PPO steps from finished battles.

    Args:
        capacity: number of steps to collect before the buffer is "ready".
        device: device for every field except ``obs`` (which stays on CPU).
        overflow: what to do with steps of the battle that crosses the
            capacity boundary, and with any battles that arrive while the
            buffer is already full.
              "drop"  -- discard them (strictly on-policy; loses at most one
                         battle's worth of steps per round). Default.
              "carry" -- keep them and load them into the next round after
                         ``clear()`` (no data wasted, but those steps were
                         collected under the previous policy).
    """

    FIELDS = ("obs", "act", "logp", "val", "adv", "ret", "next_hp", "ep_ids")

    def __init__(
        self,
        capacity: int = DEFAULT_CAPACITY,
        device: str | torch.device = "cpu",
        overflow: str = "drop",
    ):
        if overflow not in ("drop", "carry"):
            raise ValueError("overflow must be 'drop' or 'carry'")
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.overflow = overflow

        self._buf: Optional[List[torch.Tensor]] = None  # lazily allocated
        self._n = 0
        self._ep_counter = 0
        self._carry: List[Tuple[torch.Tensor, ...]] = []
        self.n_dropped = 0  # running total of discarded steps (diagnostics)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._n

    @property
    def is_full(self) -> bool:
        return self._n >= self.capacity

    ready = is_full  # alias: `if ds.ready:`

    @property
    def n_pending(self) -> int:
        """Steps waiting in the carry list (only used with overflow='carry')."""
        return sum(int(c[1].shape[0]) for c in self._carry)

    # ------------------------------------------------------------------
    # Adding data
    # ------------------------------------------------------------------
    def add_steps(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        logp: torch.Tensor,
        val: torch.Tensor,
        adv: torch.Tensor,
        ret: torch.Tensor,
        next_hp: torch.Tensor,
        ep_ids: Optional[torch.Tensor] = None,
    ) -> bool:
        """Add the steps of one finished battle (or several concatenated
        finished episodes, if ``ep_ids`` distinguishes them).

        All tensors are indexed by step along dim 0 and must be in temporal
        order. If ``ep_ids`` is None the whole chunk is one episode.

        Returns True once the buffer holds ``capacity`` steps.
        """
        n = int(act.shape[0])
        if n == 0:
            return self.is_full
        for name, t in (("obs", obs), ("logp", logp), ("val", val),
                        ("adv", adv), ("ret", ret), ("next_hp", next_hp)):
            if int(t.shape[0]) != n:
                raise ValueError(f"{name} has {t.shape[0]} steps, expected {n}")

        # Unique, consecutive episode labels across the whole buffer.
        if ep_ids is None:
            ep_ids = torch.zeros(n, dtype=torch.long)
        if int(ep_ids.shape[0]) != n:
            raise ValueError(f"ep_ids has {ep_ids.shape[0]} steps, expected {n}")
        _, inv = torch.unique_consecutive(ep_ids.detach().cpu(), return_inverse=True)
        new_ids = inv.long() + self._ep_counter
        self._ep_counter += int(inv.max()) + 1

        chunk = (obs, act, logp, val, adv, ret, next_hp, new_ids)
        self._append(self._normalize(chunk))
        return self.is_full

    # Friendlier name for the same method.
    add_battle = add_steps

    def _normalize(self, chunk: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        """Detach and place each field where the buffer keeps it."""
        obs, act, logp, val, adv, ret, next_hp, ep_ids = chunk
        dev = self.device
        return (
            obs.detach().to("cpu"),
            act.detach().to(dev),
            logp.detach().to(dev, dtype=torch.float32),
            val.detach().to(dev, dtype=torch.float32),
            adv.detach().to(dev, dtype=torch.float32),
            ret.detach().to(dev, dtype=torch.float32),
            next_hp.detach().to(dev, dtype=torch.float32),
            ep_ids.detach().to(dev, dtype=torch.long),
        )

    def _allocate(self, chunk: Tuple[torch.Tensor, ...]) -> None:
        self._buf = [
            torch.empty((self.capacity, *t.shape[1:]), dtype=t.dtype, device=t.device)
            for t in chunk
        ]

    def _append(self, chunk: Tuple[torch.Tensor, ...]) -> None:
        """Write as much of `chunk` as fits; carry or drop the remainder."""
        if self._buf is None:
            self._allocate(chunk)

        n = int(chunk[1].shape[0])
        take = min(self.capacity - self._n, n)
        if take > 0:
            lo, hi = self._n, self._n + take
            for buf, t in zip(self._buf, chunk):
                buf[lo:hi] = t[:take]
            self._n = hi

        if take < n:
            if self.overflow == "carry":
                self._carry.append(tuple(t[take:] for t in chunk))
            else:
                self.n_dropped += n - take

    # ------------------------------------------------------------------
    # Reading data
    # ------------------------------------------------------------------
    def tensorize(self) -> Tuple[torch.Tensor, ...]:
        """The 8-tuple of filled tensors (views into the buffer, no copy)."""
        if self._buf is None:
            raise RuntimeError("BattleDataset is empty")
        return tuple(b[: self._n] for b in self._buf)

    def swap_out_tensor_cache(self) -> Tuple[torch.Tensor, ...]:
        """Return an independent copy of the data and reset the buffer."""
        data = tuple(t.clone() for t in self.tensorize())
        self.clear()
        return data

    def clear(self) -> None:
        """Empty the buffer. With overflow='carry', pending steps from the
        previous round are loaded first."""
        self._n = 0
        pending, self._carry = self._carry, []
        for chunk in pending:
            self._append(chunk)

    def _episode_bounds(self, ep_ids: torch.Tensor) -> List[Tuple[int, int]]:
        """(start, end) index pairs, one per contiguous episode."""
        _, counts = torch.unique_consecutive(ep_ids.cpu(), return_counts=True)
        ends = torch.cumsum(counts, 0).tolist()
        starts = [0] + ends[:-1]
        return list(zip(starts, ends))

    def iter_minibatches(
        self, mb_size: int, shuffle_episodes: bool = True
    ) -> Iterator[Tuple[torch.Tensor, ...]]:
        """Deal the buffer out as consecutive minibatches of ``mb_size`` steps.

        Whole episodes are shuffled (never individual steps) so each minibatch
        is a run of time-ordered steps, which is what the packed episodic
        attention mask expects. Each call reshuffles, so calling this once per
        PPO epoch gives a fresh ordering every epoch.

        Yields the same 8-tuple as ``tensorize()``, sliced to ``mb_size``.
        A trailing remainder smaller than ``mb_size`` is skipped (36,864
        divides evenly by 512, 1024, 2048, 4096, ...).
        """
        data = self.tensorize()
        n = self._n
        if n == 0:
            return
        if n % mb_size:
            logger.warning(
                "mb_size=%d does not divide %d steps; %d steps unused this pass.",
                mb_size, n, n % mb_size,
            )

        if shuffle_episodes:
            spans = self._episode_bounds(data[7])
            perm = torch.randperm(len(spans)).tolist()
            order = torch.cat(
                [torch.arange(*spans[i], dtype=torch.long) for i in perm]
            )
        else:
            order = torch.arange(n, dtype=torch.long)

        usable = (n // mb_size) * mb_size
        for start in range(0, usable, mb_size):
            idx = order[start : start + mb_size]
            yield tuple(d[idx.to(d.device)] for d in data)


# Backwards-compatible alias so existing imports/type hints keep working.
AsyncEpisodeDataset = BattleDataset
