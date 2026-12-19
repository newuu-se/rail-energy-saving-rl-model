"""Early stopping on the test reward (Tianshou's stop_fn)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class EarlyStopping:
    """Stop once the best test reward has not risen (by more than min_delta) for
    `patience` epochs, never before `min_epoch`.

    Tianshou calls test_fn just before each test trip (set `epoch` there) and stop_fn
    right after it, with the best test reward so far."""

    min_epoch: int
    patience: int
    min_delta: float = 0.0
    epoch: int = 0
    best: float = -np.inf
    best_epoch: int = 0
    reason: str = ""

    def __call__(self, best_reward: float) -> bool:
        if best_reward > self.best + self.min_delta:
            self.best, self.best_epoch = best_reward, self.epoch
        if self.epoch < self.min_epoch or self.epoch - self.best_epoch < self.patience:
            return False
        self.reason = (
            f"early stop after epoch {self.epoch}: the test reward has not risen above "
            f"{self.best:.1f} (epoch {self.best_epoch}) for {self.patience} epochs"
        )
        print(f"\n  → {self.reason}", flush=True)
        return True


def annealed_ent_coef(initial: float, epoch: int, anneal_end: int) -> float:
    """The entropy coefficient at an epoch: linear from `initial` to 0 at anneal_end."""
    return initial * max(0.0, 1.0 - epoch / anneal_end)
