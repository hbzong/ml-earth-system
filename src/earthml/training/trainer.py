"""Generic training loop with checkpointing and logging.

The loss is supplied as a *step function* ``step_fn(model, batch) -> loss``,
so the same loop serves one-step and multi-step (rollout) training. Batches are
moved to the device before ``step_fn`` is called.
"""

from __future__ import annotations

import csv
import logging
import math
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

StepFn = Callable[[nn.Module, Any], torch.Tensor]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """``"auto"`` picks CUDA, then Apple MPS, then CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in tuples/lists/dicts to ``device``."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(b, device) for b in batch)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch


@dataclass
class TrainerConfig:
    """Training hyper-parameters.

    Attributes:
        checkpoint_dir: Where ``last.pt``, ``best.pt`` and ``metrics.csv`` go.
        epochs: Number of passes over the training loader.
        lr: Peak learning rate (AdamW).
        weight_decay: AdamW weight decay.
        grad_clip: Max global grad norm; ``None`` disables clipping.
        scheduler: ``"cosine"`` (per-step cosine decay) or ``None``.
        log_every: Log training loss every N steps.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``.
    """

    checkpoint_dir: Path
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    scheduler: str | None = "cosine"
    log_every: int = 50
    device: str = "auto"


class Trainer:
    """Minimal epoch-based trainer.

    Args:
        model: Network to train.
        step_fn: ``step_fn(model, batch) -> scalar loss``.
        train_loader: Training batches.
        val_loader: Validation batches (loss computed under ``torch.no_grad``).
        config: Hyper-parameters.
        extra_state: Saved into every checkpoint (e.g. config, model kwargs,
            normalization stats) so the model can be rebuilt for inference.
    """

    def __init__(
        self,
        model: nn.Module,
        step_fn: StepFn,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        config: TrainerConfig,
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = config
        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        self.step_fn = step_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.extra_state = extra_state or {}
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        total_steps = max(1, config.epochs * len(train_loader))
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        if config.scheduler == "cosine":
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / total_steps, 1)))
            )
        self.epoch = 0
        self.global_step = 0
        self.best_val = math.inf
        self.cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # -- loop ---------------------------------------------------------------

    def fit(self, resume: bool = False) -> list[dict[str, float]]:
        """Train for the configured epochs; returns per-epoch metrics."""
        if resume and (self.cfg.checkpoint_dir / "last.pt").exists():
            self.load_checkpoint(self.cfg.checkpoint_dir / "last.pt")
        logger.info(
            "Training on %s: %d params, %d epochs",
            self.device,
            sum(p.numel() for p in self.model.parameters()),
            self.cfg.epochs,
        )
        history = []
        while self.epoch < self.cfg.epochs:
            t0 = time.perf_counter()
            train_loss = self.train_epoch()
            val_loss = self.evaluate(self.val_loader) if self.val_loader is not None else math.nan
            self.epoch += 1
            row = {
                "epoch": self.epoch,
                "step": self.global_step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": self.optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - t0,
            }
            history.append(row)
            self._log_row(row)
            logger.info(
                "epoch %d  train %.5f  val %.5f  (%.0fs)",
                self.epoch,
                train_loss,
                val_loss,
                row["seconds"],
            )
            self.save_checkpoint("last.pt")
            if val_loss < self.best_val:
                self.best_val = val_loss
                self.save_checkpoint("best.pt")
        return history

    def train_epoch(self) -> float:
        self.model.train()
        total, n = 0.0, 0
        for batch in self.train_loader:
            batch = to_device(batch, self.device)
            loss = self.step_fn(self.model, batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.cfg.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.global_step += 1
            total += loss.item()
            n += 1
            if self.global_step % self.cfg.log_every == 0:
                logger.info("step %d  loss %.5f", self.global_step, loss.item())
        return total / max(n, 1)

    @torch.no_grad()
    def evaluate(self, loader: Iterable[Any]) -> float:
        self.model.eval()
        total, n = 0.0, 0
        for batch in loader:
            total += self.step_fn(self.model, to_device(batch, self.device)).item()
            n += 1
        return total / max(n, 1)

    # -- checkpoints --------------------------------------------------------

    def save_checkpoint(self, name: str) -> Path:
        path = self.cfg.checkpoint_dir / name
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_val": self.best_val,
            "extra": self.extra_state,
        }
        torch.save(state, path)
        return path

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        self.epoch = state["epoch"]
        self.global_step = state["global_step"]
        self.best_val = state["best_val"]
        logger.info("Resumed from %s at epoch %d", path, self.epoch)

    def _log_row(self, row: dict[str, float]) -> None:
        path = self.cfg.checkpoint_dir / "metrics.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
