# SPDX-License-Identifier: Apache-2.0
"""PyTorch Lightning, unmodified, fitting a small classifier on a reFLOP device. Lightning has no reFLOP
accelerator, so the census registers a minimal one (it only names the device); the fit loop, logging, progress bar,
gradient clipping and precision plugins are Lightning's own code. A Callback counts optimizer steps."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import mlp

STEPS = 40
WARMUP = 4


def _run(log_kw: dict, trainer_kw: dict, epoch_metric=False):
    def run(dev, tr):
        import lightning as L
        from lightning.pytorch.accelerators import Accelerator
        from lightning.pytorch.strategies import SingleDeviceStrategy

        class ReflopAccelerator(Accelerator):
            def setup_device(self, device):
                pass

            def teardown(self):
                pass

            @staticmethod
            def parse_devices(devices):
                return devices

            @staticmethod
            def get_parallel_devices(devices):
                return [dev]

            @staticmethod
            def auto_device_count():
                return 1

            @staticmethod
            def is_available():
                return True

            def get_device_stats(self, device):
                return {}

            @classmethod
            def name(cls):
                return "reflop"

        class Model(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.net = mlp(None)

            def training_step(self, batch, i):
                x, y = batch
                out = self.net(x)
                loss = F.cross_entropy(out, y)
                self.log("train_loss", loss, **log_kw)
                if epoch_metric:
                    self.log("train_acc", (out.argmax(1) == y).float().mean(), on_step=False, on_epoch=True)
                return loss

            def configure_optimizers(self):
                return torch.optim.AdamW(self.parameters(), lr=1e-3)

        class Count(L.Callback):
            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                if trainer.global_step == WARMUP:
                    import reflop
                    reflop.synchronize()
                    tr.begin()
                elif trainer.global_step > WARMUP:
                    tr.tick()
                    if trainer.global_step == STEPS + WARMUP:
                        tr.stop()

        g = torch.Generator().manual_seed(0)
        n = 32 * (STEPS + WARMUP + 2)
        dl = DataLoader(TensorDataset(torch.randn(n, 64, generator=g), torch.randint(0, 10, (n,), generator=g)),
                        batch_size=32)
        acc = ReflopAccelerator()
        kw = dict(max_steps=STEPS + WARMUP, logger=False, enable_checkpointing=False, enable_model_summary=False,
                  callbacks=[Count()], strategy=SingleDeviceStrategy(device=dev, accelerator=acc),
                  devices=1, num_sanity_val_steps=0)
        kw.update(trainer_kw)
        if kw.pop("csv_logger", False):
            import tempfile

            from lightning.pytorch.loggers import CSVLogger
            kw["logger"] = CSVLogger(tempfile.mkdtemp(prefix="reflop-census-"))
        L.Trainer(**kw).fit(Model(), dl)
        return "step"
    return run


VARIANTS = {
    "trainer_defaults": _run({}, {"enable_progress_bar": True, "csv_logger": True}),
    "log_defaults": _run({}, {"enable_progress_bar": False}),
    "log_prog_bar": _run({"prog_bar": True}, {"enable_progress_bar": True}),
    "csv_logger_every_10": _run({}, {"enable_progress_bar": False, "log_every_n_steps": 10, "csv_logger": True}),
    "csv_logger_every_50": _run({}, {"enable_progress_bar": False, "log_every_n_steps": 50, "csv_logger": True}),
    "clip_norm": _run({}, {"enable_progress_bar": False, "gradient_clip_val": 1.0}),
    "epoch_metric": _run({}, {"enable_progress_bar": False}, epoch_metric=True),
}
VARIANTS["trainer_defaults"].__doc__ = ("Trainer defaults: progress bar on, a logger (CSV), log_every_n_steps=50, "
                                        "self.log('train_loss', loss)")
VARIANTS["log_defaults"].__doc__ = "self.log('train_loss', loss), no progress bar, no logger"
VARIANTS["log_prog_bar"].__doc__ = "self.log(..., prog_bar=True) with the default progress bar on"
VARIANTS["csv_logger_every_10"].__doc__ = "self.log to a CSVLogger, log_every_n_steps=10"
VARIANTS["csv_logger_every_50"].__doc__ = "self.log to a CSVLogger, log_every_n_steps=50 (the default)"
VARIANTS["clip_norm"].__doc__ = "gradient_clip_val=1.0"
VARIANTS["epoch_metric"].__doc__ = "an extra on_epoch=True accuracy metric"
