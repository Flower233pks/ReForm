import pyrootutils
import os
import sys
import torch

_original_load = torch.load

def _unsafe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = _unsafe_load

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)
from typing import List, Optional, Tuple
from pathlib import Path

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig
from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
from pytorch_lightning.loggers import LightningLoggerBase

from src import utils

log = utils.get_pylogger(__name__)


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[dict, dict]:
    """
    Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.
    This method is wrapped in optional @task_wrapper decorator which applies extra utilities
    before and after the call.
    Args:
        cfg (DictConfig): Configuration composed by Hydra.
    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.pl_module._target_}>")
    pl_module: LightningModule = hydra.utils.instantiate(cfg.pl_module)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[LightningLoggerBase] = utils.instantiate_loggers(cfg.get("logger"))
    
    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer, callbacks=callbacks, logger=logger
    )

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": pl_module,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        ckpt_path = cfg.get("ckpt_path")
        if ckpt_path is None and cfg.resume is True:
            ckpt_path_ = Path(cfg.paths.output_dir) / "checkpoints" / "last.ckpt"
            if ckpt_path_.exists():
                ckpt_path = ckpt_path_
                print("resuming from", ckpt_path)

        trainer.fit(model=pl_module, datamodule=datamodule, ckpt_path=ckpt_path)

        best_ckpt_path = trainer.checkpoint_callback.best_model_path
        log.info(f"Best model ckpt at {best_ckpt_path}")
    else:
        best_ckpt_path = None

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")

        ckpt_path = best_ckpt_path

        if (not ckpt_path) and cfg.get("ckpt_path") is not None:
            ckpt_path = cfg.ckpt_path

        if ckpt_path is not None:
            ckpt_path = str(ckpt_path)

        if not ckpt_path:
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        else:
            log.info(f"Testing with checkpoint: {ckpt_path}")

        trainer.test(
            model=pl_module,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
        )

        log.info(f"Checkpoint path used for testing: {ckpt_path}")


    test_metrics = trainer.callback_metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.2", config_path=root / "configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:

    metric_dict, _ = train(cfg)

    metric_value = utils.get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    return metric_value


if __name__ == "__main__":
    main()
