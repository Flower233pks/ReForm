# power/runner/LightGBMWeekToDayRunner.py

import os
import pickle
from typing import Dict, Optional

import torch

from power.runner.WeekToDayRunner import BaselineDailyErrorRunner


class LightGBMWeekToDayRunner(BaselineDailyErrorRunner):
    def __init__(self, cfg: Dict):
        super().__init__(cfg)

    def train(self, cfg=None):
        print("[LightGBMRunner] fit start", flush=True)
        if self.train_data_loader is None:
            print("[LightGBMRunner] init training", flush=True)
            self.init_training(cfg)

        if self.train_data_loader is None:
            raise RuntimeError(
                "self.train_data_loader is still None after init_training(cfg)."
            )

        print(
            f"[LightGBMRunner] train loader length: {len(self.train_data_loader)}",
            flush=True,
        )

        model = self.model.module if hasattr(self.model, "module") else self.model

        max_batches = None
        if cfg is not None:
            max_batches = cfg.TRAIN.get("FIT_MAX_BATCHES", None)

        model.fit_from_loader(
            self.train_data_loader,
            scaler=self.scaler,
            max_batches=max_batches,
        )


        self.model = model

        os.makedirs(self.ckpt_save_dir, exist_ok=True)
        save_path = os.path.join(self.ckpt_save_dir, "lightgbm_model.pkl")

        with open(save_path, "wb") as f:
            pickle.dump(self.model, f)

        print(f"[LightGBMRunner] saved to {save_path}", flush=True)
        print("[LightGBMRunner] test start", flush=True)

        return super().test(
            train_epoch=0,
            save_metrics=True,
            save_results=False,
        )

    @torch.no_grad()
    def test(
        self,
        train_epoch: Optional[int] = None,
        save_metrics: bool = False,
        save_results: bool = False,
    ):
        return super().test(
            train_epoch=train_epoch,
            save_metrics=save_metrics,
            save_results=save_results,
        )
