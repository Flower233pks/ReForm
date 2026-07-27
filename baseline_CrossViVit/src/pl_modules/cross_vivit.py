import json
import os
import numpy as np
import pandas as pd
import torch
from torchmetrics import MeanMetric

from . import ContextMixerModule


class CrossViViT(ContextMixerModule):
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        metrics: dict,
        criterion: torch.nn.Module,
        **kwargs,
    ):
        super().__init__(model, optimizer, scheduler, metrics, criterion, kwargs=kwargs)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.test_step_preds = []
        self.test_step_trues = []
        self.test_step_mapes = []
        self.test_step_maes = []
        self.test_step_rmses = []
        self.test_step_timestamps = []

        stats_path = getattr(self.hparams, "stats_path", None)
        self.metrics_in_physical = bool(
            getattr(self.hparams, "metrics_in_physical", False)
        )

        if stats_path is not None:
            with open(stats_path, "r") as f:
                stats = json.load(f)
            
            load_section = stats.get("LOAD", {})

            if "OT" in load_section:
                load_stats = load_section["OT"]
            elif "TotalPower_kW" in load_section:
                load_stats = load_section["TotalPower_kW"]
            else:
                available_keys = list(load_section.keys())
                raise KeyError(f"Stats file '{stats_path}' LOAD section missing both 'OT' and 'TotalPower_kW'. Found: {available_keys}")

            load_mean = float(load_stats["mean"])
            load_std = float(load_stats["std"])
        else:
            load_mean = 0.0
            load_std = 1.0
        
        print(f"Load Mean: {load_mean}, Load Std: {load_std}")
        
        self.register_buffer("load_mean", torch.tensor(load_mean, dtype=torch.float32))
        self.register_buffer("load_std", torch.tensor(load_std, dtype=torch.float32))
        
        self.test_daily_mapes = [] 

    def forward(self, x_ctx, x_ts, time_coords, mask: bool):
        y_pred, _, _ = self.model(
            ctx=x_ctx,
            ts=x_ts,
            time_coords=time_coords,
            mask=mask,
        )
        return y_pred

    def training_step(self, train_batch, batch_idx):
        (
            x_ts,
            x_ctx,
            y_ts,
            y_prev_ts,
            time_coords,
            timestamps
        ) = self.prepare_batch(train_batch)

        y_hat = self(x_ctx, x_ts, time_coords, mask=True)
        
        if y_hat.shape[1] > y_ts.shape[1]:
            y_hat = y_hat[:, -y_ts.shape[1]:, :]

        loss = self.criterion(y_hat, y_ts)

        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, prog_bar=True)

        if self.metrics_in_physical:
            y_hat_metric = y_hat * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat
            y_ts_metric = y_ts
            y_prev_ts_metric = y_prev_ts

        for key in self.hparams.metrics.train:
            metric = getattr(self, f"train_{key}")
            if hasattr(metric, "needs_previous") and metric.needs_previous:
                metric(y_hat_metric, y_ts_metric, y_prev_ts_metric)
            else:
                metric(y_hat_metric, y_ts_metric)
            self.log(f"train/{key}", metric, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, val_batch, batch_idx):
        (x_ts, x_ctx, y_ts, y_prev_ts, time_coords, timestamps) = self.prepare_batch(val_batch)

        y_hat = self(x_ctx, x_ts, time_coords, mask=False)

        if y_hat.shape[1] > y_ts.shape[1]:
            y_hat = y_hat[:, -y_ts.shape[1]:, :]

        loss = self.criterion(y_hat, y_ts)

        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=True, prog_bar=True)

        if self.metrics_in_physical:
            y_hat_metric = y_hat * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat
            y_ts_metric = y_ts
            y_prev_ts_metric = y_prev_ts

        for key in self.hparams.metrics.val:
            metric = getattr(self, f"val_{key}")
            if hasattr(metric, "needs_previous") and metric.needs_previous:
                metric(y_hat_metric, y_ts_metric, y_prev_ts_metric)
            else:
                metric(y_hat_metric, y_ts_metric)
            self.log(f"val/{key}", metric, on_step=False, on_epoch=True, prog_bar=True)

        return {"predictions": y_hat, "ground_truth": y_ts}

    def on_test_epoch_start(self):
        self.test_step_preds = []
        self.test_step_trues = []
        self.test_step_mapes = []
        self.test_step_maes = []
        self.test_step_rmses = []
        self.test_step_timestamps = []

    def test_step(self, test_batch, batch_idx):
        (
            x_ts,
            x_ctx,
            y_ts,
            y_prev_ts,
            time_coords,
            timestamps,
        ) = self.prepare_batch(test_batch)

        y_hat = self(x_ctx, x_ts, time_coords, mask=False)

        if y_hat.shape[1] > y_ts.shape[1]:
            y_hat = y_hat[:, -y_ts.shape[1]:, :]

        loss = self.criterion(y_hat, y_ts)
        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=True, prog_bar=True)

        if self.metrics_in_physical:
            y_hat_metric = y_hat * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat
            y_ts_metric = y_ts
            y_prev_ts_metric = y_prev_ts

        for key in self.hparams.metrics.test:
            metric = getattr(self, f"test_{key}")
            if hasattr(metric, "needs_previous") and metric.needs_previous:
                metric(y_hat_metric, y_ts_metric, y_prev_ts_metric)
            else:
                metric(y_hat_metric, y_ts_metric)

            self.log(
                f"test/{key}",
                metric,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

        # ===== Always save outputs in physical scale =====
        real_pred = y_hat * self.load_std + self.load_mean
        real_true = y_ts * self.load_std + self.load_mean

        # Make sure shape is [B, T] for saving.
        # Original is usually [B, 96, 1].
        pred_save = real_pred
        true_save = real_true

        if pred_save.ndim == 3 and pred_save.shape[-1] == 1:
            pred_save = pred_save.squeeze(-1)

        if true_save.ndim == 3 and true_save.shape[-1] == 1:
            true_save = true_save.squeeze(-1)

        # ===== Daily metrics per sample =====
        epsilon = 1e-6
        err = pred_save - true_save
        abs_err = torch.abs(err)

        # shape: [B]
        batch_mae = torch.mean(abs_err, dim=1)
        batch_rmse = torch.sqrt(torch.mean(err ** 2, dim=1))
        batch_mape = torch.mean(abs_err / (torch.abs(true_save) + epsilon), dim=1)

        # ===== Save forecast target timestamp, not input timestamp =====
        if "forecast_timestamp" in test_batch:
            save_timestamps = test_batch["forecast_timestamp"]
        else:
            save_timestamps = timestamps

        self.test_step_preds.append(pred_save.detach())
        self.test_step_trues.append(true_save.detach())
        self.test_step_maes.append(batch_mae.detach())
        self.test_step_rmses.append(batch_rmse.detach())
        self.test_step_mapes.append(batch_mape.detach())
        self.test_step_timestamps.append(save_timestamps.detach())

        return {
            "predictions": pred_save.detach(),
            "ground_truth": true_save.detach(),
            "timestamps": save_timestamps.detach(),
            "mae": batch_mae.detach(),
            "rmse": batch_rmse.detach(),
            "mape": batch_mape.detach(),
        }

    def on_test_epoch_end(self):
        local_preds = torch.cat(self.test_step_preds, dim=0)
        local_trues = torch.cat(self.test_step_trues, dim=0)
        local_maes = torch.cat(self.test_step_maes, dim=0)
        local_rmses = torch.cat(self.test_step_rmses, dim=0)
        local_mapes = torch.cat(self.test_step_mapes, dim=0)
        local_timestamps = torch.cat(self.test_step_timestamps, dim=0)

        all_preds = self.all_gather(local_preds)
        all_trues = self.all_gather(local_trues)
        all_maes = self.all_gather(local_maes)
        all_rmses = self.all_gather(local_rmses)
        all_mapes = self.all_gather(local_mapes)
        all_timestamps = self.all_gather(local_timestamps)

        if self.trainer.is_global_zero:
            # DDP all_gather may add a rank dimension.
            # local_preds: [N, 96]
            # all_preds single GPU: [N, 96]
            # all_preds DDP: [world_size, N, 96]
            preds_np = all_preds.detach().cpu().numpy()
            trues_np = all_trues.detach().cpu().numpy()

            if preds_np.ndim == 3:
                # [R, N, T] -> [R*N, T]
                preds_np = preds_np.reshape(-1, preds_np.shape[-1])
                trues_np = trues_np.reshape(-1, trues_np.shape[-1])
            elif preds_np.ndim == 2:
                # [N, T]
                pass
            else:
                raise ValueError(f"Unexpected predictions shape: {preds_np.shape}")

            maes_np = all_maes.detach().cpu().reshape(-1).numpy()
            rmses_np = all_rmses.detach().cpu().reshape(-1).numpy()
            mapes_np = all_mapes.detach().cpu().reshape(-1).numpy()
            timestamps_np = all_timestamps.detach().cpu().reshape(-1).numpy()

            dates = pd.to_datetime(timestamps_np.astype("int64")).normalize()

            df_metrics = pd.DataFrame(
                {
                    "date": dates,
                    "mae": maes_np,
                    "rmse": rmses_np,
                    "mape": mapes_np,
                }
            )

            # Sort by forecast date.
            order = np.argsort(df_metrics["date"].values)
            df_metrics = df_metrics.iloc[order].reset_index(drop=True)
            preds_np = preds_np[order]
            trues_np = trues_np[order]

            # If DDP sampler produced duplicated dates, deduplicate by date.
            # For predictions/ground_truth, keep the first occurrence.
            if df_metrics["date"].duplicated().any():
                keep_mask = ~df_metrics["date"].duplicated(keep="first")
                preds_np = preds_np[keep_mask.values]
                trues_np = trues_np[keep_mask.values]

                df_metrics = (
                    df_metrics.groupby("date", as_index=False)
                    .agg(
                        {
                            "mae": "mean",
                            "rmse": "mean",
                            "mape": "mean",
                        }
                    )
                    .sort_values("date")
                    .reset_index(drop=True)
                )

            save_dir = self.trainer.log_dir or self.trainer.default_root_dir
            os.makedirs(save_dir, exist_ok=True)

            pred_path = os.path.join(save_dir, "predictions.npy")
            true_path = os.path.join(save_dir, "ground_truth.npy")
            dates_path = os.path.join(save_dir, "forecast_dates.csv")
            metrics_csv_path = os.path.join(save_dir, "test_daily_metrics.csv")
            mape_csv_path = os.path.join(save_dir, "test_daily_mape.csv")
            txt_path = os.path.join(save_dir, "test_score.txt")

            np.save(pred_path, preds_np)
            np.save(true_path, trues_np)

            df_dates = pd.DataFrame({"date": df_metrics["date"]})
            df_dates.to_csv(dates_path, index=False)

            df_metrics.to_csv(metrics_csv_path, index=False)

            # Backward-compatible old format.
            df_mape = df_metrics[["date", "mape"]].copy()
            df_mape.to_csv(mape_csv_path, index=False)

            overall_mae = float(np.mean(np.abs(preds_np - trues_np)))
            overall_rmse = float(np.sqrt(np.mean((preds_np - trues_np) ** 2)))
            overall_mape = float(
                np.mean(np.abs(preds_np - trues_np) / (np.abs(trues_np) + 1e-6))
            )

            with open(txt_path, "w") as f:
                f.write(f"Overall Test MAE: {overall_mae:.6f}\n")
                f.write(f"Overall Test RMSE: {overall_rmse:.6f}\n")
                f.write(f"Overall Test MAPE: {overall_mape:.6f}\n")
                f.write(f"Total Samples: {len(df_metrics)}\n")
                f.write(f"Date Range: {df_metrics['date'].min()} to {df_metrics['date'].max()}\n")
                f.write(f"Predictions shape: {preds_np.shape}\n")
                f.write(f"Ground truth shape: {trues_np.shape}\n")
                if self.trainer.checkpoint_callback:
                    f.write(
                        f"Best Model Path: "
                        f"{self.trainer.checkpoint_callback.best_model_path}\n"
                    )

            print(f"\n✅ [Rank 0] Predictions saved to: {pred_path}")
            print(f"✅ [Rank 0] Ground truth saved to: {true_path}")
            print(f"✅ [Rank 0] Forecast dates saved to: {dates_path}")
            print(f"✅ [Rank 0] Daily metrics saved to: {metrics_csv_path}")
            print(f"✅ [Rank 0] Daily MAPE saved to: {mape_csv_path}")
            print(f"✅ [Rank 0] Overall scores saved to: {txt_path}")
            print(f"✅ [Rank 0] Total days recorded: {len(df_metrics)}")
            print(
                f"✅ [Rank 0] Date range: "
                f"{df_metrics['date'].min()} -> {df_metrics['date'].max()}"
            )
            print(f"✅ [Rank 0] predictions shape: {preds_np.shape}")
            print(f"✅ [Rank 0] ground_truth shape: {trues_np.shape}\n")

        self.test_step_preds.clear()
        self.test_step_trues.clear()
        self.test_step_maes.clear()
        self.test_step_rmses.clear()
        self.test_step_mapes.clear()
        self.test_step_timestamps.clear()
