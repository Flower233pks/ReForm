import json
import os

import numpy as np
import pandas as pd
import torch
from torchmetrics import MeanMetric

from . import ContextMixerModule


class Pl3Modal(ContextMixerModule):
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        metrics: dict,
        criterion: torch.nn.Module,
        **kwargs,
    ):
        super().__init__(
            model,
            optimizer,
            scheduler,
            metrics,
            criterion,
            kwargs=kwargs,
        )

        self.out_dict = {}
        self.test_predictions = []
        self.test_ground_truth = []

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.test_step_mapes = []
        self.test_step_maes = []
        self.test_step_rmses = []
        self.test_step_input_timestamps = []
        self.test_step_forecast_timestamps = []

        stats_path = getattr(self.hparams, "stats_path", None)
        self.metrics_in_physical = bool(
            getattr(self.hparams, "metrics_in_physical", False)
        )

        if stats_path is not None:
            with open(stats_path, "r") as f:
                stats = json.load(f)

            load_section = stats.get("LOAD", {})
            if "TotalPower_kW" in load_section:
                load_stats = load_section["TotalPower_kW"]
            elif "OT" in load_section:
                load_stats = load_section["OT"]
            else:
                load_stats = {"mean": 0.0, "std": 1.0}
                print(
                    f"Warning: 'TotalPower_kW' or 'OT' not found in {stats_path}. "
                    f"Using default mean/std."
                )

            load_mean = float(load_stats["mean"])
            load_std = float(load_stats["std"])
        else:
            load_mean = 0.0
            load_std = 1.0

        self.register_buffer(
            "load_mean",
            torch.tensor(load_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "load_std",
            torch.tensor(load_std, dtype=torch.float32),
        )

    def prepare_batch(self, batch, use_target=True):
        x_ts = batch["ts_input"].float()
        x_ctx = batch["stl_input"].float()
        time_coords = batch["ts_time"].float()
        x_ec = batch["ec_input"].float()

        input_timestamps = batch.get("timestamp", None)
        forecast_timestamps = batch.get("forecast_timestamp", None)

        if use_target:
            y_ts = batch["ts_target"].float()
            y_previous_ts = torch.randn_like(x_ts).float()
            return (
                x_ts,
                x_ctx,
                y_ts,
                y_previous_ts,
                time_coords,
                x_ec,
                input_timestamps,
                forecast_timestamps,
            )

        return (
            x_ts,
            x_ctx,
            time_coords,
            x_ec,
            input_timestamps,
            forecast_timestamps,
        )

    def forward(self, batch, mask=True):
        (
            x_ts,
            x_ctx,
            y_ts,
            y_prev_ts,
            time_coords,
            x_ec,
            input_timestamps,
            forecast_timestamps,
        ) = self.prepare_batch(batch)

        out = self.model(
            x_ctx,
            x_ts,
            time_coords,
            x_ec,
            mask,
        )

        return out, y_ts, y_prev_ts, x_ts

    def training_step(self, train_batch, batch_idx):
        model_output, y_ts, y_prev_ts, x_ts = self(train_batch, mask=True)

        if isinstance(model_output, tuple):
            y_hat_raw, vq_loss = model_output
        else:
            y_hat_raw = model_output
            vq_loss = 0.0

        if y_hat_raw.ndim == 4:
            y_hat_norm = y_hat_raw.mean(dim=2)
        else:
            y_hat_norm = y_hat_raw

        if y_ts.ndim == 4:
            y_ts = y_ts.squeeze(-1)

        pred_len = y_ts.shape[1]
        y_hat_norm = y_hat_norm[:, -pred_len:].reshape_as(y_ts)

        loss = self.criterion(y_hat_norm, y_ts) + vq_loss

        self.train_loss(loss)
        self.log(
            "train/loss",
            self.train_loss,
            on_step=True,
            prog_bar=True,
        )

        if self.metrics_in_physical:
            y_hat_metric = y_hat_norm * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat_norm
            y_ts_metric = y_ts
            y_prev_ts_metric = y_prev_ts

        for key in self.hparams.metrics.train:
            metric = getattr(self, f"train_{key}")
            if hasattr(metric, "needs_previous") and metric.needs_previous:
                metric(y_hat_metric, y_ts_metric, y_prev_ts_metric)
            else:
                metric(y_hat_metric, y_ts_metric)

            self.log(
                f"train/{key}",
                metric,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

        return loss

    def validation_step(self, val_batch, batch_idx):
        model_output, y_ts, y_prev_ts, x_ts = self(val_batch, mask=False)

        if isinstance(model_output, tuple):
            y_hat_raw = model_output[0]
        else:
            y_hat_raw = model_output

        if y_hat_raw.ndim == 4:
            y_hat_norm = y_hat_raw.mean(dim=2)
        else:
            y_hat_norm = y_hat_raw

        if y_ts.ndim == 4:
            y_ts = y_ts.squeeze(-1)

        pred_len = y_ts.shape[1]
        y_hat_norm = y_hat_norm[:, -pred_len:].reshape_as(y_ts)

        loss = self.criterion(y_hat_norm, y_ts)

        self.val_loss(loss)
        self.log(
            "val/loss",
            self.val_loss,
            on_step=True,
            prog_bar=True,
        )

        if self.metrics_in_physical:
            y_hat_metric = y_hat_norm * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat_norm
            y_ts_metric = y_ts
            y_prev_ts_metric = y_prev_ts

        for key in self.hparams.metrics.val:
            metric = getattr(self, f"val_{key}")
            if hasattr(metric, "needs_previous") and metric.needs_previous:
                metric(
                    y_hat_metric.clone(),
                    y_ts_metric.clone(),
                    y_prev_ts_metric.clone(),
                )
            else:
                metric(
                    y_hat_metric.clone(),
                    y_ts_metric.clone(),
                )

            self.log(
                f"val/{key}",
                metric,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

        return {
            "predictions": y_hat_metric.detach(),
            "ground_truth": y_ts_metric.detach(),
        }

    def on_test_epoch_start(self):
        self.out_dict = {}

        self.test_step_mapes = []
        self.test_step_maes = []
        self.test_step_rmses = []
        self.test_step_input_timestamps = []
        self.test_step_forecast_timestamps = []

        self.test_predictions = []
        self.test_ground_truth = []

        self.test_ground_truth = []

    def test_step(self, test_batch, batch_idx):
        (
            x_ts,
            x_ctx,
            y_ts,
            y_prev_ts,
            time_coords,
            x_ec,
            input_timestamps,
            forecast_timestamps,
        ) = self.prepare_batch(test_batch)

        model_output = self.model(
            x_ctx,
            x_ts,
            time_coords,
            x_ec,
            mask=False,
        )

        if isinstance(model_output, tuple):
            y_hat_raw = model_output[0]
        else:
            y_hat_raw = model_output

        if y_hat_raw.ndim == 4:
            y_hat_norm = y_hat_raw.mean(dim=2)
        else:
            y_hat_norm = y_hat_raw

        if y_ts.ndim == 3 and y_ts.shape[-1] == 1:
            y_ts = y_ts.squeeze(-1)
        elif y_ts.ndim == 4 and y_ts.shape[-1] == 1:
            y_ts = y_ts.squeeze(-1)

        pred_len = y_ts.shape[1]
        y_hat_norm = y_hat_norm[:, -pred_len:].reshape_as(y_ts)

        loss = self.criterion(y_hat_norm, y_ts)

        self.test_loss(loss)
        self.log(
            "test/loss",
            self.test_loss,
            on_step=True,
            prog_bar=True,
        )

        if self.metrics_in_physical:
            y_hat_metric = y_hat_norm * self.load_std + self.load_mean
            y_ts_metric = y_ts * self.load_std + self.load_mean
            y_prev_ts_metric = y_prev_ts * self.load_std + self.load_mean
        else:
            y_hat_metric = y_hat_norm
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
        pred_save = y_hat_norm * self.load_std + self.load_mean
        true_save = y_ts * self.load_std + self.load_mean

        if pred_save.ndim == 3 and pred_save.shape[-1] == 1:
            pred_save = pred_save.squeeze(-1)

        if true_save.ndim == 3 and true_save.shape[-1] == 1:
            true_save = true_save.squeeze(-1)

        # 确保保存 shape 是 [B, T]
        if pred_save.ndim != 2:
            pred_save = pred_save.reshape(pred_save.shape[0], -1)

        if true_save.ndim != 2:
            true_save = true_save.reshape(true_save.shape[0], -1)

        # ===== Daily metrics per sample =====
        epsilon = 1e-6
        err = pred_save - true_save
        abs_err = torch.abs(err)

        batch_mae = torch.mean(abs_err, dim=1)
        batch_rmse = torch.sqrt(torch.mean(err ** 2, dim=1))
        batch_mape = torch.mean(
            abs_err / torch.clamp(torch.abs(true_save), min=epsilon),
            dim=1,
        )

        if forecast_timestamps is not None:
            save_timestamps = forecast_timestamps
        elif input_timestamps is not None:
            save_timestamps = input_timestamps + torch.tensor(
                self.seq_len * 15 * 60 * 1_000_000_000,
                dtype=torch.int64,
                device=input_timestamps.device,
            )
        else:
            save_timestamps = torch.arange(
                pred_save.shape[0],
                dtype=torch.int64,
                device=pred_save.device,
            )

        self.test_predictions.append(pred_save.detach())
        self.test_ground_truth.append(true_save.detach())
        self.test_step_maes.append(batch_mae.detach())
        self.test_step_rmses.append(batch_rmse.detach())
        self.test_step_mapes.append(batch_mape.detach())
        self.test_step_forecast_timestamps.append(save_timestamps.detach())

        return {
            "predictions": pred_save.detach(),
            "ground_truth": true_save.detach(),
            "timestamps": save_timestamps.detach(),
            "mae": batch_mae.detach(),
            "rmse": batch_rmse.detach(),
            "mape": batch_mape.detach(),
        }

    def _gather_1d_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor.detach().cpu()

        gathered = self.all_gather(tensor)

        if isinstance(gathered, (list, tuple)):
            gathered = torch.cat(
                [x.reshape(-1).detach().cpu() for x in gathered],
                dim=0,
            )
        else:
            gathered = gathered.reshape(-1).detach().cpu()

        return gathered

    def _save_numpy_outputs(self, save_dir: str):
        if len(self.test_predictions) > 0:
            pred_np = np.concatenate(self.test_predictions, axis=0)
        else:
            pred_np = np.empty((0,), dtype=np.float32)

        if len(self.test_ground_truth) > 0:
            true_np = np.concatenate(self.test_ground_truth, axis=0)
        else:
            true_np = np.empty((0,), dtype=np.float32)

        pred_path = os.path.join(save_dir, "predictions.npy")
        true_path = os.path.join(save_dir, "ground_truth.npy")

        np.save(pred_path, pred_np)
        np.save(true_path, true_np)

        return pred_np, true_np, pred_path, true_path

    def on_test_epoch_end(self):
        if len(self.test_predictions) == 0:
            local_preds = torch.empty((0, 0), device=self.device)
            local_trues = torch.empty((0, 0), device=self.device)
        else:
            local_preds = torch.cat(self.test_predictions, dim=0)
            local_trues = torch.cat(self.test_ground_truth, dim=0)

        if len(self.test_step_maes) == 0:
            local_maes = torch.empty((0,), device=self.device)
        else:
            local_maes = torch.cat(self.test_step_maes, dim=0)

        if len(self.test_step_rmses) == 0:
            local_rmses = torch.empty((0,), device=self.device)
        else:
            local_rmses = torch.cat(self.test_step_rmses, dim=0)

        if len(self.test_step_mapes) == 0:
            local_mapes = torch.empty((0,), device=self.device)
        else:
            local_mapes = torch.cat(self.test_step_mapes, dim=0)

        if len(self.test_step_forecast_timestamps) == 0:
            local_timestamps = torch.empty(
                (0,),
                dtype=torch.int64,
                device=self.device,
            )
        else:
            local_timestamps = torch.cat(
                self.test_step_forecast_timestamps,
                dim=0,
            )

        all_preds = self.all_gather(local_preds)
        all_trues = self.all_gather(local_trues)
        all_maes = self.all_gather(local_maes)
        all_rmses = self.all_gather(local_rmses)
        all_mapes = self.all_gather(local_mapes)
        all_timestamps = self.all_gather(local_timestamps)

        if self.trainer.is_global_zero:
            preds_np = all_preds.detach().cpu().numpy()
            trues_np = all_trues.detach().cpu().numpy()

            # DDP: [R, N, T] -> [R*N, T]
            # Single GPU: [N, T]
            if preds_np.ndim == 3:
                preds_np = preds_np.reshape(-1, preds_np.shape[-1])
                trues_np = trues_np.reshape(-1, trues_np.shape[-1])
            elif preds_np.ndim == 2:
                pass
            else:
                raise ValueError(f"Unexpected predictions shape: {preds_np.shape}")

            maes_np = all_maes.detach().cpu().reshape(-1).numpy()
            rmses_np = all_rmses.detach().cpu().reshape(-1).numpy()
            mapes_np = all_mapes.detach().cpu().reshape(-1).numpy()
            timestamps_np = all_timestamps.detach().cpu().reshape(-1).numpy()

            n = min(
                len(preds_np),
                len(trues_np),
                len(maes_np),
                len(rmses_np),
                len(mapes_np),
                len(timestamps_np),
            )

            preds_np = preds_np[:n]
            trues_np = trues_np[:n]
            maes_np = maes_np[:n]
            rmses_np = rmses_np[:n]
            mapes_np = mapes_np[:n]
            timestamps_np = timestamps_np[:n]

            dates = pd.to_datetime(timestamps_np.astype("int64")).normalize()

            df_metrics = pd.DataFrame(
                {
                    "date": dates,
                    "mae": maes_np,
                    "rmse": rmses_np,
                    "mape": mapes_np,
                }
            )

            order = np.argsort(df_metrics["date"].values)
            df_metrics = df_metrics.iloc[order].reset_index(drop=True)
            preds_np = preds_np[order]
            trues_np = trues_np[order]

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

            df_mape = df_metrics[["date", "mape"]].copy()
            df_mape["mape"] = df_mape["mape"] * 100.0
            df_mape.to_csv(mape_csv_path, index=False)

            overall_mae = float(np.mean(np.abs(preds_np - trues_np)))
            overall_rmse = float(np.sqrt(np.mean((preds_np - trues_np) ** 2)))
            overall_mape = float(
                np.mean(
                    np.abs(preds_np - trues_np)
                    / (np.abs(trues_np) + 1e-6)
                )
            )

            with open(txt_path, "w") as f:
                f.write(f"Overall Test MAE: {overall_mae:.6f}\n")
                f.write(f"Overall Test RMSE: {overall_rmse:.6f}\n")
                f.write(f"Overall Test MAPE: {overall_mape:.6f}\n")
                f.write(f"Total Samples: {len(df_metrics)}\n")
                f.write(
                    f"Date Range: "
                    f"{df_metrics['date'].min()} to {df_metrics['date'].max()}\n"
                )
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

            self.out_dict = {
                "predictions": [preds_np],
                "ground_truth": [trues_np],
            }

        self.test_predictions.clear()
        self.test_ground_truth.clear()
        self.test_step_maes.clear()
        self.test_step_rmses.clear()
        self.test_step_mapes.clear()
        self.test_step_input_timestamps.clear()
        self.test_step_forecast_timestamps.clear()
