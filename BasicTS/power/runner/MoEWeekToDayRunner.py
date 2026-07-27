import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from tqdm import tqdm

from basicts.runners import SimpleTimeSeriesForecastingRunner


# =========================================================================
# Calendar regime mapping for RDFD
# =========================================================================
REGIME_ID_TO_NAME = {
    0: "Reg",      # Tue-Fri regular workdays
    1: "Sat",      # Saturday
    2: "Sun",      # Sunday
    3: "Mon",      # Monday
    4: "HolIn",    # Holiday interior / holiday window
    5: "HolStart",   # Start-holiday
    6: "HolPost",  # Post-holiday
}

NON_REGIME_IDS = [1, 2, 3, 4, 5, 6]


def _dist_info():
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()

    return 0, 1


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _model_param_checksum(model: nn.Module) -> float:
    model_ref = _unwrap_model(model)

    s = 0.0

    with torch.no_grad():
        for _, p in model_ref.named_parameters():
            s += p.detach().float().abs().sum().item()

    return s

class OldELCRunner(SimpleTimeSeriesForecastingRunner):
    def __init__(self, cfg: Dict):
        super().__init__(cfg)

        eval_cfg = cfg.get("EVAL", {}) or {}

        # -----------------------------------------------------------------
        # Daily error saving config
        # -----------------------------------------------------------------
        self.save_daily_splits: List[str] = eval_cfg.get(
            "SAVE_DAILY_SPLITS",
            ["val", "test"],
        )

        self.val_keep_strategy: str = eval_cfg.get(
            "VAL_KEEP_STRATEGY",
            "last",
        )

        self.write_separate_test: bool = eval_cfg.get(
            "WRITE_TEST_ONLY_FILE",
            True,
        )

        self.daily_output_dir = eval_cfg.get(
            "OUTPUT_DIR",
            os.path.join(self.ckpt_save_dir, "daily_errors"),
        )

        if self.daily_output_dir is None:
            self.daily_output_dir = os.path.join(
                self.ckpt_save_dir,
                "daily_errors",
            )

        os.makedirs(self.daily_output_dir, exist_ok=True)

        self._daily_buffer: List[Dict] = []
        self._mape_eps = 1e-8
        self._grad_status_logged = False

        # -----------------------------------------------------------------
        # RDFD / regime-wise evaluation config
        # -----------------------------------------------------------------
        self.calendar_path: str = eval_cfg.get(
            "CALENDAR_PATH",
            "/workspace/kspeng/ReForm/data/calendar_america_2016_2018.csv",
        )

        self.enable_rdfd_metrics: bool = eval_cfg.get(
            "ENABLE_RDFD_METRICS",
            True,
        )

        self.rdi_reference_group: int = int(
            eval_cfg.get(
                "RDI_REFERENCE_GROUP",
                0,
            )
        )

        self.rdi_metric: str = eval_cfg.get(
            "RDI_METRIC",
            "MAPE",
        )

        self.write_rdfd_files: bool = eval_cfg.get(
            "WRITE_RDFD_FILES",
            True,
        )

        self.save_test_dates_order: bool = eval_cfg.get(
            "SAVE_TEST_DATES_ORDER",
            True,
        )

    # -----------------------------------------------------------------
    # Debug helpers
    # -----------------------------------------------------------------
    def _count_numel(self, params):
        return int(sum(p.numel() for p in params))

    def _log_parameter_status(
        self,
        model: nn.Module,
        title: str = "Parameter Status",
        max_print: int = 200,
    ):
        model_ref = _unwrap_model(model)

        trainable, frozen = [], []

        for name, p in model_ref.named_parameters():
            item = {
                "name": name,
                "shape": tuple(p.shape),
                "numel": p.numel(),
            }

            if p.requires_grad:
                trainable.append(item)
            else:
                frozen.append(item)

        trainable_numel = sum(x["numel"] for x in trainable)
        frozen_numel = sum(x["numel"] for x in frozen)
        total_numel = trainable_numel + frozen_numel

        self.logger.info(f"========== {title} ==========")
        self.logger.info(
            f"Trainable tensors: {len(trainable)}, params: {trainable_numel:,}"
        )
        self.logger.info(
            f"Frozen tensors:    {len(frozen)}, params: {frozen_numel:,}"
        )
        self.logger.info(
            f"Total params:      {total_numel:,}"
        )

        if total_numel > 0:
            self.logger.info(
                f"Trainable ratio:   {100.0 * trainable_numel / total_numel:.4f}%"
            )

        self.logger.info("------ Trainable Parameter Names ------")

        for item in trainable[:max_print]:
            self.logger.info(
                f"[T] {item['name']:<80} "
                f"shape={item['shape']} numel={item['numel']}"
            )

        if len(trainable) > max_print:
            self.logger.info(
                f"... ({len(trainable) - max_print} more trainable tensors omitted)"
            )

        self.logger.info("------ Frozen Parameter Names ------")

        for item in frozen[:max_print]:
            self.logger.info(
                f"[F] {item['name']:<80} "
                f"shape={item['shape']} numel={item['numel']}"
            )

        if len(frozen) > max_print:
            self.logger.info(
                f"... ({len(frozen) - max_print} more frozen tensors omitted)"
            )

    def _log_optimizer_param_groups(self):
        if not hasattr(self, "optim") or self.optim is None:
            self.logger.info("Optimizer not initialized yet.")
            return

        self.logger.info("========== Optimizer Param Groups ==========")

        total = 0

        for i, group in enumerate(self.optim.param_groups):
            lr = group.get("lr", None)
            wd = group.get("weight_decay", None)
            params = group["params"]
            num_tensors = len(params)
            numel = sum(p.numel() for p in params)
            total += numel

            self.logger.info(
                f"[Group {i}] lr={lr}, weight_decay={wd}, "
                f"tensors={num_tensors}, params={numel:,}"
            )

        self.logger.info(f"Optimizer total params: {total:,}")

    def _log_grad_status_once(self, model: nn.Module):
        if self._grad_status_logged:
            return

        self._grad_status_logged = True

        model_ref = _unwrap_model(model)

        self.logger.info("========== First-Iter Gradient Status ==========")

        for name, p in model_ref.named_parameters():
            if p.requires_grad:
                grad_flag = p.grad is not None
                grad_norm = p.grad.norm().item() if p.grad is not None else None

                self.logger.info(
                    f"[GRAD] {name:<80} "
                    f"grad_exists={grad_flag} grad_norm={grad_norm}"
                )

    # -----------------------------------------------------------------
    # CKPT / freeze hooks
    # -----------------------------------------------------------------
    def _load_checkpoint_to_model(
        self,
        model: nn.Module,
        ckpt_path: str,
        strict: bool = False,
    ):
        if ckpt_path is None or not os.path.exists(ckpt_path):
            self.logger.warning(f"Checkpoint not found: {ckpt_path}")
            return [], []

        self.logger.info(f"🔄 Loading checkpoint: {ckpt_path}")

        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
        )

        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get(
                "state_dict",
                checkpoint,
            ),
        )

        clean_state_dict = {}

        for k, v in state_dict.items():
            new_key = k[7:] if k.startswith("module.") else k
            clean_state_dict[new_key] = v

        model_ref = _unwrap_model(model)

        missing_keys, unexpected_keys = model_ref.load_state_dict(
            clean_state_dict,
            strict=strict,
        )

        self.logger.info("✅ Checkpoint loaded.")
        self.logger.warning(f"⚠️ Missing keys: {missing_keys}")

        if unexpected_keys:
            self.logger.warning(f"⚠️ Unexpected keys: {unexpected_keys}")

        return missing_keys, unexpected_keys

    def _apply_freeze_policy(self, model: nn.Module):
        return

    # -----------------------------------------------------------------
    # Data helpers
    # -----------------------------------------------------------------
    def _date_field_to_pydate_list(self, date_field):
        if date_field is None:
            return []

        if isinstance(date_field, torch.Tensor):
            arr = date_field.detach().cpu().numpy()
        elif isinstance(date_field, np.ndarray):
            arr = date_field
        elif isinstance(date_field, (list, tuple)):
            arr = np.array(date_field)
        else:
            arr = np.array([date_field])

        if np.issubdtype(arr.dtype, np.integer):
            try:
                dt_index = pd.to_datetime(
                    arr.astype("int64"),
                    unit="ns",
                )
                return [d.date() for d in dt_index]
            except Exception:
                return [
                    pd.to_datetime(int(x), unit="ns").date()
                    for x in arr
                ]

        if np.issubdtype(arr.dtype, np.datetime64):
            dt_index = pd.to_datetime(arr)
            return [d.date() for d in dt_index]

        return [
            pd.to_datetime(x).date()
            for x in arr
        ]

    def _compute_sample_mae_mape(
        self,
        pred: np.ndarray,
        true: np.ndarray,
    ):
        diff = np.abs(pred - true)

        mae = float(np.mean(diff))

        denom = np.abs(true)
        mask = denom >= self._mape_eps

        if np.any(mask):
            mape = float(
                np.mean(diff[mask] / denom[mask]) * 100.0
            )
        else:
            mape = float("nan")

        return mae, mape

    # -----------------------------------------------------------------
    # Calendar loading and RDFD metrics
    # -----------------------------------------------------------------
    def _load_calendar_df(self) -> pd.DataFrame:
        """
        Load calendar annotation file.

        Required columns:
        - date
        - group_id
        - holiday_name
        """
        if not os.path.exists(self.calendar_path):
            raise FileNotFoundError(
                f"Calendar file not found: {self.calendar_path}"
            )

        calendar_df = pd.read_csv(self.calendar_path)

        required_cols = {
            "date",
            "group_id",
            "holiday_name",
        }

        missing_cols = required_cols - set(calendar_df.columns)

        if missing_cols:
            raise ValueError(
                f"Calendar file {self.calendar_path} "
                f"missing columns: {missing_cols}"
            )

        calendar_df["date"] = pd.to_datetime(
            calendar_df["date"]
        ).dt.normalize()

        calendar_df["group_id"] = calendar_df["group_id"].astype(int)

        calendar_df["regime"] = calendar_df["group_id"].map(
            REGIME_ID_TO_NAME
        )

        if calendar_df["regime"].isna().any():
            bad_ids = calendar_df.loc[
                calendar_df["regime"].isna(),
                "group_id",
            ].unique()

            raise ValueError(
                f"Unknown group_id in calendar file: {bad_ids}"
            )

        return calendar_df
    
    def _attach_calendar_and_compute_rdfd(
        self,
        daily_df: pd.DataFrame,
        split: str = "test",
    ) -> Dict:
        """
        Attach calendar regime labels to daily errors and compute regime metrics.

        Computed metrics:
        - regime-wise MAE / MAPE
        - overall MAE / MAPE
        - regular MAE / MAPE
        - non-regular MAE / MAPE
        - AbsRDS-MAE:
            macro average of positive MAE gaps between non-regular regimes
            and regular workdays
        - Worst MAPE:
            largest regime-wise MAPE among non-regular regimes
        - Worst Regime:
            regime name corresponding to Worst MAPE

        Main tables:
        - Table 1: overall_MAPE, non_regular_MAPE, Worst_MAPE
        - Table 2: overall_MAE, non_regular_MAE, AbsRDS_MAE
        - Table 3: Worst_MAPE / Worst_Regime by region
        """
        if daily_df is None or daily_df.empty:
            return {}

        if not self.enable_rdfd_metrics:
            return {}

        df = daily_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        calendar_df = self._load_calendar_df()

        merged = df.merge(
            calendar_df[
                [
                    "date",
                    "group_id",
                    "regime",
                    "holiday_name",
                ]
            ],
            on="date",
            how="left",
        )

        missing_calendar = merged[
            merged["group_id"].isna()
        ]

        if not missing_calendar.empty:
            missing_dates = (
                missing_calendar["date"]
                .dt.strftime("%Y-%m-%d")
                .tolist()
            )

            raise ValueError(
                f"{len(missing_dates)} dates in {split} daily errors "
                f"are missing in calendar file {self.calendar_path}. "
                f"Examples: {missing_dates[:10]}"
            )

        merged["group_id"] = merged["group_id"].astype(int)

        # -----------------------------------------------------------------
        # Write daily errors with regime labels
        # -----------------------------------------------------------------
        if self.write_rdfd_files:
            daily_regime_path = os.path.join(
                self.daily_output_dir,
                f"daily_errors_{split}_with_regime.csv",
            )

            merged.sort_values("date").to_csv(
                daily_regime_path,
                index=False,
            )

        # -----------------------------------------------------------------
        # Regime-wise aggregation
        # -----------------------------------------------------------------
        regime_metrics = (
            merged
            .groupby(["group_id", "regime"], as_index=False)
            .agg(
                count=("date", "count"),
                MAE=("MAE", "mean"),
                MAPE=("MAPE", "mean"),
            )
            .sort_values("group_id")
        )

        # Ensure all regimes appear even if count = 0.
        all_regimes = pd.DataFrame(
            {
                "group_id": list(REGIME_ID_TO_NAME.keys()),
                "regime": [
                    REGIME_ID_TO_NAME[i]
                    for i in REGIME_ID_TO_NAME.keys()
                ],
            }
        )

        regime_metrics = all_regimes.merge(
            regime_metrics,
            on=["group_id", "regime"],
            how="left",
        )

        regime_metrics["count"] = (
            regime_metrics["count"]
            .fillna(0)
            .astype(int)
        )

        # -----------------------------------------------------------------
        # Reference regular regime
        # -----------------------------------------------------------------
        ref_rows = regime_metrics[
            regime_metrics["group_id"] == self.rdi_reference_group
        ]

        if ref_rows.empty:
            raise ValueError(
                f"Reference group {self.rdi_reference_group} not found."
            )

        ref_mae = ref_rows.iloc[0]["MAE"]
        ref_mape = ref_rows.iloc[0]["MAPE"]

        if pd.isna(ref_mae):
            raise ValueError(
                f"Reference group {self.rdi_reference_group} has no valid MAE."
            )

        if pd.isna(ref_mape):
            raise ValueError(
                f"Reference group {self.rdi_reference_group} has no valid MAPE."
            )

        ref_mae = float(ref_mae)
        ref_mape = float(ref_mape)

        # -----------------------------------------------------------------
        # Absolute regime degradation indices
        # -----------------------------------------------------------------
        regime_metrics["AbsRDI_MAE"] = regime_metrics["MAE"] - ref_mae
        regime_metrics["AbsRDI_MAPE"] = regime_metrics["MAPE"] - ref_mape

        regime_metrics.loc[
            regime_metrics["count"] == 0,
            ["AbsRDI_MAE", "AbsRDI_MAPE"],
        ] = np.nan

        # -----------------------------------------------------------------
        # AbsRDS-MAE:
        # macro average of positive MAE gaps over non-regular regimes
        # -----------------------------------------------------------------
        non_reg_mask = regime_metrics["group_id"].isin(
            NON_REGIME_IDS
        )

        non_reg_regime_df = regime_metrics.loc[
            non_reg_mask
        ].copy()

        valid_non_reg_regime_df = non_reg_regime_df[
            (non_reg_regime_df["count"] > 0)
            & (~non_reg_regime_df["AbsRDI_MAE"].isna())
        ].copy()

        if not valid_non_reg_regime_df.empty:
            positive_abs_mae_gaps = np.maximum(
                valid_non_reg_regime_df["AbsRDI_MAE"].values,
                0.0,
            )

            abs_rds_mae = float(
                np.mean(positive_abs_mae_gaps)
            )
        else:
            abs_rds_mae = float("nan")

        # Optional diagnostic only. Not used as main table metric.
        if not valid_non_reg_regime_df.empty:
            positive_abs_mae_gaps = np.maximum(
                valid_non_reg_regime_df["AbsRDI_MAE"].values,
                0.0,
            )

            weights = valid_non_reg_regime_df[
                "count"
            ].values.astype(float)

            weighted_abs_rds_mae = float(
                np.sum(weights * positive_abs_mae_gaps)
                / np.sum(weights)
            )
        else:
            weighted_abs_rds_mae = float("nan")

        # -----------------------------------------------------------------
        # Worst MAPE among non-regular regimes
        # -----------------------------------------------------------------
        valid_non_reg_mape_df = non_reg_regime_df[
            (non_reg_regime_df["count"] > 0)
            & (~non_reg_regime_df["MAPE"].isna())
        ].copy()

        if not valid_non_reg_mape_df.empty:
            worst_idx = valid_non_reg_mape_df["MAPE"].idxmax()

            worst_mape = float(
                valid_non_reg_mape_df.loc[worst_idx, "MAPE"]
            )

            worst_regime = str(
                valid_non_reg_mape_df.loc[worst_idx, "regime"]
            )

            worst_group_id = int(
                valid_non_reg_mape_df.loc[worst_idx, "group_id"]
            )
        else:
            worst_mape = float("nan")
            worst_regime = None
            worst_group_id = None

        # -----------------------------------------------------------------
        # Summary metrics
        # -----------------------------------------------------------------
        reg_daily = merged[
            merged["group_id"] == self.rdi_reference_group
        ]

        non_reg_daily = merged[
            merged["group_id"].isin(NON_REGIME_IDS)
        ]

        summary = {
            "split": split,

            # Reference regime
            "reference_group_id": self.rdi_reference_group,
            "reference_regime": REGIME_ID_TO_NAME.get(
                self.rdi_reference_group,
                str(self.rdi_reference_group),
            ),
            "reference_MAE": ref_mae,
            "reference_MAPE": ref_mape,

            # Table 1: MAPE-based metrics
            "overall_MAPE": float(merged["MAPE"].mean()),
            "non_regular_MAPE": (
                float(non_reg_daily["MAPE"].mean())
                if not non_reg_daily.empty
                else float("nan")
            ),
            "Worst_MAPE": worst_mape,
            "Worst_Regime": worst_regime,
            "Worst_group_id": worst_group_id,

            # Table 2: MAE-based metrics
            "overall_MAE": float(merged["MAE"].mean()),
            "non_regular_MAE": (
                float(non_reg_daily["MAE"].mean())
                if not non_reg_daily.empty
                else float("nan")
            ),
            "AbsRDS_MAE": abs_rds_mae,

            # Optional diagnostic
            "weighted_AbsRDS_MAE": weighted_abs_rds_mae,

            # Regular metrics
            "regular_MAE": (
                float(reg_daily["MAE"].mean())
                if not reg_daily.empty
                else float("nan")
            ),
            "regular_MAPE": (
                float(reg_daily["MAPE"].mean())
                if not reg_daily.empty
                else float("nan")
            ),

            # Counts
            "num_days": int(len(merged)),
            "num_regular_days": int(len(reg_daily)),
            "num_non_regular_days": int(len(non_reg_daily)),
        }

        # -----------------------------------------------------------------
        # Add per-regime metrics to JSON summary
        # -----------------------------------------------------------------
        for _, row in regime_metrics.iterrows():
            regime = row["regime"]

            summary[f"{regime}_count"] = int(row["count"])

            summary[f"{regime}_MAE"] = (
                float(row["MAE"])
                if not pd.isna(row["MAE"])
                else float("nan")
            )

            summary[f"{regime}_MAPE"] = (
                float(row["MAPE"])
                if not pd.isna(row["MAPE"])
                else float("nan")
            )

            summary[f"{regime}_AbsRDI_MAE"] = (
                float(row["AbsRDI_MAE"])
                if not pd.isna(row["AbsRDI_MAE"])
                else float("nan")
            )

            summary[f"{regime}_AbsRDI_MAPE"] = (
                float(row["AbsRDI_MAPE"])
                if not pd.isna(row["AbsRDI_MAPE"])
                else float("nan")
            )

        # -----------------------------------------------------------------
        # Write RDFD files
        # -----------------------------------------------------------------
        if self.write_rdfd_files:
            regime_metrics_path = os.path.join(
                self.daily_output_dir,
                f"regime_metrics_{split}.csv",
            )

            regime_metrics.to_csv(
                regime_metrics_path,
                index=False,
            )

            coverage_path = os.path.join(
                self.daily_output_dir,
                f"regime_coverage_{split}.csv",
            )

            regime_metrics[
                [
                    "group_id",
                    "regime",
                    "count",
                ]
            ].to_csv(
                coverage_path,
                index=False,
            )

            rdfd_json_path = os.path.join(
                self.daily_output_dir,
                f"rdfd_metrics_{split}.json",
            )

            with open(rdfd_json_path, "w") as f:
                json.dump(
                    summary,
                    f,
                    indent=4,
                )

        self.logger.info(
            f"[RDFD][{split}] "
            f"overall_MAPE={summary['overall_MAPE']:.6f}, "
            f"non_regular_MAPE={summary['non_regular_MAPE']:.6f}, "
            f"Worst_MAPE={summary['Worst_MAPE']:.6f}, "
            f"Worst_Regime={summary['Worst_Regime']}, "
            f"overall_MAE={summary['overall_MAE']:.6f}, "
            f"non_regular_MAE={summary['non_regular_MAE']:.6f}, "
            f"AbsRDS_MAE={summary['AbsRDS_MAE']:.6f}"
        )

        return {
            "daily_with_regime": merged,
            "regime_metrics": regime_metrics,
            "summary": summary,
        }

    # -----------------------------------------------------------------
    # Unified batch parsing / forward
    # -----------------------------------------------------------------
    def _require_key(self, data: Dict, key: str):
        if key not in data:
            raise KeyError(
                f"Missing required key in batch: '{key}'. "
                f"Available keys: {list(data.keys())}"
            )

        return data[key]

    def _prepare_batch(
        self,
        data: Dict,
        train: bool = True,
    ) -> Dict:
        data = self.preprocessing(data)

        future_data = self._require_key(data, "target")
        history_data = self._require_key(data, "inputs")
        history_grid_weather = self._require_key(
            data,
            "history_grid_weather",
        )
        future_grid_weather = self._require_key(
            data,
            "future_grid_weather",
        )

        history_data = self.to_running_device(history_data)
        future_data = self.to_running_device(future_data)
        history_grid_weather = self.to_running_device(
            history_grid_weather
        )
        future_grid_weather = self.to_running_device(
            future_grid_weather
        )

        history_data_model = self.select_input_features(
            history_data
        )
        future_data_model = self.select_input_features(
            future_data
        )

        if not train:
            future_data_model = future_data_model.clone()
            future_data_model[..., 0] = torch.empty_like(
                future_data_model[..., 0]
            )

        batch = {
            "raw_data": data,
            "history_data": history_data,
            "future_data": future_data,
            "history_data_model": history_data_model,
            "future_data_model": future_data_model,
            "history_grid_weather": history_grid_weather,
            "future_grid_weather": future_grid_weather,
        }

        return batch

    def _build_model_kwargs(
        self,
        batch: Dict,
        epoch: int = None,
        iter_num: int = None,
        train: bool = True,
    ) -> Dict:
        return {
            "history_data": batch["history_data_model"],
            "future_data": batch["future_data_model"],
            "history_grid_weather": batch["history_grid_weather"],
            "future_grid_weather": batch["future_grid_weather"],
            "epoch": epoch,
            "batch_seen": iter_num,
            "train": train,
        }

    def _forward_impl(
        self,
        data: Dict,
        epoch: int = None,
        iter_num: int = None,
        train: bool = True,
        bypass_ddp: bool = False,
        **kwargs,
    ) -> Dict:
        batch = self._prepare_batch(
            data,
            train=train,
        )

        batch_size, length, num_nodes, _ = batch[
            "future_data"
        ].shape

        kwargs_model = self._build_model_kwargs(
            batch,
            epoch=epoch,
            iter_num=iter_num,
            train=train,
        )

        model_to_use = (
            _unwrap_model(self.model)
            if bypass_ddp
            else self.model
        )

        model_return = model_to_use(**kwargs_model)

        if isinstance(model_return, torch.Tensor):
            model_return = {
                "prediction": model_return,
            }

        if "inputs" not in model_return:
            model_return["inputs"] = self.select_target_features(
                batch["history_data"]
            )

        if "target" not in model_return:
            model_return["target"] = self.select_target_features(
                batch["future_data"]
            )

        assert list(model_return["prediction"].shape)[:3] == [
            batch_size,
            length,
            num_nodes,
        ], (
            "The shape of the output is incorrect. "
            "Ensure it matches [B, L, N, C]."
        )

        model_return = self.postprocessing(model_return)

        return model_return

    def forward(
        self,
        data: Dict,
        epoch: int = None,
        iter_num: int = None,
        train: bool = True,
        bypass_ddp: bool = False,
        **kwargs,
    ) -> Dict:
        return self._forward_impl(
            data=data,
            epoch=epoch,
            iter_num=iter_num,
            train=train,
            bypass_ddp=bypass_ddp,
            **kwargs,
        )

    # -----------------------------------------------------------------
    # Optional: log grad after first backward
    # -----------------------------------------------------------------
    def train_iters(
        self,
        epoch: int,
        iter_index: int,
        data: Dict,
    ) -> torch.Tensor:
        loss = super().train_iters(
            epoch,
            iter_index,
            data,
        )

        model_ref = _unwrap_model(self.model)

        self._log_grad_status_once(model_ref)

        return loss

    # -----------------------------------------------------------------
    # Daily collection
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _collect_from_loader(
        self,
        data_loader,
        split: str,
        epoch: int,
    ):
        if data_loader is None:
            return

        sample_records = []

        iterator = tqdm(
            data_loader,
            desc=f"[{self.__class__.__name__}] collect {split}",
            leave=True,
            mininterval=0.0,
            dynamic_ncols=True,
        )

        for data in iterator:
            forward_return = self.forward(
                data,
                epoch=None,
                iter_num=None,
                train=False,
            )

            try:
                loss = self.metric_forward(
                    self.loss,
                    forward_return,
                )

                self.update_epoch_meter(
                    f"{split}/loss_collect",
                    loss.item(),
                )

            except Exception:
                pass

            pred = forward_return["prediction"]
            true = forward_return["target"]

            pred_cpu = pred.detach().cpu()
            true_cpu = true.detach().cpu()

            preds = pred_cpu.numpy()
            trues = true_cpu.numpy()

            B = preds.shape[0]

            dates_list = self._date_field_to_pydate_list(
                data.get("date", None)
            )

            if len(dates_list) != B:
                if len(dates_list) == 1:
                    dates_list = dates_list * B
                else:
                    dates_list = (
                        dates_list + [None] * B
                    )[:B]

            for i in range(B):
                d = dates_list[i]

                if d is None:
                    continue

                mae_i, mape_i = self._compute_sample_mae_mape(
                    preds[i],
                    trues[i],
                )

                sample_records.append(
                    {
                        "date": pd.to_datetime(d),
                        "MAE": mae_i,
                        "MAPE": mape_i,
                    }
                )

        if not sample_records:
            return

        df = pd.DataFrame(sample_records)

        daily_df = (
            df
            .groupby("date", as_index=False)
            .mean(numeric_only=True)
        )

        daily_df["split"] = split
        daily_df["epoch"] = epoch

        self._daily_buffer.extend(
            daily_df.to_dict("records")
        )

    def collect_val_daily(self, epoch: int):
        if "val" not in self.save_daily_splits:
            return

        if self.val_keep_strategy == "last":
            self._daily_buffer = [
                r for r in self._daily_buffer
                if r.get("split") != "val"
            ]

        self._collect_from_loader(
            self.val_data_loader,
            split="val",
            epoch=epoch,
        )

    def collect_train_daily(self, epoch: int):
        if "train" not in self.save_daily_splits:
            return

        self._collect_from_loader(
            self.train_data_loader,
            split="train",
            epoch=epoch,
        )

    def _auto_collect_if_needed(self, epoch: int):
        self.logger.info(
            f"[{self.__class__.__name__}] force refresh train/val daily errors"
        )

        if self.train_data_loader is not None:
            self.collect_train_daily(epoch)

        if self.val_data_loader is not None:
            self.collect_val_daily(epoch)

    # -----------------------------------------------------------------
    # Test logic
    # -----------------------------------------------------------------
    @torch.no_grad()
    def test(
        self,
        train_epoch: Optional[int] = None,
        save_metrics: bool = True,
        save_results: bool = True,
    ):
        save_metrics = True
        save_results = True

        print(
            "🔥🔥🔥 ENTER OldELCRunner.test from",
            __file__,
            "FORCED save_metrics=",
            save_metrics,
            "save_results=",
            save_results,
            flush=True,
        )
        rank, world = _dist_info()

        if self.test_data_loader is None:
            self.logger.warning("No test_data_loader found.")
            return

        inferred_epoch = (
            train_epoch
            if train_epoch is not None
            else getattr(
                self,
                "epoch",
                getattr(self, "current_epoch", 0),
            )
        )

        # Optional refresh train / val daily errors.
        self._auto_collect_if_needed(
            epoch=inferred_epoch
        )

        test_sample_records = []
        test_losses = []
        test_dates_all = []

        prediction_list = []
        target_list = []
        inputs_list = []

        # For MoE routing weights.
        routing_weights_list = []

        batch_mae_list = []
        batch_mape_list = []

        iterator = tqdm(
            self.test_data_loader,
            desc=f"[{self.__class__.__name__}] test",
            leave=True,
            mininterval=0.0,
            dynamic_ncols=True,
        )

        forward_return = None

        for data in iterator:
            forward_return = self.forward(
                data,
                epoch=None,
                iter_num=None,
                train=False,
            )

            loss = self.metric_forward(
                self.loss,
                forward_return,
            )

            test_losses.append(loss.item())

            self.update_epoch_meter(
                "test/loss",
                loss.item(),
            )

            if hasattr(self, "metrics") and isinstance(self.metrics, dict):
                for metric_name, metric_func in self.metrics.items():
                    metric_val = self.metric_forward(
                        metric_func,
                        forward_return,
                    )

                    self.update_epoch_meter(
                        f"test/{metric_name}",
                        metric_val.item(),
                    )

                    if metric_name == "MAE":
                        batch_mae_list.append(metric_val.item())
                    elif metric_name == "MAPE":
                        batch_mape_list.append(metric_val.item())

            pred = forward_return["prediction"]
            true = forward_return["target"]
            inp = forward_return.get("inputs", None)

            pred_cpu = pred.detach().cpu()
            true_cpu = true.detach().cpu()

            if inp is not None:
                inp_cpu = inp.detach().cpu()
            else:
                inp_cpu = torch.empty(0)

            prediction_list.append(pred_cpu)
            target_list.append(true_cpu)
            inputs_list.append(inp_cpu)

            if "routing_weights" in forward_return:
                routing_weights_list.append(
                    forward_return["routing_weights"]
                    .detach()
                    .cpu()
                )

            preds = pred_cpu.numpy()
            trues = true_cpu.numpy()

            B = preds.shape[0]

            dates_list = self._date_field_to_pydate_list(
                data.get("date", None)
            )

            if len(dates_list) != B:
                if len(dates_list) == 1:
                    dates_list = dates_list * B
                else:
                    dates_list = (
                        dates_list + [None] * B
                    )[:B]

            for i in range(B):
                d = dates_list[i]

                if d is None:
                    continue

                mae_i, mape_i = self._compute_sample_mae_mape(
                    preds[i],
                    trues[i],
                )

                cur_date = pd.to_datetime(d)

                test_sample_records.append(
                    {
                        "date": cur_date,
                        "MAE": mae_i,
                        "MAPE": mape_i,
                    }
                )

                test_dates_all.append(
                    cur_date.strftime("%Y-%m-%d")
                )

        # -----------------------------------------------------------------
        # Aggregate sample-level errors to daily-level errors
        # -----------------------------------------------------------------
        if test_sample_records:
            test_daily = (
                pd.DataFrame(test_sample_records)
                .groupby("date", as_index=False)
                .mean(numeric_only=True)
                .sort_values("date")
            )

            test_daily["split"] = "test"
            test_daily["epoch"] = -1

        else:
            test_daily = pd.DataFrame(
                columns=[
                    "date",
                    "MAE",
                    "MAPE",
                    "split",
                    "epoch",
                ]
            )

        # -----------------------------------------------------------------
        # Compute RDFD / regime-wise metrics
        # -----------------------------------------------------------------
        rdfd_results = {}

        if not test_daily.empty:
            rdfd_results = self._attach_calendar_and_compute_rdfd(
                test_daily,
                split="test",
            )

        # -----------------------------------------------------------------
        # Save daily test errors
        # -----------------------------------------------------------------
        if self.write_separate_test:
            test_path = os.path.join(
                self.daily_output_dir,
                "daily_errors_test.csv",
            )

            test_daily.to_csv(
                test_path,
                index=False,
            )

        # -----------------------------------------------------------------
        # Save test date order for visualization / case study
        # -----------------------------------------------------------------
        if self.save_test_dates_order and test_dates_all:
            pd.DataFrame(
                {
                    "date": test_dates_all,
                }
            ).to_csv(
                os.path.join(
                    self.daily_output_dir,
                    "test_dates_order.csv",
                ),
                index=False,
            )

        # -----------------------------------------------------------------
        # Save combined daily errors
        # -----------------------------------------------------------------
        combined_records = (
            self._daily_buffer
            + test_daily.to_dict("records")
        )

        if combined_records:
            combined_df = pd.DataFrame(combined_records)

            wanted = set(self.save_daily_splits) | {"test"}

            combined_df = combined_df[
                combined_df["split"].isin(wanted)
            ]

            if (
                "val" in combined_df["split"].unique()
                and self.val_keep_strategy == "last"
            ):
                val_df = combined_df[
                    combined_df["split"] == "val"
                ]

                idx = (
                    val_df.groupby("date")["epoch"].transform("max")
                    == val_df["epoch"]
                )

                val_df = val_df[idx]

                others = combined_df[
                    combined_df["split"] != "val"
                ]

                combined_df = pd.concat(
                    [
                        others,
                        val_df,
                    ],
                    axis=0,
                )

            combined_df = combined_df.sort_values(
                [
                    "split",
                    "date",
                ]
            )

            combined_path = os.path.join(
                self.daily_output_dir,
                "combined_daily_errors.csv",
            )

            combined_df.to_csv(
                combined_path,
                index=False,
            )

        # -----------------------------------------------------------------
        # Concatenate full outputs
        # -----------------------------------------------------------------
        prediction = (
            torch.cat(prediction_list, dim=0)
            if prediction_list
            else torch.empty(0)
        )

        target = (
            torch.cat(target_list, dim=0)
            if target_list
            else torch.empty(0)
        )

        inputs = (
            torch.cat(inputs_list, dim=0)
            if inputs_list
            else torch.empty(0)
        )

        returns_all = {
            "prediction": prediction,
            "target": target,
            "inputs": inputs,
        }

        metrics_results = self.compute_evaluation_metrics(
            returns_all
        )

        if isinstance(metrics_results, dict) and rdfd_results:
            metrics_results["rdfd"] = rdfd_results.get(
                "summary",
                {},
            )

        # -----------------------------------------------------------------
        # Debug metrics
        # -----------------------------------------------------------------
        if batch_mae_list:
            self.logger.info(
                f"[DEBUG] mean(batch MAE) = {np.mean(batch_mae_list):.10f}"
            )

        if batch_mape_list:
            self.logger.info(
                f"[DEBUG] mean(batch MAPE) = {np.mean(batch_mape_list):.10f}"
            )

        if hasattr(self, "metrics") and isinstance(self.metrics, dict):
            if "MAE" in self.metrics:
                global_mae_via_metric = self.metric_forward(
                    self.metrics["MAE"],
                    returns_all,
                )

                self.logger.info(
                    "[DEBUG] global MAE via metric_forward"
                    "(self.metrics['MAE'], returns_all) = "
                    f"{global_mae_via_metric.item():.10f}"
                )

            if "MAPE" in self.metrics:
                global_mape_via_metric = self.metric_forward(
                    self.metrics["MAPE"],
                    returns_all,
                )

                self.logger.info(
                    "[DEBUG] global MAPE via metric_forward"
                    "(self.metrics['MAPE'], returns_all) = "
                    f"{global_mape_via_metric.item():.10f}"
                )

        if isinstance(metrics_results, dict):
            overall_mae = metrics_results.get(
                "overall",
                {},
            ).get("MAE", None)

            overall_mape = metrics_results.get(
                "overall",
                {},
            ).get("MAPE", None)

            self.logger.info(
                f"[DEBUG] overall.MAE from compute_evaluation_metrics = {overall_mae}"
            )

            self.logger.info(
                f"[DEBUG] overall.MAPE from compute_evaluation_metrics = {overall_mape}"
            )

            self.logger.info(
                f"[DEBUG] full metrics_results = {metrics_results}"
            )

        self.logger.info(
            f"[DEBUG TEST][rank {rank}/{world}] "
            f"all prediction shape = {prediction.shape}"
        )

        self.logger.info(
            f"[DEBUG TEST][rank {rank}/{world}] "
            f"all target shape = {target.shape}"
        )

        if prediction.numel() > 0:
            self.logger.info(
                f"[DEBUG TEST][rank {rank}/{world}] "
                f"all pred mean/std = "
                f"{prediction.mean().item():.6f} / "
                f"{prediction.std().item():.6f}"
            )

        if target.numel() > 0:
            self.logger.info(
                f"[DEBUG TEST][rank {rank}/{world}] "
                f"all target mean/std = "
                f"{target.mean().item():.6f} / "
                f"{target.std().item():.6f}"
            )

        # -----------------------------------------------------------------
        # Save full prediction results
        # -----------------------------------------------------------------
        if save_results and prediction_list:
            save_dict = {
                "prediction": prediction.cpu().numpy(),
                "target": target.cpu().numpy(),
                "inputs": inputs.cpu().numpy(),
            }

            if routing_weights_list:
                routing_weights = torch.cat(
                    routing_weights_list,
                    dim=0,
                )

                save_dict["routing_weights"] = (
                    routing_weights.numpy()
                )

                self.logger.info(
                    "[DEBUG TEST] Saved routing_weights with shape: "
                    f"{save_dict['routing_weights'].shape}"
                )

            np.savez(
                os.path.join(
                    self.ckpt_save_dir,
                    "test_results.npz",
                ),
                **save_dict,
            )

        # -----------------------------------------------------------------
        # Save metrics
        # -----------------------------------------------------------------
        if save_metrics:
            with open(
                os.path.join(
                    self.ckpt_save_dir,
                    "test_metrics.json",
                ),
                "w",
            ) as f:
                json.dump(
                    metrics_results,
                    f,
                    indent=4,
                )

        avg_test_loss = (
            float(np.mean(test_losses))
            if test_losses
            else float("nan")
        )

        self.logger.info(
            f"[Test] loss={avg_test_loss:.5f}"
        )

        if forward_return is not None:
            self.logger.info(
                f"last batch pred shape: "
                f"{forward_return['prediction'].shape}"
            )

            self.logger.info(
                f"last batch target shape: "
                f"{forward_return['target'].shape}"
            )

            self.logger.info(
                f"last batch pred mean/std: "
                f"{forward_return['prediction'].mean().item():.6f} / "
                f"{forward_return['prediction'].std().item():.6f}"
            )

            self.logger.info(
                f"last batch target mean/std: "
                f"{forward_return['target'].mean().item():.6f} / "
                f"{forward_return['target'].std().item():.6f}"
            )

        return returns_all


class MoEWeekToDayRunner(OldELCRunner):
    def __init__(self, cfg: Dict):
        self.stage2_cfg = cfg.get("STAGE2", {}) or {}
        super().__init__(cfg)

    def _apply_freeze_policy(self, model: nn.Module):
        model_ref = _unwrap_model(model)

        freeze_cfg = self.stage2_cfg.get("FREEZE", {}) or {}

        mode = freeze_cfg.get(
            "MODE",
            "all_frozen_except",
        )

        train_keywords = freeze_cfg.get(
            "TRAIN_KEYWORDS",
            [
                "group_embedding",
                "context_mlp",
                "correction_head",
                "router",
                "experts",
            ],
        )

        freeze_keywords = freeze_cfg.get(
            "FREEZE_KEYWORDS",
            [],
        )

        self.logger.info(
            f"🧊 Applying freeze policy: mode={mode}"
        )

        self.logger.info(
            f"🧩 TRAIN_KEYWORDS={train_keywords}"
        )

        self.logger.info(
            f"🚫 FREEZE_KEYWORDS={freeze_keywords}"
        )

        if mode == "full_finetune":
            for _, p in model_ref.named_parameters():
                p.requires_grad = True

        elif mode in ["all_frozen_except", "custom"]:
            for name, p in model_ref.named_parameters():
                matched_train = (
                    any(k in name for k in train_keywords)
                    if train_keywords
                    else False
                )

                matched_freeze = (
                    any(k in name for k in freeze_keywords)
                    if freeze_keywords
                    else False
                )

                if mode == "all_frozen_except":
                    p.requires_grad = matched_train
                else:
                    if matched_freeze:
                        p.requires_grad = False
                    elif matched_train:
                        p.requires_grad = True
                    else:
                        p.requires_grad = False

        else:
            raise NotImplementedError(
                f"Unsupported FREEZE.MODE: {mode}"
            )

    def build_model(self, cfg: Dict) -> nn.Module:
        model = super().build_model(cfg)

        model_ref = _unwrap_model(model)

        self.logger.info(
            "========== Stage-2 Residual Training Setup =========="
        )

        stage1_ckpt = (
            self.stage2_cfg.get("STAGE1_CKPT_PATH", None)
            or os.environ.get("STAGE1_CKPT_PATH", None)
        )

        self.logger.info(
            f"Stage1 checkpoint: {stage1_ckpt}"
        )

        before_checksum = _model_param_checksum(model_ref)

        self.logger.info(
            f"[DEBUG] checksum before loading stage1 ckpt: "
            f"{before_checksum:.6f}"
        )

        if stage1_ckpt:
            self._load_checkpoint_to_model(
                model_ref,
                stage1_ckpt,
                strict=False,
            )
        else:
            self.logger.warning(
                "⚠️ No STAGE1_CKPT_PATH provided. "
                "Stage2 backbone will stay randomly initialized."
            )

        after_checksum = _model_param_checksum(model_ref)

        self.logger.info(
            f"[DEBUG] checksum after loading stage1 ckpt: "
            f"{after_checksum:.6f}"
        )

        self._apply_freeze_policy(model_ref)

        self._log_parameter_status(
            model_ref,
            title="After Freeze Policy",
        )

        return model

    def init_training(self, cfg: Dict):
        super().init_training(cfg)
        self._log_optimizer_param_groups()

    def _prepare_batch(
        self,
        data: Dict,
        train: bool = True,
    ) -> Dict:
        batch = super()._prepare_batch(
            data,
            train=train,
        )

        raw_data = batch["raw_data"]

        context_vec = self._require_key(
            raw_data,
            "context_vec",
        )

        group_id = self._require_key(
            raw_data,
            "group_id",
        )

        context_vec = self.to_running_device(
            context_vec
        )

        if not torch.is_tensor(group_id):
            group_id = torch.as_tensor(group_id)

        group_id = self.to_running_device(
            group_id.long()
        )

        batch["context_vec"] = context_vec
        batch["group_id"] = group_id

        return batch

    def _build_model_kwargs(
        self,
        batch: Dict,
        epoch: int = None,
        iter_num: int = None,
        train: bool = True,
    ) -> Dict:
        kwargs_model = super()._build_model_kwargs(
            batch,
            epoch=epoch,
            iter_num=iter_num,
            train=train,
        )

        kwargs_model["context_vec"] = batch["context_vec"]
        kwargs_model["group_id"] = batch["group_id"]

        return kwargs_model
