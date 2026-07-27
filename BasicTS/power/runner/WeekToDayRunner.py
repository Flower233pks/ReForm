import os
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from tqdm import tqdm

from basicts.runners import SimpleTimeSeriesForecastingRunner


# =========================================================================
# Calendar regime mapping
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


class BaselineDailyErrorRunner(SimpleTimeSeriesForecastingRunner):
    def __init__(self, cfg: Dict):
        super().__init__(cfg)

        eval_cfg = cfg.get("EVAL", {}) or {}

        # =========================================================================
        # Daily error saving config
        # =========================================================================
        self.save_daily_splits: List[str] = eval_cfg.get(
            "SAVE_DAILY_SPLITS",
            ["val", "test"]
        )
        self.val_keep_strategy: str = eval_cfg.get(
            "VAL_KEEP_STRATEGY",
            "last"
        )
        self.write_separate_test: bool = eval_cfg.get(
            "WRITE_TEST_ONLY_FILE",
            True
        )

        self.daily_output_dir = eval_cfg.get(
            "OUTPUT_DIR",
            os.path.join(self.ckpt_save_dir, "daily_errors")
        )
        os.makedirs(self.daily_output_dir, exist_ok=True)

        self._daily_buffer: List[Dict] = []
        self._mape_eps = 1e-8

        # =========================================================================
        # RDFD / Regime-wise evaluation config
        # =========================================================================
        self.calendar_path: str = eval_cfg.get(
            "CALENDAR_PATH",
            "/workspace/kspeng/ReForm/data/calendar_america_2016_2018.csv"
        )
        self.enable_rdfd_metrics: bool = eval_cfg.get(
            "ENABLE_RDFD_METRICS",
            True
        )
        self.rdi_reference_group: int = int(eval_cfg.get(
            "RDI_REFERENCE_GROUP",
            0
        ))
        self.rdi_metric: str = eval_cfg.get(
            "RDI_METRIC",
            "MAPE"
        )
        self.write_rdfd_files: bool = eval_cfg.get(
            "WRITE_RDFD_FILES",
            True
        )

    # =========================================================================
    # Date parsing utilities
    # =========================================================================
    def _date_field_to_pydate_list(self, date_field):
        """
        Convert date field from dataloader batch to a list of Python date objects.

        Supported input types:
        - torch.Tensor with int64 nanosecond timestamps
        - numpy.ndarray
        - list / tuple
        - scalar date-like object
        """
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

        # Integer timestamp, usually nanoseconds
        if np.issubdtype(arr.dtype, np.integer):
            try:
                return [
                    d.date()
                    for d in pd.to_datetime(arr.astype("int64"), unit="ns")
                ]
            except Exception:
                return [
                    pd.to_datetime(int(x), unit="ns").date()
                    for x in arr
                ]

        # numpy datetime64
        if np.issubdtype(arr.dtype, "datetime64"):
            return [
                d.date()
                for d in pd.to_datetime(arr)
            ]

        # string / pandas Timestamp / python date
        return [
            pd.to_datetime(x).date()
            for x in arr
        ]

    # =========================================================================
    # Sample-level metrics
    # =========================================================================
    def _compute_sample_mae_mape(self, pred: np.ndarray, true: np.ndarray):
        """
        Compute sample-level MAE and MAPE.

        pred / true usually have shape:
        - [H, C]
        - [H]
        - or other horizon-shaped arrays.

        We flatten implicitly through np.mean.
        """
        diff = np.abs(pred - true)

        mae = float(np.mean(diff))

        denom = np.abs(true)
        mask = denom >= self._mape_eps

        if np.any(mask):
            mape = float(np.mean(diff[mask] / denom[mask]) * 100.0)
        else:
            mape = float("nan")

        return mae, mape

    # =========================================================================
    # Calendar loading and RDFD metrics
    # =========================================================================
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

        required_cols = {"date", "group_id", "holiday_name"}
        missing_cols = required_cols - set(calendar_df.columns)

        if missing_cols:
            raise ValueError(
                f"Calendar file {self.calendar_path} missing columns: {missing_cols}"
            )

        calendar_df["date"] = pd.to_datetime(
            calendar_df["date"]
        ).dt.normalize()

        calendar_df["group_id"] = calendar_df["group_id"].astype(int)
        calendar_df["regime"] = calendar_df["group_id"].map(REGIME_ID_TO_NAME)

        if calendar_df["regime"].isna().any():
            bad_ids = calendar_df.loc[
                calendar_df["regime"].isna(),
                "group_id"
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
            average positive MAE gap between each non-regular regime
            and regular workdays
        - Worst MAPE:
            largest regime-wise MAPE among non-regular regimes
        - Worst Regime:
            regime name corresponding to Worst MAPE

        Note:
        - Relative RDI / RDS are intentionally not reported as main metrics.
        - AbsRDS-MAE is macro-averaged over non-regular regimes.
        """
        if daily_df is None or daily_df.empty:
            return {}

        if not self.enable_rdfd_metrics:
            return {}

        df = daily_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        calendar_df = self._load_calendar_df()

        merged = df.merge(
            calendar_df[["date", "group_id", "regime", "holiday_name"]],
            on="date",
            how="left",
        )

        missing_calendar = merged[merged["group_id"].isna()]
        if not missing_calendar.empty:
            missing_dates = (
                missing_calendar["date"]
                .dt.strftime("%Y-%m-%d")
                .tolist()
            )
            raise ValueError(
                f"{len(missing_dates)} dates in {split} daily errors are missing "
                f"in calendar file {self.calendar_path}. "
                f"Examples: {missing_dates[:10]}"
            )

        merged["group_id"] = merged["group_id"].astype(int)

        # ---------------------------------------------------------------------
        # Write daily errors with regime labels
        # ---------------------------------------------------------------------
        if self.write_rdfd_files:
            daily_regime_path = os.path.join(
                self.daily_output_dir,
                f"daily_errors_{split}_with_regime.csv"
            )
            merged.sort_values("date").to_csv(
                daily_regime_path,
                index=False
            )

        # ---------------------------------------------------------------------
        # Regime-wise aggregation
        # ---------------------------------------------------------------------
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

        # Ensure all 7 regimes appear even if some regimes have count = 0.
        all_regimes = pd.DataFrame({
            "group_id": list(REGIME_ID_TO_NAME.keys()),
            "regime": [
                REGIME_ID_TO_NAME[i]
                for i in REGIME_ID_TO_NAME.keys()
            ],
        })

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

        # ---------------------------------------------------------------------
        # Reference regular regime
        # ---------------------------------------------------------------------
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

        # ---------------------------------------------------------------------
        # Absolute regime degradation index
        # ---------------------------------------------------------------------
        regime_metrics["AbsRDI_MAE"] = regime_metrics["MAE"] - ref_mae
        regime_metrics["AbsRDI_MAPE"] = regime_metrics["MAPE"] - ref_mape

        regime_metrics.loc[
            regime_metrics["count"] == 0,
            ["AbsRDI_MAE", "AbsRDI_MAPE"]
        ] = np.nan

        # ---------------------------------------------------------------------
        # AbsRDS-MAE: macro average of positive MAE gaps over non-regular regimes
        # ---------------------------------------------------------------------
        non_reg_mask = regime_metrics["group_id"].isin(NON_REGIME_IDS)
        non_reg_regime_df = regime_metrics.loc[non_reg_mask].copy()

        valid_non_reg_regime_df = non_reg_regime_df[
            (non_reg_regime_df["count"] > 0)
            & (~non_reg_regime_df["AbsRDI_MAE"].isna())
        ].copy()

        if not valid_non_reg_regime_df.empty:
            positive_abs_mae_gaps = np.maximum(
                valid_non_reg_regime_df["AbsRDI_MAE"].values,
                0.0
            )
            abs_rds_mae = float(np.mean(positive_abs_mae_gaps))
        else:
            abs_rds_mae = float("nan")

        # Optional weighted version, not intended as the main table metric.
        if not valid_non_reg_regime_df.empty:
            positive_abs_mae_gaps = np.maximum(
                valid_non_reg_regime_df["AbsRDI_MAE"].values,
                0.0
            )
            weights = valid_non_reg_regime_df["count"].values.astype(float)

            weighted_abs_rds_mae = float(
                np.sum(weights * positive_abs_mae_gaps) / np.sum(weights)
            )
        else:
            weighted_abs_rds_mae = float("nan")

        # ---------------------------------------------------------------------
        # Worst MAPE among non-regular regimes
        # ---------------------------------------------------------------------
        valid_non_reg_mape_df = non_reg_regime_df[
            (non_reg_regime_df["count"] > 0)
            & (~non_reg_regime_df["MAPE"].isna())
        ].copy()

        if not valid_non_reg_mape_df.empty:
            worst_idx = valid_non_reg_mape_df["MAPE"].idxmax()
            worst_mape = float(valid_non_reg_mape_df.loc[worst_idx, "MAPE"])
            worst_regime = str(valid_non_reg_mape_df.loc[worst_idx, "regime"])
            worst_group_id = int(valid_non_reg_mape_df.loc[worst_idx, "group_id"])
        else:
            worst_mape = float("nan")
            worst_regime = None
            worst_group_id = None

        # ---------------------------------------------------------------------
        # Summary metrics
        # ---------------------------------------------------------------------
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
                str(self.rdi_reference_group)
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

            # Optional diagnostic, not main table metric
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

        # Add per-regime metrics to JSON summary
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

        # ---------------------------------------------------------------------
        # Write files
        # ---------------------------------------------------------------------
        if self.write_rdfd_files:
            regime_metrics_path = os.path.join(
                self.daily_output_dir,
                f"regime_metrics_{split}.csv"
            )
            regime_metrics.to_csv(
                regime_metrics_path,
                index=False
            )

            coverage_path = os.path.join(
                self.daily_output_dir,
                f"regime_coverage_{split}.csv"
            )
            regime_metrics[
                ["group_id", "regime", "count"]
            ].to_csv(
                coverage_path,
                index=False
            )

            rdfd_json_path = os.path.join(
                self.daily_output_dir,
                f"rdfd_metrics_{split}.json"
            )
            with open(rdfd_json_path, "w") as f:
                json.dump(summary, f, indent=4)

        return {
            "daily_with_regime": merged,
            "regime_metrics": regime_metrics,
            "summary": summary,
        }

    # =========================================================================
    # Daily error collection for train / val
    # =========================================================================
    @torch.no_grad()
    def _collect_from_loader(self, data_loader, split: str, epoch: int):
        if data_loader is None:
            return

        sample_records = []

        iterator = tqdm(
            data_loader,
            desc=f"[DailyErrorRunner] collect {split}",
            leave=True,
            mininterval=0.0,
            dynamic_ncols=True,
        )

        for data in iterator:
            forward_return = self.forward(
                data,
                epoch=None,
                iter_num=None,
                train=False
            )

            try:
                loss = self.metric_forward(self.loss, forward_return)
                self.update_epoch_meter(
                    f"{split}/loss_collect",
                    loss.item()
                )
            except Exception:
                pass

            pred = (
                forward_return["prediction"]
                .detach()
                .cpu()
                .numpy()
            )
            true = (
                forward_return["target"]
                .detach()
                .cpu()
                .numpy()
            )

            B = pred.shape[0]

            dates_list = self._date_field_to_pydate_list(
                data.get("date", None)
            )

            if len(dates_list) != B:
                if len(dates_list) == 1:
                    dates_list = dates_list * B
                else:
                    dates_list = (dates_list + [None] * B)[:B]

            for i in range(B):
                if dates_list[i] is None:
                    continue

                mae_i, mape_i = self._compute_sample_mae_mape(
                    pred[i],
                    true[i]
                )

                sample_records.append({
                    "date": pd.to_datetime(dates_list[i]),
                    "MAE": mae_i,
                    "MAPE": mape_i,
                })

        if sample_records:
            daily_df = (
                pd.DataFrame(sample_records)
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
            epoch=epoch
        )

    def collect_train_daily(self, epoch: int):
        if "train" not in self.save_daily_splits:
            return

        self._collect_from_loader(
            self.train_data_loader,
            split="train",
            epoch=epoch
        )

    def _auto_collect_if_needed(self, epoch: int):
        if self.train_data_loader is not None:
            self.collect_train_daily(epoch)

        if self.val_data_loader is not None:
            self.collect_val_daily(epoch)

    # =========================================================================
    # Test logic
    # =========================================================================
    @torch.no_grad()
    def test(
        self,
        train_epoch: Optional[int] = None,
        save_metrics: bool = False,
        save_results: bool = False,
    ):
        if self.test_data_loader is None:
            return

        inferred_epoch = (
            train_epoch
            if train_epoch is not None
            else getattr(
                self,
                "epoch",
                getattr(self, "current_epoch", 0)
            )
        )

        self._auto_collect_if_needed(epoch=inferred_epoch)

        test_sample_records = []
        test_losses = []
        test_dates_all = []

        prediction_list = []
        target_list = []
        inputs_list = []

        iterator = tqdm(
            self.test_data_loader,
            desc="[DailyErrorRunner] test",
            leave=True,
            mininterval=0.0,
            dynamic_ncols=True,
        )

        for data in iterator:
            forward_return = self.forward(
                data,
                epoch=None,
                iter_num=None,
                train=False
            )

            loss = self.metric_forward(
                self.loss,
                forward_return
            )
            test_losses.append(loss.item())

            self.update_epoch_meter(
                "test/loss",
                loss.item()
            )

            if hasattr(self, "metrics") and isinstance(self.metrics, dict):
                for metric_name, metric_func in self.metrics.items():
                    metric_val = self.metric_forward(
                        metric_func,
                        forward_return
                    )
                    self.update_epoch_meter(
                        f"test/{metric_name}",
                        metric_val.item()
                    )

            pred = forward_return["prediction"]
            true = forward_return["target"]
            inp = forward_return.get("inputs", torch.empty(0))

            prediction_list.append(
                pred.detach().cpu()
            )
            target_list.append(
                true.detach().cpu()
            )

            if inp is not None:
                inputs_list.append(
                    inp.detach().cpu()
                )
            else:
                inputs_list.append(
                    torch.empty(0)
                )

            pred_np = pred.detach().cpu().numpy()
            true_np = true.detach().cpu().numpy()

            B = pred_np.shape[0]

            dates_list = self._date_field_to_pydate_list(
                data.get("date", None)
            )

            if len(dates_list) != B:
                if len(dates_list) == 1:
                    dates_list = dates_list * B
                else:
                    dates_list = (dates_list + [None] * B)[:B]

            for i in range(B):
                if dates_list[i] is None:
                    continue

                mae_i, mape_i = self._compute_sample_mae_mape(
                    pred_np[i],
                    true_np[i]
                )

                cur_date = pd.to_datetime(dates_list[i])

                test_sample_records.append({
                    "date": cur_date,
                    "MAE": mae_i,
                    "MAPE": mape_i,
                })

                test_dates_all.append(
                    cur_date.strftime("%Y-%m-%d")
                )

        # ---------------------------------------------------------------------
        # Aggregate sample-level errors to daily-level errors
        # ---------------------------------------------------------------------
        if test_sample_records:
            test_daily = (
                pd.DataFrame(test_sample_records)
                .groupby("date", as_index=False)
                .mean(numeric_only=True)
                .sort_values("date")
            )
        else:
            test_daily = pd.DataFrame(
                columns=["date", "MAE", "MAPE"]
            )

        if not test_daily.empty:
            test_daily["split"] = "test"
            test_daily["epoch"] = -1

            # -------------------------------------------------------------
            # Compute regime-wise / RDFD metrics
            # -------------------------------------------------------------
            self._attach_calendar_and_compute_rdfd(
                test_daily,
                split="test",
            )

        # ---------------------------------------------------------------------
        # Save daily test errors
        # ---------------------------------------------------------------------
        if self.write_separate_test and not test_daily.empty:
            test_daily.to_csv(
                os.path.join(
                    self.daily_output_dir,
                    "daily_errors_test.csv"
                ),
                index=False
            )

        # ---------------------------------------------------------------------
        # Save test date order for case-study visualization
        # ---------------------------------------------------------------------
        if test_dates_all:
            pd.DataFrame({
                "date": test_dates_all
            }).to_csv(
                os.path.join(
                    self.daily_output_dir,
                    "test_dates_order.csv"
                ),
                index=False
            )

        # ---------------------------------------------------------------------
        # Save combined daily errors
        # ---------------------------------------------------------------------
        combined_records = (
            self._daily_buffer
            + test_daily.to_dict("records")
        )

        if combined_records:
            combined_df = pd.DataFrame(combined_records)

            combined_df = combined_df[
                combined_df["split"].isin(
                    set(self.save_daily_splits) | {"test"}
                )
            ]

            if (
                "val" in combined_df["split"].unique()
                and self.val_keep_strategy == "last"
            ):
                val_df = combined_df[
                    combined_df["split"] == "val"
                ]

                val_df = val_df[
                    val_df.groupby("date")["epoch"].transform("max")
                    == val_df["epoch"]
                ]

                combined_df = pd.concat(
                    [
                        combined_df[
                            combined_df["split"] != "val"
                        ],
                        val_df,
                    ],
                    axis=0,
                )

            combined_df.sort_values(
                ["split", "date"]
            ).to_csv(
                os.path.join(
                    self.daily_output_dir,
                    "combined_daily_errors.csv"
                ),
                index=False,
            )

        # ---------------------------------------------------------------------
        # Return and optionally save full prediction results
        # ---------------------------------------------------------------------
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

        # inputs may be empty tensors; keep your original behavior.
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

        if save_results and prediction_list:
            np.savez(
                os.path.join(
                    self.ckpt_save_dir,
                    "test_results.npz"
                ),
                prediction=prediction.numpy(),
                target=target.numpy(),
                inputs=inputs.numpy(),
            )

        if save_metrics:
            with open(
                os.path.join(
                    self.ckpt_save_dir,
                    "test_metrics.json"
                ),
                "w",
            ) as f:
                json.dump(
                    self.compute_evaluation_metrics(returns_all),
                    f,
                    indent=4,
                )

        return returns_all


class WeekToDayRunner(BaselineDailyErrorRunner):

    def __init__(self, cfg: Dict):
        super().__init__(cfg)
