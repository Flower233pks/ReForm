import json
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class ERA5LoadDataset(Dataset):

    def __init__(
        self,
        era5_path: str,
        load_path: str,
        stats_path: str,
        mask_path: Optional[str] = None,
        use_target: bool = True,
        image_size: Optional[Tuple[int, int]] = None,
        seq_len: int = 96,
        label_len: int = 48,
        pred_len: int = 96,
        train_val_test: str = "train",
        split: Optional[Dict[str, List[str]]] = None,

        # ===== Args for day-ahead evaluation =====
        day_ahead_eval: bool = True,
        eval_pred_len: int = 96,

        **kwargs,
    ) -> None:
        """
        ERA5 + Load dataset.

        Important behavior:
        - train split:
            Uses the split range directly.
            Window validity is based on full seq_len + pred_len.

        - val/test split:
            Loads seq_len extra historical steps before the configured split start,
            so the first forecast day can be exactly split_start.

            Example:
                test split: 2018-05-26 -> 2018-12-31
                seq_len: 672

                actual loaded data:
                    2018-05-19 -> 2018-12-31 23:45

                valid forecast dates:
                    2018-05-26 -> 2018-12-31

            This avoids losing the first 7 forecast days.

        - day_ahead_eval=True:
            For val/test, only eval_pred_len future steps are required to create
            a sample. This is useful if pred_len is larger than the effective
            evaluation horizon.

            In your current config:
                seq_len=672, pred_len=96, label_len=0
            so required_pred_len is also 96.
        """
        super().__init__()

        self.era5_path = era5_path
        self.load_path = load_path
        self.stats_path = stats_path
        self.mask_path = mask_path

        self.use_target = use_target
        self.image_size = tuple(image_size) if image_size is not None else None
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.train_val_test = train_val_test

        self.day_ahead_eval = bool(day_ahead_eval)
        self.eval_pred_len = int(eval_pred_len)

        self._ctx_resolution_min = 15
        self._freq_str = "15T"
        self._step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)

        is_eval_split = self.train_val_test in ["val", "valid", "test"]

        # ===== Load stats =====
        with open(self.stats_path, "r") as fp:
            stats = json.load(fp)

        ctx_meta = stats["CONTEXT"]
        self._ctx_mean = np.asarray(ctx_meta["mean"], dtype=np.float32)
        self._ctx_std = np.asarray(ctx_meta["std"], dtype=np.float32)

        load_stats = stats["LOAD"]["TotalPower_kW"]
        self._load_mean = float(load_stats["mean"])
        self._load_std = float(load_stats["std"])

        # ===== Load ERA5 =====
        npz = np.load(self.era5_path)
        era5_raw_hourly = npz["weather_data"].astype(np.float32)
        era5_dates_hourly = pd.to_datetime(npz["weather_dates"])

        self._latitudes = npz["latitudes"].astype(np.float32)
        self._longitudes = npz["longitudes"].astype(np.float32)

        N_hourly, H, W, C = era5_raw_hourly.shape
        assert C == 5, f"Expected 5 context channels, got {C}"

        # ===== Load power data =====
        df_load = pd.read_csv(self.load_path, parse_dates=["time"])
        df_load = df_load.set_index("time").sort_index()

        load_series_15min = df_load["TotalPower_kW"].resample("15T").mean()

        # ERA5 is hourly, while load is 15-min.
        # For the start time, we still need both load and ERA5 to exist.
        file_min_date = max(
            era5_dates_hourly.min(),
            load_series_15min.index.min(),
        )

        # For the end time, do NOT clip to era5_dates_hourly.max().
        # Reason:
        #   ERA5 timestamp 2018-12-31 23:00 can validly cover
        #   2018-12-31 23:15 / 23:30 / 23:45 via forward fill.
        #
        # If we use min(era5_max, load_max), the dataset ends at 23:00,
        # and the final daily target 2018-12-31 becomes incomplete.
        file_max_date = load_series_15min.index.max()

        # Optional safety check:
        # the last ERA5 timestamp should not be earlier than the hour floor
        # of the last load timestamp.
        last_load_hour = file_max_date.floor("H")
        if era5_dates_hourly.max() < last_load_hour:
            raise ValueError(
                f"ERA5 data ends too early. "
                f"ERA5 max={era5_dates_hourly.max()}, "
                f"load max={file_max_date}, "
                f"required ERA5 hour={last_load_hour}."
            )


        split_config = split if split is not None else kwargs.get("split", None)

        if split_config is not None:
            date_range = split_config.get(train_val_test, None)
            if date_range is None:
                raise ValueError(
                    f"Split config provided, but key '{train_val_test}' is missing."
                )

            req_start = pd.to_datetime(date_range[0])
            req_end = pd.to_datetime(date_range[1])

            # If split end is exactly midnight, interpret it as the full day.
            # Example:
            #   2018-12-31 00:00:00 -> 2018-12-31 23:45:00
            if (
                req_end.hour == 0
                and req_end.minute == 0
                and req_end.second == 0
                and req_end.microsecond == 0
                and req_end.nanosecond == 0
            ):
                req_end_full = req_end + pd.Timedelta(days=1) - self._step_delta
            else:
                req_end_full = req_end

            # True forecast evaluation range.
            # For val/test, forecast_start must lie in this interval.
            self._forecast_eval_start = req_start
            self._forecast_eval_end = req_end_full

            print(
                f"✂️ [Dataset: {train_val_test.upper()}] "
                f"Forecast eval range: {req_start} -> {req_end_full}"
            )

            if is_eval_split:
                # For val/test, load seq_len history before split start.
                # This allows the first forecast date to be exactly req_start.
                lookback_delta = self._step_delta * self.seq_len
                data_req_start = req_start - lookback_delta
                data_req_end = req_end_full
            else:
                # For train, do not borrow data outside the training split.
                data_req_start = req_start
                data_req_end = req_end_full

            start_time = max(data_req_start, file_min_date)
            end_time = min(data_req_end, file_max_date)

            print(
                f"📦 [Dataset: {train_val_test.upper()}] "
                f"Actual loaded data range: {start_time} -> {end_time}"
            )

            if start_time > end_time:
                raise ValueError(
                    f"Invalid date range for {train_val_test}: "
                    f"Start ({start_time}) > End ({end_time}). "
                    f"Check YAML vs Data file dates."
                )
        else:
            print(
                f"⚠️ Warning: No 'split' config found. "
                f"Using FULL dataset for {train_val_test} (POTENTIAL LEAKAGE)."
            )
            start_time = file_min_date
            end_time = file_max_date

            self._forecast_eval_start = start_time
            self._forecast_eval_end = end_time

        master_index = pd.date_range(
            start=start_time,
            end=end_time,
            freq=self._freq_str,
        )

        if len(master_index) == 0:
            raise ValueError(
                f"Dataset is empty for {train_val_test}! Check split dates."
            )

        self._load_series = load_series_15min.reindex(master_index).astype(np.float32)

        era5_idx_df = pd.DataFrame(
            data={"idx": np.arange(N_hourly)},
            index=era5_dates_hourly,
        )

        era5_aligned_indices = era5_idx_df.reindex(master_index, method="ffill")

        valid_mask = (
            (~self._load_series.isna())
            & (~era5_aligned_indices["idx"].isna())
        )

        final_master_index = master_index[valid_mask]
        final_load_data = self._load_series.values[valid_mask]
        final_era5_indices = era5_aligned_indices["idx"].values[valid_mask].astype(int)

        self._context_dates = final_master_index
        self._load_series = final_load_data
        self._context_raw = era5_raw_hourly[final_era5_indices]

        print(
            f"✅ [Dataset: {train_val_test.upper()}] "
            f"Loaded {len(final_master_index)} steps."
        )

        # ===== Load mask =====
        if self.mask_path is not None:
            mask_arr = np.load(self.mask_path)
            if isinstance(mask_arr, np.lib.npyio.NpzFile):
                self._mask_hw = mask_arr["mask"].astype(np.float32)
            else:
                self._mask_hw = mask_arr.astype(np.float32)
        else:
            self._mask_hw = np.zeros((H, W), dtype=np.float32)

        self._N = self._context_raw.shape[0]
        self._H = H
        self._W = W

        # ===== Window generation logic =====
        if is_eval_split and self.day_ahead_eval:
            self._required_pred_len = self.eval_pred_len
        else:
            self._required_pred_len = self.pred_len

        # Required length controls sample generation.
        # For val/test day-ahead eval, this may be seq_len + 96 even if pred_len is larger.
        self._frames_required = self.seq_len + self._required_pred_len

        # Full target length kept for model compatibility.
        self._frames_total = self.seq_len + self.pred_len

        max_start = self._N - self._frames_required + 1

        print(
            f"🧩 [Dataset: {train_val_test.upper()}] "
            f"seq_len={self.seq_len}, label_len={self.label_len}, "
            f"pred_len={self.pred_len}, required_pred_len={self._required_pred_len}, "
            f"frames_required={self._frames_required}, frames_total={self._frames_total}"
        )

        if max_start <= 0:
            raise ValueError(
                f"Dataset too small for {train_val_test}. "
                f"Steps available: {self._N}, "
                f"Required: {self._frames_required}. "
                f"seq_len={self.seq_len}, pred_len={self.pred_len}, "
                f"required_pred_len={self._required_pred_len}. "
                f"Check date range."
            )

        start_indices: List[int] = []
        times = self._context_dates

        for s in range(max_start):
            t0 = times[s]

            forecast_index = s + self.seq_len
            required_end_index = s + self._frames_required - 1

            # Safety check.
            if required_end_index >= len(times):
                continue

            forecast_start = times[forecast_index]

            if is_eval_split:
                # For val/test, one sample per forecast day.
                # The forecast target day, not input start, must begin at 00:00.
                if not (forecast_start.hour == 0 and forecast_start.minute == 0):
                    continue

                # Only evaluate forecast dates inside the configured split range.
                if forecast_start < self._forecast_eval_start:
                    continue

                if forecast_start > self._forecast_eval_end:
                    continue

            else:
                # For train, keep the original dense sliding-window behavior.
                # No daily-only restriction.
                pass

            # Continuity check over the required range.
            tend_expected = t0 + self._step_delta * (self._frames_required - 1)
            tend_actual = times[required_end_index]

            if tend_actual != tend_expected:
                continue

            start_indices.append(s)

        if len(start_indices) == 0:
            raise ValueError(
                f"No valid windows found for {train_val_test}. "
                f"Check data continuity."
            )

        self._start_indices = start_indices

        print(
            f"✅ [Dataset: {train_val_test.upper()}] "
            f"Valid windows: {len(self._start_indices)}"
        )

        if is_eval_split:
            first_start = self._context_dates[self._start_indices[0]]
            last_start = self._context_dates[self._start_indices[-1]]

            first_forecast = self._context_dates[
                self._start_indices[0] + self.seq_len
            ]
            last_forecast = self._context_dates[
                self._start_indices[-1] + self.seq_len
            ]

            print(
                f"📅 [Dataset: {train_val_test.upper()}] "
                f"input_start: {first_start} -> {last_start}"
            )
            print(
                f"🎯 [Dataset: {train_val_test.upper()}] "
                f"forecast_start: {first_forecast} -> {last_forecast}"
            )

        self._coords = None
        self._elevation = None
        self._station_coords = None
        self._station_elevation = None

    def get_coords(self) -> np.ndarray:
        if self._coords is None:
            lat = 2.0 * ((self._latitudes + 90.0) / 180.0) - 1.0
            lon = 2.0 * ((self._longitudes + 180.0) / 360.0) - 1.0
            LAT, LON = np.meshgrid(lat, lon, indexing="ij")
            self._coords = np.stack([LAT, LON], axis=0).astype(np.float32)
        return self._coords

    def get_elevation(self) -> np.ndarray:
        if self._elevation is None:
            self._elevation = np.zeros((self._H, self._W), dtype=np.float32)
        return self._elevation

    def get_station_coords(self) -> torch.Tensor:
        if self._station_coords is None:
            lat_mean = float(self._latitudes.mean())
            lon_mean = float(self._longitudes.mean())
            lat_norm = 2.0 * ((lat_mean + 90.0) / 180.0) - 1.0
            lon_norm = 2.0 * ((lon_mean + 180.0) / 360.0) - 1.0
            arr = np.array([lat_norm, lon_norm], dtype=np.float32)[:, None, None]
            self._station_coords = torch.from_numpy(arr)
        return self._station_coords

    def get_station_elevation(self) -> torch.Tensor:
        if self._station_elevation is None:
            self._station_elevation = torch.zeros(1, dtype=torch.float32)
        return self._station_elevation

    def __len__(self) -> int:
        return len(self._start_indices)

    def _pad_1d_to_length(
        self,
        arr: np.ndarray,
        expected_len: int,
        pad_value: Optional[float] = None,
    ) -> np.ndarray:
        """
        Pad 1D array to expected_len using the last available value by default.
        """
        if len(arr) >= expected_len:
            return arr[:expected_len]

        if len(arr) == 0:
            raise ValueError("Cannot pad an empty array.")

        pad_len = expected_len - len(arr)

        if pad_value is None:
            pad_value = float(arr[-1])

        pad_values = np.full(
            shape=(pad_len,),
            fill_value=pad_value,
            dtype=arr.dtype,
        )

        return np.concatenate([arr, pad_values], axis=0)

    def __getitem__(self, idx: int) -> dict:
        start = self._start_indices[idx]

        x_begin_index_ctx = start
        x_end_index_ctx = x_begin_index_ctx + self.seq_len

        x_begin_index_ts = start
        x_end_index_ts = x_begin_index_ts + self.seq_len

        y_begin_index_ts = x_end_index_ts - self.label_len
        y_end_index_ts = y_begin_index_ts + self.label_len + self.pred_len

        if self.use_target:
            time_slice = self._context_dates[x_begin_index_ts:x_end_index_ts]
        else:
            time_slice = self._context_dates[
                x_begin_index_ts : x_end_index_ts + self.seq_len
            ]

        time_utc = pd.Series(time_slice)

        # ===== Load / target time series =====
        if self.use_target:
            ts_raw = self._load_series[x_begin_index_ts:x_end_index_ts]

            target_raw = self._load_series[y_begin_index_ts:y_end_index_ts]
            expected_target_len = self.label_len + self.pred_len

            # For val/test tail samples, the full target may not exist
            # if pred_len > required_pred_len.
            # Padding only keeps tensor shape compatible.
            # Metrics must use only the valid/effective horizon.
            if len(target_raw) < expected_target_len:
                target_raw = self._pad_1d_to_length(
                    arr=target_raw,
                    expected_len=expected_target_len,
                )

            target_prev_raw = self._load_series[x_begin_index_ts:x_end_index_ts]
        else:
            ts_raw = self._load_series[
                x_begin_index_ts : x_end_index_ts + self.seq_len
            ]
            target_raw = None
            target_prev_raw = None

        ts = (ts_raw - self._load_mean) / self._load_std
        ts = torch.from_numpy(ts.astype(np.float32)).unsqueeze(-1)

        if self.use_target:
            target = (target_raw - self._load_mean) / self._load_std
            target = torch.from_numpy(target.astype(np.float32)).unsqueeze(-1)

            target_previous = (target_prev_raw - self._load_mean) / self._load_std
            target_previous = torch.from_numpy(
                target_previous.astype(np.float32)
            ).unsqueeze(-1)

        # ===== Context data =====
        if self.use_target:
            ctx_raw = self._context_raw[x_begin_index_ctx:x_end_index_ctx]
        else:
            ctx_raw = self._context_raw[
                x_begin_index_ctx : x_end_index_ctx + self.seq_len
            ]

        T_ctx = ctx_raw.shape[0]

        ctx_raw = np.nan_to_num(ctx_raw, nan=0.0)

        ocean = self._mask_hw == 1
        for c in range(5):
            ctx_raw[:, ocean, c] = self._ctx_mean[c]

        ctx_norm = (ctx_raw - self._ctx_mean) / self._ctx_std
        ctx_norm = np.transpose(ctx_norm, (0, 3, 1, 2))

        ctx_diff = ctx_norm[1:, :4] - ctx_norm[:-1, :4]
        zero_frame = np.zeros_like(ctx_diff[0:1])
        optflow = np.concatenate([zero_frame, ctx_diff], axis=0)

        land_mask = (self._mask_hw == 0).astype(np.float32)
        mask_t = np.broadcast_to(land_mask, (T_ctx, self._H, self._W))
        mask_t = mask_t[:, None, :, :]

        context_data = torch.from_numpy(ctx_norm)
        optflow_data = torch.from_numpy(optflow)

        coords = torch.from_numpy(self.get_coords())
        elevation = torch.from_numpy(self.get_elevation())
        station_coords = self.get_station_coords()
        station_elevation_scalar = self.get_station_elevation()
        station_elevation = station_elevation_scalar.unsqueeze(0)

        elevation = (elevation - elevation.mean()) / (elevation.std() + 1e-6)

        if self.image_size is not None:
            context_data = F.interpolate(
                context_data,
                size=self.image_size,
                mode="bilinear",
                align_corners=True,
            )
            coords = F.interpolate(
                coords.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=True,
            ).squeeze(0)
            elevation = F.interpolate(
                elevation.unsqueeze(0).unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=True,
            ).squeeze()

        H, W = context_data.shape[-2:]

        months = torch.from_numpy(
            time_utc.dt.month.values.astype(np.float32)
        )[(...,) + (None,) * 3].repeat(1, 1, H, W)

        days = torch.from_numpy(
            time_utc.dt.day.values.astype(np.float32)
        )[(...,) + (None,) * 3].repeat(1, 1, H, W)

        hours = torch.from_numpy(
            time_utc.dt.hour.values.astype(np.float32)
        )[(...,) + (None,) * 3].repeat(1, 1, H, W)

        minutes = torch.from_numpy(
            time_utc.dt.minute.values.astype(np.float32)
        )[(...,) + (None,) * 3].repeat(1, 1, H, W)

        time_coords = torch.cat([months, days, hours, minutes], dim=1)

        # timestamp = input window start
        t_start = time_slice[0]
        timestamp_ns = t_start.value

        # forecast_timestamp = actual forecast target start
        forecast_start_time = self._context_dates[x_end_index_ts]
        forecast_timestamp_ns = forecast_start_time.value

        return_tensors = {
            "context": context_data,
            "timeseries": ts,
            "time_coordinates": time_coords,
            "timestamp": torch.tensor(timestamp_ns, dtype=torch.int64),
            "forecast_timestamp": torch.tensor(
                forecast_timestamp_ns,
                dtype=torch.int64,
            ),
        }

        if self.use_target:
            return_tensors["target"] = target
            return_tensors["target_previous"] = target_previous

        return return_tensors
