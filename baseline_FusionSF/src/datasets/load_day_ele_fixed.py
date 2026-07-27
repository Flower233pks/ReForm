import json
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import torch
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
        **kwargs,
    ) -> None:
        super().__init__()

        self.era5_path = era5_path
        self.load_path = load_path
        self.stats_path = stats_path
        self.mask_path = mask_path
        self.use_target = use_target
        self.image_size = tuple(image_size) if image_size is not None else None
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.train_val_test = train_val_test

        with open(self.stats_path, "r") as fp:
            stats = json.load(fp)

        ctx_meta = stats["CONTEXT"]
        self._ctx_mean = np.asarray(ctx_meta["mean"], dtype=np.float32)
        self._ctx_std = np.asarray(ctx_meta["std"], dtype=np.float32)

        load_stats = stats["LOAD"]["TotalPower_kW"]
        self._load_mean = float(load_stats["mean"])
        self._load_std = float(load_stats["std"])

        self._ctx_resolution_min = 15
        self._freq_str = "15T"

        npz = np.load(self.era5_path)
        era5_raw_hourly = npz["weather_data"].astype(np.float32)
        era5_dates_hourly = pd.to_datetime(npz["weather_dates"])

        self._latitudes = npz["latitudes"].astype(np.float32)
        self._longitudes = npz["longitudes"].astype(np.float32)

        N_hourly, H, W, C = era5_raw_hourly.shape
        assert C == 5, f"Expected 5 context channels, got {C}"

        if self.mask_path is not None:
            mask_arr = np.load(self.mask_path)
            if isinstance(mask_arr, np.lib.npyio.NpzFile):
                self._mask_hw = mask_arr["mask"].astype(np.float32)
            else:
                self._mask_hw = mask_arr.astype(np.float32)
        else:
            self._mask_hw = np.zeros((H, W), dtype=np.float32)

        df_load = pd.read_csv(self.load_path, parse_dates=["time"])
        df_load = df_load.set_index("time").sort_index()

        load_series_15min = df_load["TotalPower_kW"].resample("15T").mean()

        split_config = split if split is not None else kwargs.get("split", None)

        era5_min_time = pd.to_datetime(era5_dates_hourly.min())
        era5_max_time = pd.to_datetime(era5_dates_hourly.max())

        load_min_time = pd.to_datetime(load_series_15min.index.min())
        load_max_time = pd.to_datetime(load_series_15min.index.max())

        # ERA5 是 hourly，后续会用 ffill 对齐到 15min。
        # 因此一个 ERA5 小时时刻 HH:00 可以覆盖：
        # HH:00, HH:15, HH:30, HH:45。
        era5_effective_min_time = era5_min_time
        era5_effective_max_time = era5_max_time + pd.Timedelta(
            minutes=60 - self._ctx_resolution_min
        )

        file_min_time = max(
            era5_effective_min_time,
            load_min_time,
        )
        file_max_time = min(
            era5_effective_max_time,
            load_max_time,
        )

        print(
            f"[ERA5LoadDataset] file coverage: "
            f"era5_raw=[{era5_min_time}, {era5_max_time}], "
            f"era5_effective=[{era5_effective_min_time}, {era5_effective_max_time}], "
            f"load=[{load_min_time}, {load_max_time}], "
            f"intersection=[{file_min_time}, {file_max_time}]"
        )


        step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)

        def _parse_split_start(x):
            return pd.to_datetime(x)

        def _parse_split_end_inclusive(x):
            ts = pd.to_datetime(x)

            # 如果只给日期，例如 "2018-12-31"，
            # 则解释为当天最后一个 15min 点。
            if ts == ts.normalize():
                return ts + pd.Timedelta(days=1) - step_delta

            return ts

        if split_config is not None:
            date_range = split_config.get(train_val_test, None)
            if date_range is None:
                raise ValueError(
                    f"Split config provided, but key '{train_val_test}' is missing."
                )

            target_start_time = _parse_split_start(date_range[0])
            target_end_time = _parse_split_end_inclusive(date_range[1])

            if self.train_val_test in ["val", "valid", "test"]:
                # val/test 的 split 表示 forecast target 的评估范围。
                # 为了预测 target_start_time，需要额外加载它之前的 seq_len 个历史点。
                data_start_time = target_start_time - step_delta * self.seq_len
                data_end_time = target_end_time

                required_start_time = data_start_time
                required_end_time = data_end_time

                if required_start_time < file_min_time or required_end_time > file_max_time:
                    raise ValueError(
                        f"Requested {train_val_test} range is not fully covered by files. "
                        f"requested_data=[{required_start_time}, {required_end_time}], "
                        f"available=[{file_min_time}, {file_max_time}], "
                        f"target=[{target_start_time}, {target_end_time}], "
                        f"seq_len={self.seq_len}, pred_len={self.pred_len}"
                    )

                start_time = required_start_time
                end_time = required_end_time

            else:
                # train 的 split 表示训练数据可用范围。
                # 如果 split end 是日期，则已经被解释为当天 23:45。
                start_time = max(target_start_time, file_min_time)
                end_time = min(target_end_time, file_max_time)

                if start_time > end_time:
                    raise ValueError(
                        f"Invalid date range for {train_val_test}: "
                        f"Start ({start_time}) > End ({end_time})."
                    )

        else:
            target_start_time = file_min_time
            target_end_time = file_max_time
            start_time = file_min_time
            end_time = file_max_time


        master_index = pd.date_range(
            start=start_time,
            end=end_time,
            freq=self._freq_str,
        )

        if len(master_index) == 0:
            raise ValueError(
                f"Dataset is empty for {train_val_test}! Check split dates."
            )

        load_aligned = load_series_15min.reindex(master_index)

        era5_idx_map = pd.Series(
            np.arange(N_hourly),
            index=pd.DatetimeIndex(era5_dates_hourly),
        )
        era5_indices_aligned = era5_idx_map.reindex(master_index, method="ffill")

        valid_mask = (~load_aligned.isna()) & (~era5_indices_aligned.isna())

        final_index = master_index[valid_mask]
        final_load = load_aligned.values[valid_mask].astype(np.float32)
        final_era5_idx = era5_indices_aligned.values[valid_mask].astype(int)

        self._context_raw = era5_raw_hourly[final_era5_idx]
        self._context_dates = pd.DatetimeIndex(final_index)
        self._load_series = final_load

        self._N = self._context_raw.shape[0]
        self._H = H
        self._W = W

        self._frames_total = self.seq_len + self.pred_len

        if self.train_val_test in ["val", "valid", "test"]:
            target_start_time = pd.to_datetime(date_range[0])
            target_end_time = pd.to_datetime(date_range[1])

            start_indices: List[int] = []
            step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)

            date_to_pos = {
                t: i for i, t in enumerate(pd.DatetimeIndex(self._context_dates))
            }

            forecast_dates = pd.date_range(
                start=target_start_time,
                end=target_end_time,
                freq="D",
            )

            for forecast_date in forecast_dates:
                forecast_start_time = pd.Timestamp(forecast_date).normalize()
                input_start_time = forecast_start_time - step_delta * self.seq_len
                input_end_time = forecast_start_time - step_delta
                target_end_time_i = (
                    forecast_start_time
                    + step_delta * self.pred_len
                    - step_delta
                )

                if input_start_time not in date_to_pos:
                    continue

                start = date_to_pos[input_start_time]

                expected_full_index = pd.date_range(
                    start=input_start_time,
                    end=target_end_time_i,
                    freq=self._freq_str,
                )

                actual_full_index = self._context_dates[
                    start:start + self._frames_total
                ]

                if len(actual_full_index) != self._frames_total:
                    continue

                if not actual_full_index.equals(expected_full_index):
                    continue

                if actual_full_index[self.seq_len] != forecast_start_time:
                    continue

                if actual_full_index[self.seq_len - 1] != input_end_time:
                    continue

                start_indices.append(start)

            if len(start_indices) == 0:
                raise ValueError(
                    f"No valid windows found for {train_val_test}. "
                    f"Check data continuity and split range."
                )

            self._start_indices = start_indices

        else:
            max_start = self._N - self._frames_total + 1

            if max_start <= 0:
                raise ValueError(
                    f"Dataset too small for {train_val_test}. "
                    f"Steps available: {self._N}, "
                    f"Required: {self._frames_total}. Check date range."
                )

            times = self._context_dates
            start_indices: List[int] = []
            step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)

            for s in range(max_start):
                t0 = times[s]

                tend_expected = t0 + step_delta * (self._frames_total - 1)
                tend_actual = times[s + self._frames_total - 1]

                if tend_actual != tend_expected:
                    continue

                start_indices.append(s)

            if len(start_indices) == 0:
                raise ValueError(
                    f"No valid windows found for {train_val_test}. "
                    f"Check data continuity."
                )

            self._start_indices = start_indices

        self._forecast_timestamps = []
        self._input_timestamps = []

        for start in self._start_indices:
            input_timestamp = self._context_dates[start]
            forecast_timestamp = self._context_dates[start + self.seq_len]

            self._input_timestamps.append(input_timestamp)
            self._forecast_timestamps.append(forecast_timestamp)

        self._coords: Optional[np.ndarray] = None
        self._station_coords: Optional[torch.Tensor] = None

        print(
            f"[ERA5LoadDataset] split={self.train_val_test}, "
            f"N_steps={self._N}, "
            f"num_windows={len(self._start_indices)}, "
            f"first_input={self._input_timestamps[0]}, "
            f"last_input={self._input_timestamps[-1]}, "
            f"first_forecast={self._forecast_timestamps[0]}, "
            f"last_forecast={self._forecast_timestamps[-1]}"
        )

    def get_coords(self) -> np.ndarray:
        if self._coords is None:
            lat = 2.0 * ((self._latitudes + 90.0) / 180.0) - 1.0
            lon = 2.0 * ((self._longitudes + 180.0) / 360.0) - 1.0
            LAT, LON = np.meshgrid(lat, lon, indexing="ij")
            self._coords = np.stack([LAT, LON], axis=0).astype(np.float32)
        return self._coords

    def get_station_coords(self) -> torch.Tensor:
        if self._station_coords is None:
            lat_mean = float(self._latitudes.mean())
            lon_mean = float(self._longitudes.mean())
            lat_norm = 2.0 * ((lat_mean + 90.0) / 180.0) - 1.0
            lon_norm = 2.0 * ((lon_mean + 180.0) / 360.0) - 1.0
            arr = np.array([lat_norm, lon_norm], dtype=np.float32)[:, None, None]
            self._station_coords = torch.from_numpy(arr)
        return self._station_coords

    def get_time_coordinates(self, time_index: pd.DatetimeIndex) -> torch.Tensor:
        months = np.array([t.month for t in time_index], dtype=np.float32) / 12.0
        days = np.array([t.day for t in time_index], dtype=np.float32) / 31.0
        hours = np.array([t.hour for t in time_index], dtype=np.float32) / 24.0

        feats = np.stack([months, days, hours], axis=1)
        feats = feats[:, :, None, None]
        feats = np.tile(feats, (1, 1, self._H, self._W))

        return torch.from_numpy(feats.astype(np.float32))

    def __len__(self) -> int:
        return len(self._start_indices)

    def __getitem__(self, idx: int) -> dict:
        start = self._start_indices[idx]

        x_begin_index_ctx = start
        x_end_index_ctx = x_begin_index_ctx + self.seq_len

        x_begin_index_ts = start
        x_end_index_ts = x_begin_index_ts + self.seq_len

        y_begin_index_ts = x_end_index_ts
        y_end_index_ts = y_begin_index_ts + self.pred_len

        ts_raw = self._load_series[x_begin_index_ts:x_end_index_ts]
        ts = (ts_raw - self._load_mean) / self._load_std
        ts = torch.from_numpy(ts.astype(np.float32)).unsqueeze(-1)

        target_raw = self._load_series[y_begin_index_ts:y_end_index_ts]
        target = (target_raw - self._load_mean) / self._load_std
        target = torch.from_numpy(target.astype(np.float32))

        ctx_raw = self._context_raw[x_begin_index_ctx:x_end_index_ctx]
        ctx_raw = np.nan_to_num(ctx_raw, nan=0.0)

        ocean = self._mask_hw == 1
        ctx_raw[:, ocean, :] = self._ctx_mean

        ctx_norm = (ctx_raw - self._ctx_mean) / self._ctx_std

        land_mask = (self._mask_hw == 0).astype(np.float32)
        mask_t = np.broadcast_to(land_mask, (ctx_norm.shape[0], self._H, self._W))
        mask_t = mask_t[:, None, :, :]

        ctx_norm_chw = np.transpose(ctx_norm, (0, 3, 1, 2))
        stl_input = torch.from_numpy(ctx_norm_chw.astype(np.float32))

        ec_raw_past = self._context_raw[
            x_begin_index_ctx + self.pred_len:x_end_index_ctx
        ]
        ec_raw_future = self._context_raw[
            x_end_index_ctx:x_end_index_ctx + self.pred_len
        ]
        ec_raw = np.concatenate([ec_raw_past, ec_raw_future], axis=0)

        ocean = self._mask_hw == 1
        mask_4d = ocean[None, :, :, None]

        ec_raw_masked = np.where(mask_4d, np.nan, ec_raw)
        ec_mean_hw = np.nanmean(ec_raw_masked, axis=(1, 2))
        ec_mean_hw = np.nan_to_num(ec_mean_hw, nan=0.0)

        ec_norm = (ec_mean_hw - self._ctx_mean) / self._ctx_std
        ec_input = torch.from_numpy(ec_norm.astype(np.float32))

        time_index = self._context_dates[x_begin_index_ctx:x_end_index_ctx]
        time_coords = self.get_time_coordinates(time_index)

        input_timestamp = self._context_dates[x_begin_index_ctx]
        forecast_timestamp = self._context_dates[y_begin_index_ts]

        input_timestamp_ns = input_timestamp.value
        forecast_timestamp_ns = forecast_timestamp.value

        return_tensors = {
            "ts_input": ts,
            "stl_input": stl_input,
            "ec_input": ec_input,
            "ts_time": time_coords,
            "timestamp": torch.tensor(input_timestamp_ns, dtype=torch.int64),
            "forecast_timestamp": torch.tensor(
                forecast_timestamp_ns,
                dtype=torch.int64,
            ),
        }

        if self.use_target:
            return_tensors["ts_target"] = target

        return return_tensors
