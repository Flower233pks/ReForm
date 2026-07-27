import json
from typing import List, Tuple, Optional, Dict, Any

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
        
        file_min_date = max(era5_dates_hourly.min(), load_series_15min.index.min())
        file_max_date = min(era5_dates_hourly.max(), load_series_15min.index.max())

        if split_config is not None:
            date_range = split_config.get(train_val_test, None)
            if date_range is None:
                raise ValueError(f"Split config provided, but key '{train_val_test}' is missing.")
            
            req_start = pd.to_datetime(date_range[0])
            req_end = pd.to_datetime(date_range[1])
            
            start_time = max(req_start, file_min_date)
            end_time = min(req_end, file_max_date)
            
            if start_time > end_time:
                raise ValueError(f"Invalid date range for {train_val_test}: Start ({start_time}) > End ({end_time}).")
        else:
            start_time = file_min_date
            end_time = file_max_date
        
        master_index = pd.date_range(start=start_time, end=end_time, freq="15T")
        
        if len(master_index) == 0:
            raise ValueError(f"Dataset is empty for {train_val_test}! Check split dates.")

        load_aligned = load_series_15min.reindex(master_index)

        era5_idx_map = pd.Series(np.arange(N_hourly), index=era5_dates_hourly)
        era5_indices_aligned = era5_idx_map.reindex(master_index, method="ffill")

        valid_mask = (~load_aligned.isna()) & (~era5_indices_aligned.isna())
        
        final_index = master_index[valid_mask]
        final_load = load_aligned.values[valid_mask].astype(np.float32)
        final_era5_idx = era5_indices_aligned.values[valid_mask].astype(int)

        self._context_raw = era5_raw_hourly[final_era5_idx] 
        self._context_dates = final_index
        self._load_series = final_load

        self._N = self._context_raw.shape[0]
        self._H = H
        self._W = W
        
        self._frames_total = self.seq_len + self.pred_len
        max_start = self._N - self._frames_total + 1
        
        if max_start <= 0:
            raise ValueError(
                f"Dataset too small for {train_val_test}. Steps available: {self._N}, "
                f"Required: {self._frames_total}. Check date range."
            )

        times = self._context_dates
        start_indices: List[int] = []
        step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)

        for s in range(max_start):
            t0 = times[s]

            # 核心修复：只有 Val 和 Test 强制 00:00 对齐，Train 密集滑动
            if self.train_val_test in ["val", "valid", "test"]:
                if not (t0.hour == 0 and t0.minute == 0):
                    continue

            tend_expected = t0 + step_delta * (self._frames_total - 1)
            tend_actual = times[s + self._frames_total - 1]
            if tend_actual != tend_expected:
                continue

            start_indices.append(s)

        if len(start_indices) == 0:
            raise ValueError(
                f"No valid windows found for {train_val_test}. Check data continuity."
            )

        self._start_indices = start_indices

        self._coords: Optional[np.ndarray] = None
        self._station_coords: Optional[torch.Tensor] = None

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

        ec_raw_past = self._context_raw[x_begin_index_ctx + self.pred_len : x_end_index_ctx]
        ec_raw_future = self._context_raw[x_end_index_ctx : x_end_index_ctx + self.pred_len]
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

        # 提取时间戳，供 Pl3Modal 记录 Daily MAPE 使用
        t_start = self._context_dates[x_begin_index_ctx]
        timestamp_ns = t_start.value

        return_tensors = {
            "ts_input": ts,
            "stl_input": stl_input,
            "ec_input": ec_input,
            "ts_time": time_coords,
            "timestamp": torch.tensor(timestamp_ns, dtype=torch.int64),
        }

        if self.use_target:
            return_tensors["ts_target"] = target

        return return_tensors
