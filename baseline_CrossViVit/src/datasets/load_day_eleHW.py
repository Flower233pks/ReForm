import json
import os
from typing import List, Tuple, Union, Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class ERA5LoadDataset(Dataset):
    """
    Power load + ERA5_land version of ERA5LoadDataset.
    
    MODIFIED VERSION:
    - Supports .npz (Legacy) OR .npy + .csv (New format).
    - Base resolution: 15 minutes (96 steps/day).
    - Supports explicit 'split' configuration for Train/Val/Test isolation.
    """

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
        split: Optional[Dict[str, List[str]]] = None,  # <--- ✅ 新增 split 参数
        **kwargs,
    ) -> None:
        """
        Parameters
        ----------
        seq_len : int
            Input sequence length in 15-minute steps.
        """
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
        self.train_val_test = train_val_test # 记录模式

        # ======================
        # 1. Read Stats
        # ======================
        with open(self.stats_path, "r") as fp:
            stats = json.load(fp)

        ctx_meta = stats["CONTEXT"]
        self._ctx_mean = np.asarray(ctx_meta["mean"], dtype=np.float32)  # (5,)
        self._ctx_std = np.asarray(ctx_meta["std"], dtype=np.float32)    # (5,)

        load_stats = stats["LOAD"]["OT"]
        self._load_mean = float(load_stats["mean"])
        self._load_std = float(load_stats["std"])

        self._ctx_resolution_min = 15
        self._freq_str = "15T"

        # ======================
        # 2. Read ERA5_land (Modified for .npy support)
        # ======================
        # 逻辑：如果是 .npz 保持原样；如果是 .npy，则推断 dates.csv 和 lat/lon.npy
        if self.era5_path.endswith(".npz"):
            npz = np.load(self.era5_path)
            era5_raw_hourly = npz["weather_data"].astype(np.float32)
            era5_dates_hourly = pd.to_datetime(npz["weather_dates"])
            self._latitudes = npz["latitudes"].astype(np.float32)
            self._longitudes = npz["longitudes"].astype(np.float32)
        else:
            # 假设 era5_path 指向 "JB_weather_data.npy"
            era5_raw_hourly = np.load(self.era5_path).astype(np.float32)

            if era5_raw_hourly.ndim == 4:
                _, d1, d2, d3 = era5_raw_hourly.shape
                if d1 < d2 and d1 < d3: 
                    print(f"🔄 Detected (T, C, H, W) format {era5_raw_hourly.shape}, transposing to (T, H, W, C)...")
                    era5_raw_hourly = era5_raw_hourly.transpose(0, 2, 3, 1)
            
            base_dir = os.path.dirname(self.era5_path)
            fname = os.path.basename(self.era5_path)
            
            # 1. 推断 Dates 文件路径
            if "data.npy" in fname:
                dates_fname = fname.replace("data.npy", "dates.csv")
            else:
                dates_fname = fname.replace(".npy", "_dates.csv") # Fallback
            
            dates_path = os.path.join(base_dir, dates_fname)
            
            if os.path.exists(dates_path):
                df_dates = pd.read_csv(dates_path, index_col=0)
                era5_dates_hourly = pd.to_datetime(df_dates["date"])
            else:
                dates_path_npy = dates_path.replace(".csv", ".npy")
                if os.path.exists(dates_path_npy):
                    era5_dates_hourly = pd.to_datetime(np.load(dates_path_npy))
                else:
                    raise FileNotFoundError(f"❌ 找不到日期文件，期望路径: {dates_path}")

            # 2. 推断 Lat/Lon 文件
            lat_path = os.path.join(base_dir, "latitudes.npy")
            lon_path = os.path.join(base_dir, "longitudes.npy")
            
            if os.path.exists(lat_path) and os.path.exists(lon_path):
                self._latitudes = np.load(lat_path).astype(np.float32)
                self._longitudes = np.load(lon_path).astype(np.float32)
            else:
                print(f"⚠️ Warning: Lat/Lon npy files not found in {base_dir}. Using zeros.")
                _, H, W, _ = era5_raw_hourly.shape
                self._latitudes = np.zeros(H, dtype=np.float32)
                self._longitudes = np.zeros(W, dtype=np.float32)

        N_hourly, H, W, C = era5_raw_hourly.shape

        # ======================
        # 3. Read Load CSV (Source: 15min)
        # ======================
        df_load = pd.read_csv(self.load_path, parse_dates=["date"])
        df_load = df_load.set_index("date").sort_index()
        
        load_series_15min = df_load["OT"].resample("15T").mean()

        # ======================
        # 4. Align & Upsample (Fixed Split Logic)
        # ======================
        
        # --- 🛠️ FIX START: 处理 Split 逻辑 ---
        # 优先使用显式参数，否则尝试从 kwargs 获取
        split_config = split if split is not None else kwargs.get("split", None)
        
        # 文件物理时间范围
        file_min_date = max(era5_dates_hourly.min(), load_series_15min.index.min())
        file_max_date = min(era5_dates_hourly.max(), load_series_15min.index.max())

        if split_config is not None:
            # 获取 YAML 配置的日期范围
            date_range = split_config.get(train_val_test, None)
            if date_range is None:
                raise ValueError(f"Split config provided, but key '{train_val_test}' is missing.")
            
            req_start = pd.to_datetime(date_range[0])
            req_end = pd.to_datetime(date_range[1])
            
            print(f"✂️ [Dataset: {train_val_test.upper()}] Config: {req_start} -> {req_end}")
            
            # 取交集：配置范围 vs 文件物理范围
            start_time = max(req_start, file_min_date)
            end_time = min(req_end, file_max_date)
            
            if start_time > end_time:
                raise ValueError(f"Invalid date range for {train_val_test}: Start ({start_time}) > End ({end_time}). Check YAML vs Data file dates.")
        else:
            print(f"⚠️ Warning: No 'split' config found. Using FULL dataset for {train_val_test} (POTENTIAL LEAKAGE).")
            start_time = file_min_date
            end_time = file_max_date
        # --- 🛠️ FIX END ---
        
        # 生成 Master Index
        master_index = pd.date_range(start=start_time, end=end_time, freq="15T")
        
        if len(master_index) == 0:
             raise ValueError(f"Dataset is empty for {train_val_test}! Check split dates.")

        self._load_series = load_series_15min.reindex(master_index).astype(np.float32)
        
        era5_idx_df = pd.DataFrame(
            data={"idx": np.arange(N_hourly)}, 
            index=era5_dates_hourly
        )
        
        era5_aligned_indices = era5_idx_df.reindex(master_index, method="ffill")
        
        valid_mask = (~self._load_series.isna()) & (~era5_aligned_indices["idx"].isna())
        
        final_master_index = master_index[valid_mask]
        final_load_data = self._load_series.values[valid_mask]
        final_era5_indices = era5_aligned_indices["idx"].values[valid_mask].astype(int)
        
        self._context_dates = final_master_index
        self._load_series = final_load_data
        
        self._context_raw = era5_raw_hourly[final_era5_indices]
        
        print(f"✅ [Dataset: {train_val_test.upper()}] Loaded {len(final_master_index)} steps.")

        # ======================
        # 5. Mask & Dimensions
        # ======================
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

        # ======================
        # 6. Calculate Start Indices (MODIFIED LOGIC)
        # ======================
        self._frames_total = self.seq_len + self.pred_len
        max_start = self._N - self._frames_total + 1
        
        if max_start <= 0:
            raise ValueError(
                f"Dataset too small for {train_val_test}. Steps available: {self._N}, "
                f"Required: {self._frames_total}. Check date range."
            )

        start_indices: List[int] = []
        step_delta = pd.Timedelta(minutes=self._ctx_resolution_min)
        
        times = self._context_dates
        
        for s in range(max_start):
            t0 = times[s]

            # --- 🛠️ MODIFICATION START ---
            # Logic: 
            # 1. If TEST mode: STRICTLY align to 00:00 (Whole day history, Whole day pred).
            # 2. If TRAIN/VAL mode: Standard sliding window (every 15 mins) to maximize data.
            
            if self.train_val_test == "test":
                # Only accept windows starting at 00:00:00
                if not (t0.hour == 0 and t0.minute == 0):
                    continue
            # Else (train/val): Do nothing, accept all valid sliding windows
            
            # --- 🛠️ MODIFICATION END ---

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

        # Lazy variables
        self._coords = None
        self._elevation = None
        self._station_coords = None
        self._station_elevation = None

    # ... (Rest of the class remains exactly the same) ...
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

        if self.use_target:
            ts_raw = self._load_series[x_begin_index_ts:x_end_index_ts]
            target_raw = self._load_series[y_begin_index_ts:y_end_index_ts]
            target_prev_raw = self._load_series[x_begin_index_ts:x_end_index_ts]
        else:
            ts_raw = self._load_series[x_begin_index_ts : x_end_index_ts + self.seq_len]
            target_raw = None
            target_prev_raw = None

        ts = (ts_raw - self._load_mean) / self._load_std
        ts = torch.from_numpy(ts.astype(np.float32)).unsqueeze(-1)

        if self.use_target:
            target = (target_raw - self._load_mean) / self._load_std
            target = torch.from_numpy(target.astype(np.float32)).unsqueeze(-1)
            target_previous = (target_prev_raw - self._load_mean) / self._load_std
            target_previous = torch.from_numpy(target_previous.astype(np.float32)).unsqueeze(-1)

        if self.use_target:
            ctx_raw = self._context_raw[x_begin_index_ctx:x_end_index_ctx]
        else:
            ctx_raw = self._context_raw[x_begin_index_ctx : x_end_index_ctx + self.seq_len]

        # T_ctx = ctx_raw.shape[0] # Unused variable

        ctx_raw = np.nan_to_num(ctx_raw, nan=0.0)

        ocean = self._mask_hw == 1
        for c in range(ctx_raw.shape[-1]): # Safety for variable channels
            ctx_raw[:, ocean, c] = self._ctx_mean[c]

        ctx_norm = (ctx_raw - self._ctx_mean) / self._ctx_std
        ctx_norm = np.transpose(ctx_norm, (0, 3, 1, 2))

        # Optical Flow Calculation (Specific to this file)
        ctx_diff = ctx_norm[1:, :4] - ctx_norm[:-1, :4]
        zero_frame = np.zeros_like(ctx_diff[0:1])
        # optflow = np.concatenate([zero_frame, ctx_diff], axis=0) # Calculated but not returned in dict?

        context_data = torch.from_numpy(ctx_norm)

        coords = torch.from_numpy(self.get_coords())
        elevation = torch.from_numpy(self.get_elevation())
        
        elevation = (elevation - elevation.mean()) / (elevation.std() + 1e-6)

        if self.image_size is not None:
            context_data = F.interpolate(context_data, size=self.image_size, mode="bilinear", align_corners=True)
            coords = F.interpolate(coords.unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=True).squeeze(0)
            elevation = F.interpolate(elevation.unsqueeze(0).unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=True).squeeze()

        H, W = context_data.shape[-2:]
        months = torch.from_numpy(time_utc.dt.month.values.astype(np.float32))[(...,) + (None,) * 3].repeat(1, 1, H, W)
        days = torch.from_numpy(time_utc.dt.day.values.astype(np.float32))[(...,) + (None,) * 3].repeat(1, 1, H, W)
        hours = torch.from_numpy(time_utc.dt.hour.values.astype(np.float32))[(...,) + (None,) * 3].repeat(1, 1, H, W)
        minutes = torch.from_numpy(time_utc.dt.minute.values.astype(np.float32))[(...,) + (None,) * 3].repeat(1, 1, H, W)

        t_start = time_slice[0]
        timestamp_ns = t_start.value 

        time_coords = torch.cat([months, days, hours, minutes], dim=1)

        return_tensors = {
            "context": context_data,
            "timeseries": ts,
            "time_coordinates": time_coords,
            "timestamp": torch.tensor(timestamp_ns, dtype=torch.int64),
        }
        if self.use_target:
            return_tensors["target"] = target
            return_tensors["target_previous"] = target_previous

        return return_tensors
