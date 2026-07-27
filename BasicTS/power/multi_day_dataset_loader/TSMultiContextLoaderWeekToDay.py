import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple


class MyPowerDataset(Dataset):
    """
    Stage 2 dataset for CalendarResidualELC

    - inputs: [input_len, 1, 1]
    - target: [output_len, 1, 1]
    - history_grid_weather: [input_len // 4, C, H, W]
    - future_grid_weather: [output_len // 4, C, H, W]
    - context_vec: [9]
    - group_id: scalar int
    - date: anchor date
    - context_calendar: context
    """

    def __init__(
        self,
        mode: str,
        ts_path: str,
        calendar_path: Optional[str] = None,
        ctx_path: Optional[str] = None,
        train_val_test_ratio: Tuple[float, float, float] = (0.7, 0.1, 0.2),
        input_len: int = 672,
        output_len: int = 160,
        pure_ts: bool = False,
        logger=None,
        steps_per_day: int = 96,
        ctx_mean: Optional[np.ndarray] = None,
        ctx_std: Optional[np.ndarray] = None,
        holiday_distance_clip: int = 30,
        **kwargs
    ):
        super().__init__()
        assert mode in ("train", "valid", "test")

        self.mode = mode
        self.in_len = int(input_len)
        self.out_len = int(output_len)
        self.logger = logger
        self.steps_per_day = int(steps_per_day)
        self.holiday_distance_clip = int(holiday_distance_clip)

        self.stride = 1 if mode == "train" else self.steps_per_day

        self.pure_ts = pure_ts
        self.ts_path = ts_path
        self.ctx_path = ctx_path

        self.weather_input_len = self.in_len // 4
        self.weather_output_len = self.out_len // 4

        # ---------------- 1. Load time series ----------------
        df = (
            pd.read_csv(self.ts_path, parse_dates=["time"])
            .sort_values("time")
            .set_index("time")
            .asfreq("15min")
        )

        series = (
            df["TotalPower_kW"]
            .replace(0, np.nan)
            .interpolate(method="time", limit_direction="both")
            .ffill()
            .bfill()
            .astype(np.float32)
            .values
        )

        n_total = len(series)
        sdp = self.steps_per_day
        total_days = n_total // sdp

        usable_steps = total_days * sdp
        series = series[:usable_steps]
        full_index = df.index[:usable_steps]

        tr_ratio, va_ratio, te_ratio = train_val_test_ratio

        tr_days = int(total_days * tr_ratio)
        va_days = int(total_days * (tr_ratio + va_ratio))

        tr_days = max(1, tr_days)
        va_days = max(tr_days + 1, va_days)

        tr_end = tr_days * sdp
        va_end = va_days * sdp

        if mode == "train":
            start_idx = 0
            end_idx = tr_end
        elif mode == "valid":
            start_idx = max(0, tr_end - self.in_len)
            end_idx = va_end
        else:  # test
            start_idx = max(0, va_end - self.in_len)
            end_idx = usable_steps

        self.start_idx = start_idx
        self.data = series[start_idx:end_idx]
        self.dates = full_index[start_idx:end_idx]

        # ---------------- 3. Weather normalization stats ----------------
        self.ctx_mean = None
        self.ctx_std = None
        if ctx_mean is not None and ctx_std is not None:
            ctx_mean = np.asarray(ctx_mean, dtype=np.float32)
            ctx_std = np.asarray(ctx_std, dtype=np.float32)
            ctx_std = np.where(ctx_std == 0, 1.0, ctx_std)
            self.ctx_mean = ctx_mean
            self.ctx_std = ctx_std

        # ---------------- 4. Number of windows ----------------
        total_len = len(self.data)
        window_size = self.in_len + self.out_len
        if total_len < window_size:
            self._num_windows = 0
        else:
            self._num_windows = (total_len - window_size) // self.stride + 1

        # ---------------- 5. Load calendar ----------------
        if calendar_path is not None:
            cal_df = pd.read_csv(calendar_path, parse_dates=["date"])
            cal_df["date"] = cal_df["date"].dt.normalize()
            cal_df = cal_df.sort_values("date").set_index("date")
            self.calendar_df = cal_df
        else:
            self.calendar_df = None

        # ---------------- 6. Load grid weather ----------------
        if (not self.pure_ts) and (self.ctx_path is not None):
            npz = np.load(self.ctx_path)
            self.grid_weather = npz["weather_data"]
            weather_dates = npz["weather_dates"].astype("datetime64[ns]")

            self.grid_weather_date = pd.DataFrame({
                "date": pd.to_datetime(weather_dates),
                "index": np.arange(len(weather_dates), dtype=np.int64),
            })
        else:
            self.grid_weather = None
            self.grid_weather_date = None

    def __len__(self):
        return self._num_windows

    # =========================================================
    # Helper functions
    # =========================================================
    def _get_group_id(self, date: pd.Timestamp) -> int:
        if self.calendar_df is None:
            return 0
        if date in self.calendar_df.index and "group_id" in self.calendar_df.columns:
            val = self.calendar_df.loc[date, "group_id"]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            return int(val)
        return 0

    def _get_is_bridge_day(self, date: pd.Timestamp) -> float:
        if self.calendar_df is None:
            return 0.0
        if "is_bridge_day" not in self.calendar_df.columns:
            return 0.0
        if date in self.calendar_df.index:
            val = self.calendar_df.loc[date, "is_bridge_day"]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            return float(val)
        return 0.0

    def _get_holiday_mask_series(self) -> Optional[pd.Series]:
        if self.calendar_df is None:
            return None

        if "is_holiday" in self.calendar_df.columns:
            s = self.calendar_df["is_holiday"].astype(int)
        elif "group_id" in self.calendar_df.columns:
            s = (self.calendar_df["group_id"].astype(int) != 0).astype(int)
        else:
            return None
        return s

    def _holiday_distances(self, anchor_date: pd.Timestamp) -> Tuple[float, float]:
        """
        return:
        - distance_to_next_holiday in [0, 1]
        - distance_from_prev_holiday in [0, 1]
        """
        holiday_mask = self._get_holiday_mask_series()
        clip_days = self.holiday_distance_clip

        if holiday_mask is None or holiday_mask.sum() == 0:
            return 1.0, 1.0

        holiday_dates = holiday_mask[holiday_mask > 0].index
        if len(holiday_dates) == 0:
            return 1.0, 1.0

        prev_dates = holiday_dates[holiday_dates <= anchor_date]
        next_dates = holiday_dates[holiday_dates >= anchor_date]

        if len(prev_dates) > 0:
            prev_dist = (anchor_date - prev_dates[-1]).days
        else:
            prev_dist = clip_days

        if len(next_dates) > 0:
            next_dist = (next_dates[0] - anchor_date).days
        else:
            next_dist = clip_days

        prev_dist = min(max(prev_dist, 0), clip_days)
        next_dist = min(max(next_dist, 0), clip_days)

        return next_dist / clip_days, prev_dist / clip_days

    def _cyclical_encode(self, value: int, period: int) -> Tuple[float, float]:
        angle = 2.0 * math.pi * (value % period) / period
        return math.sin(angle), math.cos(angle)

    def _build_context(self, x_seq: np.ndarray, anchor_date: pd.Timestamp) -> Tuple[np.ndarray, dict]:
        """
        return:
        - context_vec: shape [9]
        - context_raw: dict
        """
        eps = 1e-6
        sdp = self.steps_per_day

        # ---------- calendar part ----------
        group_id = self._get_group_id(anchor_date)

        dow = int(anchor_date.dayofweek)
        dow_sin, dow_cos = self._cyclical_encode(dow, 7)

        month_idx = int(anchor_date.month - 1)
        month_sin, month_cos = self._cyclical_encode(month_idx, 12)

        dist_next, dist_prev = self._holiday_distances(anchor_date)
        is_bridge_day = self._get_is_bridge_day(anchor_date)

        # ---------- local load state part ----------
        x_flat = x_seq.reshape(-1).astype(np.float32)
        m_window = float(np.mean(x_flat))

        if len(x_flat) >= sdp:
            last_day = x_flat[-sdp:]
            m_last_day = float(np.mean(last_day))
        else:
            m_last_day = m_window

        if len(x_flat) >= 2 * sdp:
            prev_day = x_flat[-2 * sdp:-sdp]
            m_prev_day = float(np.mean(prev_day))
        else:
            m_prev_day = m_last_day

        last_day_level = m_last_day / (m_window + eps)
        last_two_day_change = (m_last_day - m_prev_day) / (abs(m_prev_day) + eps)

        last_day_level = float(np.clip(last_day_level, 0.0, 3.0))
        last_two_day_change = float(np.clip(last_two_day_change, -1.0, 1.0))

        context_vec = np.asarray([
            dow_sin,
            dow_cos,
            month_sin,
            month_cos,
            dist_next,
            dist_prev,
            is_bridge_day,
            last_day_level,
            last_two_day_change,
        ], dtype=np.float32)

        context_raw = {
            "group_id": int(group_id),
            "day_of_week": dow,
            "month": int(anchor_date.month),
            "distance_to_next_holiday": float(dist_next),
            "distance_from_prev_holiday": float(dist_prev),
            "is_bridge_day": float(is_bridge_day),
            "last_day_relative_level": float(last_day_level),
            "last_two_day_change": float(last_two_day_change),
        }

        return context_vec, context_raw

    # =========================================================
    # Main getter
    # =========================================================
    def __getitem__(self, idx: int):
        start_step = idx * self.stride

        x_start = start_step
        x_end = x_start + self.in_len
        y_start = x_end
        y_end = y_start + self.out_len

        seq_x = self.data[x_start:x_end].reshape(self.in_len, 1, 1)
        seq_y = self.data[y_start:y_end].reshape(self.out_len, 1, 1)

        anchor_date = self.dates[y_start].normalize()
        context_vec, context_raw = self._build_context(seq_x, anchor_date)
        group_id = int(context_raw["group_id"])

        sample = {
            "inputs": torch.from_numpy(seq_x.astype(np.float32)),
            "target": torch.from_numpy(seq_y.astype(np.float32)),
            "context_vec": torch.from_numpy(context_vec),
            "group_id": group_id,
            "date": np.int64(anchor_date.value),
            "context_calendar": context_raw,
        }

        # ---------------- Weather alignment ----------------
        if self.grid_weather is not None and self.grid_weather_date is not None:
            current_date = self.dates[y_start]

            mask = self.grid_weather_date["date"] <= current_date

            weather_index = self.grid_weather_date[mask].iloc[-1]["index"]

            start_w_hist = int(weather_index - self.weather_input_len)
            end_w_hist = int(weather_index)
            start_w_fut = int(weather_index)
            end_w_fut = int(weather_index + self.weather_output_len)

            history_raw = self.grid_weather[start_w_hist:end_w_hist]
            future_raw = self.grid_weather[start_w_fut:end_w_fut]

            history_grid_weather = np.transpose(history_raw, (0, 3, 1, 2))
            future_grid_weather = np.transpose(future_raw, (0, 3, 1, 2))

            history_grid_weather = np.ascontiguousarray(history_grid_weather)
            future_grid_weather = np.ascontiguousarray(future_grid_weather)

            if self.ctx_mean is not None and self.ctx_std is not None:
                mean = self.ctx_mean[None, :, None, None]
                std = self.ctx_std[None, :, None, None]
                history_grid_weather = (history_grid_weather - mean) / std
                future_grid_weather = (future_grid_weather - mean) / std

            sample["history_grid_weather"] = torch.from_numpy(history_grid_weather.astype(np.float32))
            sample["future_grid_weather"] = torch.from_numpy(future_grid_weather.astype(np.float32))

        return sample
