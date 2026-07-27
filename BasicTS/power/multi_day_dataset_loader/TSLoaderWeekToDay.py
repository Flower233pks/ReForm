import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Tuple

class PureTSPowerDataset(Dataset):
    def __init__(self,
                 mode: str,
                 data_path: str,
                 train_val_test_ratio: Tuple[float, float, float] = (0.7, 0.1, 0.2),
                 input_len: int = 672,
                 output_len: int = 96,
                 logger=None,
                 steps_per_day: int = 96,
                 **kwargs):
        super().__init__()
        assert mode in ("train", "valid", "test")
        self.mode = mode
        self.in_len = int(input_len)
        self.out_len = int(output_len)
        self.logger = logger
        self.steps_per_day = int(steps_per_day)
        self.data_path = data_path

        self.stride = 1 if mode == "train" else self.steps_per_day

        df = (
            pd.read_csv(self.data_path, parse_dates=["time"])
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

        split_ratio = train_val_test_ratio
        tr_days = int(total_days * split_ratio[0])
        va_days = int(total_days * (split_ratio[0] + split_ratio[1]))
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
        else:  # mode == "test"
            start_idx = max(0, va_end - self.in_len)
            end_idx = usable_steps

        self.start_idx = start_idx
        self.data = series[start_idx:end_idx]
        self.dates = full_index[start_idx:end_idx]

        total_len = len(self.data)
        window_size = self.in_len + self.out_len
        
        if total_len < window_size:
            self._num_windows = 0
        else:
            self._num_windows = (total_len - window_size) // self.stride + 1

        if self.logger is not None:
            self.logger.info(
                f"[{mode}] total_steps={total_len} window_size={window_size} "
                f"stride={self.stride} generated_windows={self._num_windows}"
            )

    def __len__(self):
        return self._num_windows

    def __getitem__(self, idx: int):
        start_step = idx * self.stride

        x_start = start_step
        x_end = x_start + self.in_len

        y_start = x_end
        y_end = y_start + self.out_len

        seq_x = self.data[x_start:x_end].reshape(self.in_len, 1, 1)
        seq_y = self.data[y_start:y_end].reshape(self.out_len, 1, 1)

        target_dates = self.dates[y_start:y_end]
        
        dates_int64 = np.array([np.int64(d.normalize().value) for d in target_dates])
        
        date_ts = self.dates[y_start]

        sample = {
            "inputs": torch.from_numpy(seq_x.astype(np.float32)),
            "target": torch.from_numpy(seq_y.astype(np.float32)),
            "dates": torch.from_numpy(dates_int64),  
            "date": np.int64(date_ts.normalize().value)          
        }
        
        return sample
