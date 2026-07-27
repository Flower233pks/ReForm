from typing import Union, Sequence
import torch
import numpy as np
from basicts.scaler.base_scaler import BaseScaler


class PrecomputedZScoreScaler(BaseScaler):

    def __init__(self,
                 mean: Union[Sequence[float], np.ndarray],
                 std:  Union[Sequence[float], np.ndarray],
                 norm_each_channel: bool = True,
                 rescale: bool = True):
        super().__init__(
            dataset_name="precomputed",  
            train_ratio=1.0, 
            norm_each_channel=norm_each_channel,
            rescale=rescale
        )

        mean = torch.as_tensor(mean, dtype=torch.float32)
        std  = torch.as_tensor(std,  dtype=torch.float32)
        std  = torch.where(std == 0, torch.ones_like(std), std)
        self.mean = mean
        self.std  = std

    def transform(self, input_data: torch.Tensor) -> torch.Tensor:
        if not self.rescale:
            return input_data
        return (input_data - self.mean.to(input_data.device)) / self.std.to(input_data.device)

    def inverse_transform(self, input_data: torch.Tensor) -> torch.Tensor:
        if not self.rescale:
            return input_data
        return input_data * self.std.to(input_data.device) + self.mean.to(input_data.device)
