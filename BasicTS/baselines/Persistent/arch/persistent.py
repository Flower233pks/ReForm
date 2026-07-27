import torch
import torch.nn as nn


class Persistent(nn.Module):
    """
    Persistence baseline.
    """
    def __init__(self, **model_args):
        super(Persistent, self).__init__()
        self.seq_len = model_args["seq_len"]
        self.pred_len = model_args["pred_len"]

        self._dummy_param = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: torch.Tensor,
        batch_seen: int,
        epoch: int,
        train: bool,
        **kwargs
    ) -> torch.Tensor:
        """
        Args:
            history_data: [B, L, N, C]
        Returns:
            prediction: [B, pred_len, N, 1]
        """
        assert history_data.shape[-1] == 1, \
            "Persistent baseline currently assumes only 1 target feature in the last dim."

        x = history_data[..., 0]  # [B, L, N]

        if self.pred_len <= self.seq_len:
            pred = x[:, -self.pred_len:, :]  # [B, pred_len, N]
        else:
            his = x[:, -self.seq_len:, :]  # [B, seq_len, N]
            repeat_times = (self.pred_len + self.seq_len - 1) // self.seq_len
            pred = his.repeat(1, repeat_times, 1)[:, :self.pred_len, :]  # [B, pred_len, N]

        pred = pred + 0.0 * self._dummy_param

        return pred.unsqueeze(-1)  # [B, pred_len, N, 1]
