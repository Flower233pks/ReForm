import torch
import torch.nn as nn
import numpy as np
from torch.nn import TransformerEncoderLayer

from .crossformer import CrossAttention
from .tsformer.patch import PatchEmbedding
from .tsformer.positional_encoding import PositionalEncoding


class Layer(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_ratio, dropout, last=False, **kwargs):
        super(Layer, self).__init__()
        self.ts_encoder_layer = TransformerEncoderLayer(
            hidden_dim, num_heads, hidden_dim * mlp_ratio, dropout, batch_first=True
        )
        self.weather_encoder_layer = TransformerEncoderLayer(
            hidden_dim, num_heads, hidden_dim * mlp_ratio, dropout, batch_first=True
        )
        self.cross_modal_layer1 = CrossAttention(hidden_dim, num_heads)
        self.last = last
        if not last:
            self.cross_modal_layer2 = CrossAttention(hidden_dim, num_heads)

    def forward(self, hidden_ts, hidden_weather):
        # time series encoding
        B, _, P, D = hidden_ts.shape
        hidden_ts = hidden_ts.view(B, P, D)
        hidden_ts = self.ts_encoder_layer(hidden_ts)

        # weather encoding
        B, P, HW, D = hidden_weather.shape
        hidden_weather = hidden_weather.view(B * P, HW, D)
        hidden_weather = self.weather_encoder_layer(hidden_weather)

        # cross modal
        hidden_ts = hidden_ts.reshape(B * P, 1, D)
        cross_hidden, _ = self.cross_modal_layer1(hidden_ts, hidden_weather, hidden_weather)

        if not self.last:
            cross_weather, _ = self.cross_modal_layer2(hidden_weather, hidden_ts, hidden_ts)
        else:
            cross_weather = hidden_weather

        # residual
        hidden_ts = hidden_ts + cross_hidden
        hidden_weather = hidden_weather + cross_weather
        hidden_ts = hidden_ts.view(B, P, D).unsqueeze(1)
        hidden_weather = hidden_weather.view(B, P, HW, D)
        return hidden_ts, hidden_weather


# =====================================================================
# Baseline: OldELC
# =====================================================================
class WeatherForm(nn.Module):
    def __init__(
        self,
        input_seq_len,
        output_seq_len,
        patch_size,
        weather_patch_size,
        embed_dim,
        weather_in_channel,
        num_layers=3,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        spatial_grid_size=(17, 25),
        mask_path=None,
        **model_args
    ):
        super(WeatherForm, self).__init__()

        self.input_seq_len = input_seq_len
        self.output_seq_len = output_seq_len
        self.num_layers = num_layers

        # time series encoder
        self.patch_size = patch_size
        self.in_channel = 1
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.num_token = input_seq_len // self.patch_size

        self.patch_embedding = PatchEmbedding(
            self.patch_size, self.in_channel, self.embed_dim, norm_layer=None
        )
        self.positional_encoding = PositionalEncoding(self.embed_dim, dropout=self.dropout)

        # weather data encoding
        self.spatial_grid_size = spatial_grid_size
        self.weather_patch_size = weather_patch_size
        self.weather_in_channel = weather_in_channel

        H, W = self.spatial_grid_size

        if mask_path is not None:
            mask_np = np.load(mask_path)
            mask_np = 1 - mask_np
            mask_np = mask_np.astype("float32")
            flat = mask_np.reshape(-1)
            land_idx_np = np.nonzero(flat > 0.5)[0]
            if land_idx_np.size == 0:
                raise ValueError("Mask has no land cells!")
            land_idx = torch.from_numpy(land_idx_np).long()
            self.register_buffer("land_idx", land_idx)
            self.num_spatial_tokens = int(land_idx_np.size)
        else:
            flat_idx = torch.arange(H * W, dtype=torch.long)
            self.register_buffer("land_idx", flat_idx)
            self.num_spatial_tokens = H * W

        self.weather_patch_embedding = nn.Linear(
            self.weather_patch_size * self.weather_in_channel, self.embed_dim
        )
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.num_spatial_tokens, self.embed_dim)
        )

        # backbone
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.layers.append(
                Layer(
                    self.embed_dim,
                    self.num_heads,
                    self.mlp_ratio,
                    self.dropout,
                    last=(i == self.num_layers - 1)
                )
            )

        # decoder
        self.hidden_dim = (input_seq_len + output_seq_len) * embed_dim // patch_size
        self.prediction_layer = nn.Linear(self.hidden_dim, self.output_seq_len)

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.uniform_(self.positional_encoding.position_embedding, -0.02, 0.02)

    def time_series_embedding(self, time_series):
        time_series = time_series.permute(0, 2, 3, 1)
        patches = self.patch_embedding(time_series)
        patches = patches.transpose(-1, -2)
        patches = self.positional_encoding(patches)
        return patches

    def weather_embedding(self, weather):
        B, L, C, H, W = weather.shape
        T = L // self.weather_patch_size
        weather = weather.reshape(B, T, self.weather_patch_size, C, H, W)
        weather = weather.permute(0, 1, 4, 5, 2, 3).contiguous()
        D_in = self.weather_patch_size * C
        weather = weather.reshape(B * T, H * W, D_in)
        weather = weather[:, self.land_idx, :]
        weather = self.weather_patch_embedding(weather)
        weather = weather + self.position_embedding
        weather = weather.reshape(B, T, self.num_spatial_tokens, self.embed_dim)
        return weather

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: torch.Tensor,
        history_grid_weather: torch.Tensor,
        future_grid_weather: torch.Tensor,
        epoch: int = 0,
        batch_seen: int = 0,
        **kwargs
    ) -> dict:

        mean = torch.mean(history_data, dim=1, keepdim=True)
        std = torch.std(history_data, dim=1, keepdim=True)
        history_data = (history_data - mean) / (std + 1e-6)

        time_series_embedded = self.time_series_embedding(history_data)
        history_weather_embedded = self.weather_embedding(history_grid_weather)
        future_weather_embedded = self.weather_embedding(future_grid_weather)

        hidden_ts_hist = time_series_embedded
        hidden_weather_hist = history_weather_embedded
        for layer in self.layers:
            hidden_ts_hist, hidden_weather_hist = layer(hidden_ts_hist, hidden_weather_hist)

        hidden_ts_future = time_series_embedded[:, :, -future_weather_embedded.shape[1]:, :]
        hidden_weather_future = future_weather_embedded
        for layer in self.layers:
            hidden_ts_future, hidden_weather_future = layer(hidden_ts_future, hidden_weather_future)

        hidden_ts_hist = hidden_ts_hist.reshape(hidden_ts_hist.shape[0], -1)
        hidden_ts_future = hidden_ts_future.reshape(hidden_ts_future.shape[0], -1)
        hidden = torch.cat([hidden_ts_hist, hidden_ts_future], dim=-1)  # [B, hidden_dim]

        prediction = self.prediction_layer(hidden)
        prediction = prediction.unsqueeze(-1).unsqueeze(-1)

        prediction = prediction * std + mean

        return {
            "prediction": prediction,
            "hidden": hidden,
        }


class ReForm(WeatherForm):
    """
    Stage 2: Mixture of Experts (MoE) Residual Correction
    
        y_hat = y_base + sum_{k=1}^K [ pi_k(c) * Delta_k(h) ]
    """
    def __init__(
        self,
        input_seq_len,
        output_seq_len,
        patch_size,
        weather_patch_size,
        embed_dim,
        weather_in_channel,
        num_layers=3,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        spatial_grid_size=(17, 25),
        mask_path=None,
        context_dim=9,
        num_groups=7,    
        group_embed_dim=8,
        context_hidden_dim=32,
        num_experts=4, 
        expert_hidden_dim=128, 
        freeze_backbone=True,
        use_layernorm_on_hidden=True,
        **model_args
    ):
        super(ReForm, self).__init__(
            input_seq_len=input_seq_len,
            output_seq_len=output_seq_len,
            patch_size=patch_size,
            weather_patch_size=weather_patch_size,
            embed_dim=embed_dim,
            weather_in_channel=weather_in_channel,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            spatial_grid_size=spatial_grid_size,
            mask_path=mask_path,
            **model_args
        )

        self.context_dim = context_dim
        self.num_groups = num_groups
        self.group_embed_dim = group_embed_dim
        self.context_hidden_dim = context_hidden_dim
        self.num_experts = num_experts
        self.expert_hidden_dim = expert_hidden_dim
        self.freeze_backbone = freeze_backbone
        self.use_layernorm_on_hidden = use_layernorm_on_hidden

        self.group_embedding = nn.Embedding(self.num_groups, self.group_embed_dim)
        self.context_mlp = nn.Sequential(
            nn.Linear(self.group_embed_dim + self.context_dim, self.context_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.context_hidden_dim, self.context_hidden_dim),
            nn.ReLU(),
        )

        self.router = nn.Linear(self.context_hidden_dim, self.num_experts)

        if self.use_layernorm_on_hidden:
            self.hidden_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        else:
            self.hidden_norm = nn.Identity()

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_dim, self.expert_hidden_dim),
                nn.ReLU(),
                nn.Linear(self.expert_hidden_dim, self.output_seq_len),
            ) for _ in range(self.num_experts)
        ])

        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)

        if self.freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for name, param in self.named_parameters():
            if (
                "group_embedding" in name
                or "context_mlp" in name
                or "router" in name
                or "experts" in name
            ):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: torch.Tensor,
        history_grid_weather: torch.Tensor,
        future_grid_weather: torch.Tensor,
        context_vec: torch.Tensor = None,
        group_id: torch.Tensor = None,
        epoch: int = 0,
        batch_seen: int = 0,
        **kwargs
    ) -> dict:

        base_out = super().forward(
            history_data=history_data,
            future_data=future_data,
            history_grid_weather=history_grid_weather,
            future_grid_weather=future_grid_weather,
            epoch=epoch,
            batch_seen=batch_seen,
            **kwargs
        )

        base_prediction = base_out["prediction"]     # [B, out_len, 1, 1]
        hidden = base_out["hidden"]                  # [B, hidden_dim]

        B = base_prediction.shape[0]
        device = base_prediction.device
        dtype = hidden.dtype

        if context_vec is None:
            context_vec = torch.zeros(B, self.context_dim, device=device, dtype=dtype)
        else:
            context_vec = context_vec.to(device=device, dtype=dtype)

        if group_id is None:
            group_id = torch.zeros(B, device=device, dtype=torch.long)
        else:
            if not torch.is_tensor(group_id):
                group_id = torch.as_tensor(group_id, device=device, dtype=torch.long)
            else:
                group_id = group_id.to(device=device, dtype=torch.long)

        if group_id.dim() == 0: group_id = group_id.unsqueeze(0)
        if group_id.dim() > 1:  group_id = group_id.view(B)

        group_emb = self.group_embedding(group_id)                 
        ctx_input = torch.cat([group_emb, context_vec], dim=-1)    
        ctx_feat = self.context_mlp(ctx_input)                     # [B, context_hidden_dim]

        router_logits = self.router(ctx_feat)                      # [B, K]
        routing_weights = torch.softmax(router_logits, dim=-1)     # [B, K]

        hidden_feat = self.hidden_norm(hidden)                     # [B, hidden_dim]
        
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(hidden_feat))             # [B, out_len]
        
        expert_outputs_tensor = torch.stack(expert_outputs, dim=1) 

        delta = torch.sum(routing_weights.unsqueeze(-1) * expert_outputs_tensor, dim=1)
        
        delta = delta.unsqueeze(-1).unsqueeze(-1)                  # [B, out_len, 1, 1]
        prediction = base_prediction + delta

        return {
            "prediction": prediction,
            "base_prediction": base_prediction,
            "delta": delta,
            "routing_weights": routing_weights,
            "hidden": hidden,
        }
