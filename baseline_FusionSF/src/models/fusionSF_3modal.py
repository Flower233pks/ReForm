import random
from math import pi
from typing import List, Tuple, Union

import torch
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from vector_quantize_pytorch import ResidualVQ

from src.models.modules.attention_modules import *
from src.models.modules.positional_encoding import PositionalEncoding2D


class AxialRotaryEmbedding(nn.Module):
    def __init__(self, dim, freq_type="lucidrains", **kwargs):
        super().__init__()
        self.dim = dim
        self.freq_type = freq_type
        if freq_type == "lucidrains":
            scales = torch.linspace(1.0, kwargs["max_freq"] / 2, self.dim // 4)
        elif freq_type == "vaswani":
            scales = 1 / (
                kwargs["base"] ** (torch.arange(0, self.dim, 4).float() / self.dim)
            )
        else:
            NotImplementedError(
                f"Only 'lucidrains' and 'vaswani' frequencies are implemented, but you chose {freq_type}."
            )
        self.register_buffer("scales", scales)

    def forward(self, coords: torch.Tensor):
        """
        Assumes that coordinates do not change throughout the batches.
        Args:
            coords (torch.Tensor): Coordinates of shape [B, 2, H, W]
        """
        seq_x = coords[:, 0, 0, :]
        seq_x = seq_x.unsqueeze(-1)
        seq_y = coords[:, 1, :, 0]
        seq_y = seq_y.unsqueeze(-1)

        scales = self.scales[(*((None, None)), Ellipsis)]
        scales = scales.to(coords)

        if self.freq_type == "lucidrains":
            seq_x = seq_x * scales * pi
            seq_y = seq_y * scales * pi
        elif self.freq_type == "vaswani":
            seq_x = seq_x * scales
            seq_y = seq_y * scales

        x_sinu = repeat(seq_x, "b i d -> b i j d", j=seq_y.shape[1])
        y_sinu = repeat(seq_y, "b j d -> b i j d", i=seq_x.shape[1])

        sin = torch.cat((x_sinu.sin(), y_sinu.sin()), dim=-1)
        cos = torch.cat((x_sinu.cos(), y_sinu.cos()), dim=-1)

        sin, cos = map(lambda t: rearrange(t, "b i j d -> b (i j) d"), (sin, cos))
        # 48, 2, 64, 32 -> 48, 128, 32
        sin, cos = map(lambda t: repeat(t, "b n d -> b n (d j)", j=2), (sin, cos))
        return sin, cos


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)

        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, num_frames, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, dim))
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            Attention(
                                dim, heads=heads, dim_head=dim_head, dropout=dropout
                            ),
                        ),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
            )

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, T, C]
        """
        x += self.pos_embedding
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        image_size: Union[List[int], Tuple[int], int],
        dropout: float = 0.0,
        use_rotary: bool = True,
        use_glu: bool = True,
    ):
        super().__init__()
        self.image_size = image_size

        self.blocks = nn.ModuleList([])

        for _ in range(depth):
            self.blocks.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            SelfAttention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                dropout=dropout,
                                use_rotary=use_rotary,
                            ),
                        ),
                        PreNorm(
                            dim,
                            FeedForward(dim, mlp_dim, dropout=dropout, use_glu=use_glu),
                        ),
                    ]
                )
            )

    def forward(
        self,
        src: torch.Tensor,
        src_pos_emb: torch.Tensor,
    ):
        """
        Performs the following computation in each layer:
            1. Self-Attention on the source sequence
            2. FFN on the source sequence
        Args:
            src: Source sequence of shape [B, N, D]
            src_pos_emb: Positional embedding of source sequence's tokens of shape [B, N, D]
        """

        attention_scores = {}
        for i in range(len(self.blocks)):
            sattn, sff = self.blocks[i]

            out, sattn_scores = sattn(src, pos_emb=src_pos_emb)
            attention_scores["self_attention"] = sattn_scores
            src = out + src
            src = sff(src) + src

        return src, attention_scores


class CrossTransformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        image_size: Union[List[int], Tuple[int], int],
        dropout: float = 0.0,
        use_rotary: bool = True,
        use_glu: bool = True,
    ):
        super().__init__()
        self.image_size = image_size
        self.cross_layers = nn.ModuleList([])

        for _ in range(depth):
            self.cross_layers.append(
                nn.ModuleList(
                    [
                        CrossPreNorm(
                            dim,
                            CrossAttention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                dropout=dropout,
                                use_rotary=use_rotary,
                            ),
                        ),
                        PreNorm(
                            dim,
                            FeedForward(dim, mlp_dim, dropout=dropout, use_glu=use_glu),
                        ),
                    ]
                )
            )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_pos_emb: torch.Tensor,
        tgt_pos_emb: torch.Tensor,
    ):
        """
        Performs the following computation in each layer:
            1. Self-Attention on the source sequence
            2. FFN on the source sequence
            3. Cross-Attention between target and source sequence
            4. FFN on the target sequence
        Args:
            src: Source sequence of shape [B, N, D]
            tgt: Target sequence of shape [B, M, D]
            src_pos_emb: Positional embedding of source sequence's tokens of shape [B, N, D]
            tgt_pos_emb: Positional embedding of target sequence's tokens of shape [B, M, D]
        """

        attention_scores = {}
        for i in range(len(self.cross_layers)):
            cattn, cff = self.cross_layers[i]
            out, cattn_scores = cattn(src, src_pos_emb, tgt, tgt_pos_emb)
            attention_scores["cross_attention"] = cattn_scores
            tgt = out + tgt
            tgt = cff(tgt) + tgt

        return tgt, attention_scores


class FusionSF3M(nn.Module):
    def __init__(
        self,
        image_size: Union[List[int], Tuple[int]],
        patch_size: Union[List[int], Tuple[int]],
        time_coords_encoder: nn.Module,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        ctx_channels: int = 3,
        ts_channels: int = 3,
        guide_channels: int = 17,
        ts_length: int = 48,
        out_dim: int = 1,
        dim_head: int = 64,
        dropout: float = 0.0,
        freq_type: str = "lucidrains",
        pe_type: str = "rope",
        num_mlp_heads: int = 1,
        use_glu: bool = True,
        ctx_masking_ratio: float = 0.9,
        ts_masking_ratio: float = 0.9,
        decoder_dim: int = 128,
        decoder_depth: int = 4,
        decoder_heads: int = 6,
        decoder_dim_head: int = 128,
        vq_in_ts: bool = False,
        vq_in_ctx: bool = False,
        vq_in_guide: bool = False,
        mask_path : str = "", 
        **kwargs,
    ):
        super().__init__()
        assert (
            ctx_masking_ratio >= 0 and ctx_masking_ratio < 1
        ), "ctx_masking_ratio must be in [0,1)"
        assert pe_type in [
            "rope",
            "sine",
            "learned",
            None,
        ], f"pe_type must be 'rope', 'sine', 'learned' or None but you provided {pe_type}"
        self.time_coords_encoder = time_coords_encoder
        self.ctx_channels = ctx_channels
        self.ts_channels = ts_channels
        self.guide_channels = guide_channels
        if hasattr(self.time_coords_encoder, "dim"):
            self.ctx_channels += self.time_coords_encoder.dim
            self.ts_channels += self.time_coords_encoder.dim

        self.image_size = image_size
        self.patch_size = patch_size
        self.ctx_masking_ratio = ctx_masking_ratio
        self.ts_masking_ratio = ts_masking_ratio
        self.num_mlp_heads = num_mlp_heads
        self.pe_type = pe_type
        self.vq_in_ts = vq_in_ts
        self.vq_in_ctx = vq_in_ctx
        self.vq_in_guide = vq_in_guide

        for i in range(2):
            ims = self.image_size[i]
            ps = self.patch_size[i]
            assert (
                ims % ps == 0
            ), "Image dimensions must be divisible by the patch size."

        patch_dim = self.ctx_channels * self.patch_size[0] * self.patch_size[1]
        num_patches = (self.image_size[0] // self.patch_size[0]) * (
            self.image_size[1] // self.patch_size[1]
        )
        print("ctx_channels patch_size")
        print(self.ctx_channels, self.patch_size)
        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=self.patch_size[0],
                p2=self.patch_size[1],
            ),
            nn.Linear(patch_dim, dim),
        )
        self.enc_pos_emb = AxialRotaryEmbedding(dim_head, freq_type, **kwargs)
        self.ts_embedding = nn.Linear(self.ts_channels, dim)
        self.guide_embedding = nn.Linear(self.guide_channels, dim)
        self.ctx_encoder = VisionTransformer(
            dim,
            depth,
            heads,
            dim_head,
            dim * mlp_ratio,
            image_size,
            dropout,
            pe_type == "rope",
            use_glu,
        )
        if pe_type == "learned":
            self.pe_ctx = nn.Parameter(torch.randn(1, num_patches, dim))
            self.pe_ts = nn.Parameter(torch.randn(1, 1, dim))
        elif pe_type == "sine":
            self.pe_ctx = PositionalEncoding2D(dim)
            self.pe_ts = PositionalEncoding2D(dim)
        self.mixer = CrossTransformer(
            dim,
            depth,
            heads,
            dim_head,
            dim * mlp_ratio,
            image_size,
            dropout,
            pe_type == "rope",
            use_glu,
        )
        
        if mask_path:
            mask_np = np.load(mask_path)   # [H, W], 1=ocean, 0=land
            mask = torch.from_numpy(mask_np).float()  # [H, W]

            ph, pw = self.patch_size
            Hp = self.image_size[0] // ph
            Wp = self.image_size[1] // pw

            mask_4d = mask.unsqueeze(0).unsqueeze(0)     # [1,1,H,W]

            patch_ocean = F.avg_pool2d(
                mask_4d, 
                kernel_size=(ph, pw), 
                stride=(ph, pw)
            )  # [1,1,Hp,Wp]

            patch_ocean = (patch_ocean > 0.999)  # bool，[1,1,Hp,Wp]

            patch_keep = (~patch_ocean).view(-1)   # [Hp*Wp]

            keep_indices = patch_keep.nonzero(as_tuple=False).squeeze(-1)  # [M]

            self.register_buffer("keep_patches", keep_indices, persistent=False)
        else:
            self.keep_patches = None

        self.ctx_mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))

        self.ts_encoder = Transformer(
            dim,
            ts_length,
            depth,
            heads,
            dim_head,
            dim * mlp_ratio,
            dropout=dropout,
        )
        self.guide_encoder = Transformer(
            dim,
            ts_length,
            depth,
            heads,
            dim_head,
            dim * mlp_ratio,
            dropout=dropout,
        )
        self.ts_enctodec = nn.Linear(dim, decoder_dim)
        self.temporal_transformer = Transformer(
            decoder_dim,
            ts_length,
            decoder_depth,
            decoder_heads,
            decoder_dim_head,
            decoder_dim * mlp_ratio,
            dropout=dropout,
        )
        self.ts_mask_token = nn.Parameter(torch.zeros(1, 1, dim))

        self.mlp_heads = nn.ModuleList([])
        for i in range(num_mlp_heads):
            self.mlp_heads.append(
                nn.Sequential(
                    nn.LayerNorm(decoder_dim),
                    nn.Linear(decoder_dim, out_dim, bias=True),
                    #nn.ReLU(),
                )
            )

        # self.quantile_masker = nn.Sequential(
        #     nn.Conv1d(decoder_dim, dim, kernel_size=3, padding=1),
        #     nn.ReLU(),
        #     nn.Conv1d(dim, dim, kernel_size=3, padding=1),
        #     nn.ReLU(),
        #     Rearrange(
        #         "b c t -> b t c",
        #     ),
        #     nn.LayerNorm(dim),
        #     nn.Linear(dim, num_mlp_heads),
        # )
        if vq_in_ts:
            print('3 modal model, vq in ts')
            self.ts_vq = ResidualVQ(dim=dim, num_quantizers=8, codebook_size=1024,
                                    shared_codebook=True, kmeans_init=True)
        if vq_in_ctx:
            print('3 modal model, vq in ctx')
            self.ctx_vq = ResidualVQ(dim=dim, num_quantizers=8, codebook_size=1024,
                                     shared_codebook=True, kmeans_init=True)
        if vq_in_guide:
            print('3 modal model, vq in guide')
            self.guide_vq = ResidualVQ(dim=dim, num_quantizers=8, codebook_size=1024,
                                       shared_codebook=True, kmeans_init=True)

    def _build_ctx_coords(self, B: int, T: int, device):
        Hp = self.image_size[0] // self.patch_size[0]
        Wp = self.image_size[1] // self.patch_size[1]

        ys = torch.linspace(-1.0, 1.0, Hp, device=device)
        xs = torch.linspace(-1.0, 1.0, Wp, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [Hp, Wp]

        coords = torch.stack([xx, yy], dim=0)  # [2, Hp, Wp]
        coords = coords.unsqueeze(0).repeat(B * T, 1, 1, 1)  # [BT, 2, Hp, Wp]
        return coords

    def _build_ts_coords(self, B: int, T: int, device):
        coords = torch.zeros(B * T, 2, 1, 1, device=device)
        return coords


    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(
            noise, dim=1
        )  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore, ids_keep

    def forward(
        self,
        ctx: torch.Tensor,
        ts: torch.Tensor,
        time_coords: torch.Tensor,
        ts_guide: torch.Tensor,
        mask: bool = True,
    ):
        vq_loss = torch.tensor([0.0], device=ctx.device, requires_grad=self.training)
        commit_loss = torch.zeros([1, 8], device=ctx.device)

        B, T, _, H, W = ctx.shape
        device = ctx.device

        time_coords = self.time_coords_encoder(time_coords)        # [B, T, C_t, H, W]

        ctx = torch.cat([ctx, time_coords], dim=2)                 # [B, T, C_ctx', H, W]
        ctx = rearrange(ctx, "b t c h w -> (b t) c h w")           # [BT, C, H, W]

        ctx_coords = self._build_ctx_coords(B, T, device)          # [BT, 2, Hp, Wp]
        ts_coords  = self._build_ts_coords(B, T, device)           # [BT, 2, 1, 1]
        src_enc_pos_emb = self.enc_pos_emb(ctx_coords)             # RoPE 用的 pe（tuple）
        tgt_pos_emb      = self.enc_pos_emb(ts_coords)

        # ------- patch embedding -------
        ctx = self.to_patch_embedding(ctx)                         # [BT, N, D]

        pe_ctx = None
        if self.pe_type == "learned":
            # self.pe_ctx shape: [1, N, D]，不随 batch 变
            pe_ctx = self.pe_ctx                                   # [1, N, D]
            pe_ctx = pe_ctx.expand(ctx.shape[0], -1, -1)           # [BT, N, D]
        elif self.pe_type == "sine":
            pe = self.pe_ctx(ctx_coords)                           # [BT, Hp, Wp, D]
            pe_ctx = rearrange(pe, "b h w c -> b (h w) c")         # [BT, N, D]

        if self.keep_patches is not None:
            ctx = ctx[:, self.keep_patches, :]                     # [BT, M, D]

            src_enc_pos_emb = tuple(
                pe[:, self.keep_patches, :]                        # [BT, M, d_head]
                for pe in src_enc_pos_emb
            )

            if pe_ctx is not None:
                pe_ctx = pe_ctx[:, self.keep_patches, :]           # [BT, M, D]

        if pe_ctx is not None:
            ctx = ctx + pe_ctx

        if self.vq_in_ctx:
            ctx, indices, commit_loss_ctx = self.ctx_vq(ctx)
            commit_loss += commit_loss_ctx

        ts = torch.cat([ts, time_coords[..., 0, 0]], dim=-1)       # [B, T, C_ts']
        ts = self.ts_embedding(ts)                                 # [B, T, dim]
        if self.vq_in_ts:
            ts, indices, commit_loss_ts = self.ts_vq(ts)
            commit_loss += commit_loss_ts

        # ts_guide: embedding (+ VQ)
        ts_guide = self.guide_embedding(ts_guide)
        if self.vq_in_guide:
            ts_guide, indices, commit_loss_guide = self.guide_vq(ts_guide)
            commit_loss += commit_loss_guide

        # vision transformer
        if self.ctx_masking_ratio > 0 and mask:
            p = self.ctx_masking_ratio * random.random()
            ctx, _, ids_restore, ids_keep = self.random_masking(ctx, p)
            src_enc_pos_emb = tuple(
                torch.gather(
                    pos_emb,
                    dim=1,
                    index=ids_keep.unsqueeze(-1).repeat(1, 1, pos_emb.shape[-1]),
                )
                for pos_emb in src_enc_pos_emb
            )
        latent_ctx, self_attention_scores = self.ctx_encoder(ctx, src_enc_pos_emb)
        
        # temporal transformer
        latent_ts = self.ts_encoder(ts)
        latent_ts = rearrange(latent_ts, "b t c -> (b t) c").unsqueeze(1)

        # temporal transformer
        latent_guide = self.guide_encoder(ts_guide)  # B,T,64 -> B,T,64
        latent_guide = rearrange(latent_guide, "b t c -> (b t) c").unsqueeze(1)
        latent_ts = latent_ts + latent_guide

        # cross attention
        latent_ts, cross_attention_scores = self.mixer(
            latent_ctx, latent_ts, src_enc_pos_emb, tgt_pos_emb
        )
        latent_ts = latent_ts.squeeze(1)
        latent_ts = self.ts_enctodec(rearrange(latent_ts, "(b t) c -> b t c", b=B))

        y = self.temporal_transformer(latent_ts)

        # Handles the multiple MLP heads
        outputs = []
        for i in range(self.num_mlp_heads):
            mlp = self.mlp_heads[i]
            output = mlp(y)
            outputs.append(output)
        outputs = torch.stack(outputs, dim=2)
        vq_loss = vq_loss + torch.mean(commit_loss)

        if self.training:
            return outputs, vq_loss
        else:
            return outputs