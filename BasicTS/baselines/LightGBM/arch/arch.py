import numpy as np
import torch
import torch.nn as nn

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


class LightGBM(nn.Module):
    """
    LightGBM wrapper for BasicTS-style forecasting interface.

    Input:
        history_data: [B, L, N, C]

    Output:
        prediction: [B, H, N, 1]

    Notes:
        - LightGBM is not trained by backpropagation.
        - A custom runner should call model.fit_from_loader(...)
          during training.
    """

    def __init__(self, **model_args):
        super().__init__()

        if lgb is None:
            raise ImportError(
                "lightgbm is not installed. Please run: pip install lightgbm"
            )

        self.seq_len = model_args["seq_len"]
        self.pred_len = model_args["pred_len"]
        self.enc_in = model_args.get("enc_in", 1)

        # Feature settings
        self.lag_indices = model_args.get(
            "lag_indices",
            [
                0, 1, 2, 3,
                4, 5, 6, 7,
                8, 9, 10, 11,
                12, 15, 23,
                24, 47, 95,
                96, 191,
                192, 287,
                288, 383,
                384, 479,
                480, 575,
                576, 671
            ]
        )

        self.use_stat_features = model_args.get("use_stat_features", True)
        self.use_time_features = model_args.get("use_time_features", False)

        # LightGBM params
        self.lgb_params = model_args.get("lgb_params", {})

        # One model per forecasting horizon
        self.models = [
            lgb.LGBMRegressor(**self.lgb_params)
            for _ in range(self.pred_len)
        ]

        self.fitted = False

        # Dummy parameter to make BasicTS / PyTorch utilities happier.
        # It is not used for LightGBM training.
        self.dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _to_numpy(self, x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return x

    def _build_features_from_history(self, history_np):
        """
        Build tabular features from history.

        Args:
            history_np: [B, L, N, C]

        Returns:
            X: [B * N, F]
        """
        assert history_np.ndim == 4
        B, L, N, C = history_np.shape
        assert C >= 1

        # Use first feature as target/load.
        x = history_np[..., 0]  # [B, L, N]

        features = []

        # Lag features.
        for lag in self.lag_indices:
            if lag < L:
                features.append(x[:, L - 1 - lag, :])  # [B, N]

        # Statistical features.
        if self.use_stat_features:
            windows = [4, 8, 16, 24, 48, 96, 192, 288, 672]
            for w in windows:
                if w <= L:
                    recent = x[:, -w:, :]  # [B, w, N]
                    features.append(np.mean(recent, axis=1))
                    features.append(np.std(recent, axis=1))
                    features.append(np.min(recent, axis=1))
                    features.append(np.max(recent, axis=1))

            # Last value minus recent means.
            last = x[:, -1, :]
            for w in [24, 96, 288, 672]:
                if w <= L:
                    recent_mean = np.mean(x[:, -w:, :], axis=1)
                    features.append(last - recent_mean)

        # Stack:
        # list of [B, N] -> [B, N, F] -> [B*N, F]
        X = np.stack(features, axis=-1)
        X = X.reshape(B * N, -1)

        return X

    def _build_targets(self, future_np):
        """
        Build targets for each horizon.

        Args:
            future_np: [B, H, N, C]

        Returns:
            ys: list of H arrays, each [B * N]
        """
        assert future_np.ndim == 4
        B, H, N, C = future_np.shape
        assert H == self.pred_len
        assert C >= 1

        y = future_np[..., 0]  # [B, H, N]

        ys = []
        for h in range(self.pred_len):
            ys.append(y[:, h, :].reshape(B * N))

        return ys

    def fit(self, history_data, future_data):
        print("[LightGBM] build features", flush=True)

        X = self._build_features_from_history(history_data)
        ys = self._build_targets(future_data)

        print(f"[LightGBM] X shape: {X.shape}", flush=True)

        for h in range(self.pred_len):
            print(f"[LightGBM] fit horizon {h + 1}/{self.pred_len}", flush=True)
            self.models[h].fit(X, ys[h])

        self.fitted = True

        print("[LightGBM] fit done", flush=True)
        
    def fit_from_loader(self, train_loader, scaler=None, max_batches=None):
        import numpy as np

        print("[LightGBM] collecting train data", flush=True)

        history_list = []
        future_list = []

        for batch_idx, batch in enumerate(train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            history_data = batch["inputs"]
            future_data = batch["target"]
            
            if scaler is not None:
                history_data = scaler.transform(history_data)
                future_data = scaler.transform(future_data)

            history_np = history_data.detach().cpu().numpy()
            future_np = future_data.detach().cpu().numpy()

            history_list.append(history_np)
            future_list.append(future_np)

            if batch_idx % 50 == 0:
                print(f"[LightGBM] collected batch {batch_idx}", flush=True)

        history_np = np.concatenate(history_list, axis=0)
        future_np = np.concatenate(future_list, axis=0)

        print(f"[LightGBM] history shape: {history_np.shape}", flush=True)
        print(f"[LightGBM] future shape: {future_np.shape}", flush=True)

        print(
            f"[LightGBM] history mean/std after scaling: "
            f"{history_np.mean():.4f} / {history_np.std():.4f}",
            flush=True,
        )
        print(
            f"[LightGBM] future mean/std after scaling: "
            f"{future_np.mean():.4f} / {future_np.std():.4f}",
            flush=True,
        )

        self.fit(history_np, future_np)

    def predict_numpy(self, history_np):
        """
        Predict with numpy input.

        Args:
            history_np: [B, L, N, C]

        Returns:
            prediction_np: [B, H, N, 1]
        """
        if not self.fitted:
            raise RuntimeError(
                "LightGBM model has not been fitted. "
                "Please call model.fit(...) or model.fit_from_loader(...) first."
            )

        B, L, N, C = history_np.shape
        X = self._build_features_from_history(history_np)

        preds = []
        for h in range(self.pred_len):
            pred_h = self.models[h].predict(X)  # [B*N]
            pred_h = pred_h.reshape(B, N)       # [B, N]
            preds.append(pred_h)

        prediction = np.stack(preds, axis=1)    # [B, H, N]
        prediction = prediction[..., None]      # [B, H, N, 1]

        return prediction

    def forward(
        self,
        history_data: torch.Tensor,
        future_data: torch.Tensor = None,
        batch_seen: int = None,
        epoch: int = None,
        train: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """
        BasicTS-compatible forward.

        Args:
            history_data: [B, L, N, C]

        Returns:
            prediction: [B, H, N, 1]
        """
        device = history_data.device
        dtype = history_data.dtype

        history_np = self._to_numpy(history_data)
        prediction_np = self.predict_numpy(history_np)

        prediction = torch.tensor(
            prediction_np,
            dtype=dtype,
            device=device
        )

        return prediction
