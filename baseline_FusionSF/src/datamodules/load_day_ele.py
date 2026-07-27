from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from typing import Any, Dict, Optional
from src.datasets.load_day_ele_fixed import ERA5LoadDataset

class ERA5LoadDataModule(LightningDataModule):
    def __init__(
        self,
        dataset: Dict[str, Any],
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_train = None
        self.data_val = None
        self.data_test = None

    def setup(self, stage: Optional[str] = None):
        if self.data_train is None and self.data_val is None and self.data_test is None:
            self.data_train = ERA5LoadDataset(train_val_test="train", **self.hparams.dataset)
            self.data_val   = ERA5LoadDataset(train_val_test="val",   **self.hparams.dataset)
            self.data_test  = ERA5LoadDataset(train_val_test="test",  **self.hparams.dataset)

    def train_dataloader(self):
        return DataLoader(self.data_train, batch_size=self.hparams.batch_size,
                          shuffle=True, num_workers=self.hparams.num_workers,
                          pin_memory=self.hparams.pin_memory)

    def val_dataloader(self):
        #print("build val dataloader")
        dataset = DataLoader(self.data_val, batch_size=self.hparams.batch_size,
                          shuffle=False, num_workers=self.hparams.num_workers,
                          pin_memory=self.hparams.pin_memory)
        #print(len(dataset))
        return dataset

    def test_dataloader(self):
        return DataLoader(self.data_test, batch_size=self.hparams.batch_size,
                          shuffle=False, num_workers=self.hparams.num_workers,
                          pin_memory=self.hparams.pin_memory)