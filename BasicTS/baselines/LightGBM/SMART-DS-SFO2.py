'''
nohup python experiments/train.py -c baselines/LightGBM/SMART-DS-SFO2.py > logs/LightGBM_smartds_SFO2.out 2>&1 &
'''
import os
import sys
import torch
from easydict import EasyDict
import pandas as pd
import numpy as np

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
BASICTS_DIR = os.path.abspath(os.path.join(FILE_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(BASICTS_DIR, ".."))

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from basicts.metrics import masked_mae, masked_mape

from power.multi_day_dataset_loader.TSLoaderWeekToDay import PureTSPowerDataset as MyPowerDataset
from power.runner.PrecomputedZScoreScaler import PrecomputedZScoreScaler

from power.runner.LightGBMWeekToDayRunner import LightGBMWeekToDayRunner

from .arch import LightGBM


############################## Hot Parameters ##############################

DATA_DIR = os.path.join(REPO_ROOT, "data")
DATA_PATH = os.path.join(DATA_DIR, "load/SFO2_2016_2018_total_load.csv")

DATA_NAME = "SMART-DS-SFO2"

INPUT_LEN = 672
OUTPUT_LEN = 96

TRAIN_VAL_TEST_RATIO = [0.6, 0.2, 0.2]

NORM_EACH_CHANNEL = True
RESCALE = True
NULL_VAL = 0.0

MODEL_ARCH = LightGBM

MODEL_PARAM = {
    "seq_len": INPUT_LEN,
    "pred_len": OUTPUT_LEN,
    "enc_in": 1,

    # 96 = 1 day
    # 672 = 1 week
    "lag_indices": [
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 11,
        12, 15, 23,
        24, 47, 95,
        96, 97, 98, 99,
        191, 192, 193,
        287, 288, 289,
        383, 384, 385,
        479, 480, 481,
        575, 576, 577,
        671
    ],

    "use_stat_features": True,
    "use_time_features": False,

    "lgb_params": {
        "objective": "regression",
        "boosting_type": "gbdt",
        "n_estimators": 20,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "max_depth": 5,
        "n_jobs": 4,
        "random_state": 2026,
        "verbosity": -1,
    }

}

NUM_EPOCHS = 1


############################## General Configuration ##############################

CFG = EasyDict()

CFG.DESCRIPTION = "SMART-DS with LightGBM in SFO2"
CFG.GPU_NUM = 0

CFG.RUNNER = LightGBMWeekToDayRunner


############################## Dataset Configuration ##############################

CFG.DATASET = EasyDict()

CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = MyPowerDataset

CFG.DATASET.PARAM = EasyDict({
    "data_path": DATA_PATH,
    "train_val_test_ratio": TRAIN_VAL_TEST_RATIO,
    "input_len": INPUT_LEN,
    "output_len": OUTPUT_LEN,
})


############################## Scaler Pre-computation ##############################

full_data_df = pd.read_csv(DATA_PATH)
df_data = full_data_df.iloc[:, 1:]

train_ratio = TRAIN_VAL_TEST_RATIO[0]
train_len = int(len(df_data) * train_ratio)
train_data = df_data.iloc[:train_len]

train_mean = np.mean(train_data.values, axis=0, dtype=np.float64)
train_std = np.std(train_data.values, axis=0, dtype=np.float64)


############################## Scaler Configuration ##############################

CFG.SCALER = EasyDict()

CFG.SCALER.TYPE = PrecomputedZScoreScaler
CFG.SCALER.PARAM = {
    "mean": train_mean,
    "std": train_std,
    "norm_each_channel": True,
    "rescale": True
}


############################## Model Configuration ##############################

CFG.MODEL = EasyDict()

CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM

CFG.MODEL.FORWARD_FEATURES = [0]
CFG.MODEL.TARGET_FEATURES = [0]


############################## Metrics Configuration ##############################

CFG.METRICS = EasyDict()

CFG.METRICS.FUNCS = EasyDict({
    "MAE": masked_mae,
    "MAPE": masked_mape
})

CFG.METRICS.TARGET = "MAE"
CFG.METRICS.NULL_VAL = NULL_VAL


############################## Training Configuration ##############################

CFG.TRAIN = EasyDict()

CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS

CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    "checkpoints",
    MODEL_ARCH.__name__,
    "_".join([
        DATA_NAME,
        str(CFG.TRAIN.NUM_EPOCHS),
        str(INPUT_LEN),
        str(OUTPUT_LEN)
    ])
)

CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {
    "lr": 0.0,
    "weight_decay": 0.0,
}

CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    "milestones": [1],
    "gamma": 1.0
}

CFG.TRAIN.CLIP_GRAD_PARAM = {
    "max_norm": 0.0
}

CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True


############################## Validation Configuration ##############################

CFG.VAL = EasyDict()

CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64


############################## Test Configuration ##############################

CFG.TEST = EasyDict()

CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64


############################## Evaluation Configuration ##############################

CFG.EVAL = EasyDict()
CFG.EVAL.USE_GPU = False
