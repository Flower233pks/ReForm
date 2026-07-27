import os
import sys
import torch
from easydict import EasyDict
import pandas as pd
import numpy as np

FILE_DIR = os.path.dirname(os.path.abspath(__file__))  
BASICTS_DIR = os.path.abspath(os.path.join(FILE_DIR,".."))  
REPO_ROOT = os.path.abspath(os.path.join(BASICTS_DIR, ".."))       
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from basicts.metrics import masked_mae, masked_mape

from power.runner.MoEWeekToDayRunner import MoEWeekToDayRunner
from .arch import ReForm_Stage2
from power.multi_day_dataset_loader.TSMultiContextLoaderWeekToDay import MyPowerDataset
from power.runner.PrecomputedZScoreScaler import PrecomputedZScoreScaler

DATA_DIR = os.path.join(REPO_ROOT, "data")
TS_PATH = os.path.join(DATA_DIR, "load/SFO4_2016_2018_total_load.csv")
CTX_PATH = os.path.join(DATA_DIR, "era5/era5_land_SFO4_2016_2018.npz")
MASK_PATH = os.path.join(DATA_DIR, "mask/era5_land_SFO4_2016_2018_nan_mask.npy")
CALENDAR_PATH = os.path.join(DATA_DIR, "calendar_america_2016_2018.csv")

DATA_NAME = 'WeekToDay_SMART-DS-SFO4'
INPUT_LEN = 672
OUTPUT_LEN = 96
TRAIN_VAL_TEST_RATIO = [0.6, 0.2, 0.2]
NULL_VAL = 0.0
NUM_EPOCHS = 60

MODEL_ARCH = ReForm_Stage2
MODEL_PARAM = {
    "input_seq_len": INPUT_LEN,
    "output_seq_len": OUTPUT_LEN,
    "patch_size": 8,
    "weather_patch_size": 2,
    "embed_dim": 64,
    "weather_in_channel": 5,
    "num_layers": 8,
    "num_heads": 8,
    "mlp_ratio": 4,
    "dropout": 0.1,
    "spatial_grid_size": (16, 21),
    "mask_path": MASK_PATH,
    
    "context_dim": 9,
    "num_groups": 7,
    "group_embed_dim": 8,
    "context_hidden_dim": 32,
    
    "num_experts": 16,
    "expert_hidden_dim": 64,
    
    "freeze_backbone": True,
}

############################## General Configuration ##############################
CFG = EasyDict()
CFG.DESCRIPTION = 'Stage 2: Calendar Residual Correction for SMART-DS-SFO4'
CFG.GPU_NUM = 6
CFG.RUNNER = MoEWeekToDayRunner

############################## Scaler Pre-computation ##############################
full_data_df = pd.read_csv(TS_PATH)
df_data = full_data_df.iloc[:, 1:]
train_len = int(len(df_data) * TRAIN_VAL_TEST_RATIO[0])
train_data = df_data.iloc[:train_len]

train_mean = np.mean(train_data.values, axis=0, dtype=np.float64)
train_std = np.std(train_data.values, axis=0, dtype=np.float64)

ctx_npz = np.load(CTX_PATH)
weather = ctx_npz["weather_data"].astype(np.float64)
train_T_ctx = int(weather.shape[0] * TRAIN_VAL_TEST_RATIO[0])
train_weather = weather[:train_T_ctx]

ctx_mean = np.nanmean(train_weather, axis=(0, 1, 2), dtype=np.float64)
ctx_std = np.nanstd(train_weather, axis=(0, 1, 2), dtype=np.float64)

############################## Dataset Configuration ##############################
CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = MyPowerDataset
CFG.DATASET.PARAM = EasyDict({
    'ts_path': TS_PATH,
    'ctx_path': CTX_PATH,
    'calendar_path': CALENDAR_PATH, 
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
    'pure_ts' : False,
    'ctx_mean': ctx_mean,
    'ctx_std': ctx_std
})


############################## Scaler & Model & Metrics ##############################
CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = PrecomputedZScoreScaler
CFG.SCALER.PARAM = {
    "mean": train_mean,
    "std": train_std,
    "norm_each_channel": True,
    "rescale": True
}

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = [0]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

############################## Training Configuration ##############################
CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    'checkpoints',
    MODEL_ARCH.__name__,
    '_'.join([DATA_NAME, str(CFG.TRAIN.NUM_EPOCHS), str(INPUT_LEN), str(OUTPUT_LEN)])
)
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.001, "weight_decay": 0.0001}

CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [1, 25], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {'max_norm': 5.0}

CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True

############################## Validation & Test ##############################
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

CFG.EVAL = EasyDict()
CFG.EVAL.USE_GPU = True
CFG.EVAL.SAVE_DAILY_SPLITS = ['train', 'val', 'test']
CFG.EVAL.VAL_KEEP_STRATEGY = 'last'
CFG.EVAL.WRITE_TEST_ONLY_FILE = True
