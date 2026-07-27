'''
nohup python experiments/train.py -c baselines/PatchTST/SMART-DS-SFO4.py --gpus 4,5,6,7 > logs/PatchTST_smartds_SFO4.out 2>&1 &
'''
import os
import sys
import torch
from easydict import EasyDict
import pandas as pd
import numpy as np
FILE_DIR = os.path.dirname(os.path.abspath(__file__))  
BASICTS_DIR = os.path.abspath(os.path.join(FILE_DIR, "..", ".."))  # .../BasicTS
REPO_ROOT = os.path.abspath(os.path.join(BASICTS_DIR, ".."))       # .../          
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


_called = False

def debug_masked_mape(prediction: torch.Tensor,
                      target: torch.Tensor,
                      null_val: float = np.nan):
    global _called
    if not _called:
        print("\n[DEBUG MAPE] prediction mean/std:",
              prediction.mean().item(), prediction.std().item())
        print("[DEBUG MAPE] target     mean/std:",
              target.mean().item(), target.std().item(), "\n")
        _called = True
   
    return masked_mape(prediction, target, null_val)


from basicts.metrics import masked_mae, masked_mape
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings

from power.runner.WeekToDayRunner import WeekToDayRunner
from power.multi_day_dataset_loader.TSLoaderWeekToDay import PureTSPowerDataset as MyPowerDataset
from power.runner.PrecomputedZScoreScaler import PrecomputedZScoreScaler


from .arch import PatchTST
############################## Hot Parameters ##############################
# Dataset & Metrics configuration
DATA_DIR = os.path.join(REPO_ROOT, "data")
DATA_PATH = os.path.join(DATA_DIR, "load/SFO4_2016_2018_total_load.csv")
DATA_NAME = 'SMART-DS-SFO4' 
INPUT_LEN = 672
OUTPUT_LEN = 96
TRAIN_VAL_TEST_RATIO = [0.6, 0.2, 0.2]
NORM_EACH_CHANNEL = True
RESCALE = True
NULL_VAL = 0.0
# Model architecture and parameters
MODEL_ARCH = PatchTST
NUM_NODES = 1
MODEL_PARAM = {
    "enc_in": NUM_NODES,                        # num nodes
    "seq_len": INPUT_LEN,           # input sequence length
    "pred_len": OUTPUT_LEN,         # prediction sequence length
    "e_layers": 3,                              # num of encoder layers
    "n_heads": 16,
    "d_model": 128,
    "d_ff": 256,
    "dropout": 0.2,
    "fc_dropout": 0.2,
    "head_dropout": 0.0,
    "patch_len": 16,
    "stride": 8,
    "individual": 0,                            # individual head; True 1 False 0
    "padding_patch": "end",                     # None: None; end: padding on the end
    "revin": 1,                                 # RevIN; True 1 False 0
    "affine": 0,                                # RevIN-affine; True 1 False 0
    "subtract_last": 0,                         # 0: subtract mean; 1: subtract last
    "decomposition": 0,                         # decomposition; True 1 False 0
    "kernel_size": 25,                          # decomposition-kernel
}
NUM_EPOCHS = 300

############################## General Configuration ##############################
CFG = EasyDict()
# General settings
CFG.DESCRIPTION = 'SMART-DS with PatchTST (in SFO4)'
CFG.GPU_NUM = 4 # Number of GPUs to use (0 for CPU mode)
# Runner
CFG.RUNNER = WeekToDayRunner

############################## Dataset Configuration ##############################
CFG.DATASET = EasyDict()
# Dataset settings
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = MyPowerDataset

CFG.DATASET.PARAM = EasyDict({
    'data_path': DATA_PATH,
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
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
    "std":  train_std,
    "norm_each_channel": True,
    "rescale": True
}

############################## Model Configuration ##############################
CFG.MODEL = EasyDict()
# Model settings
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = [0]
CFG.MODEL.TARGET_FEATURES = [0]

############################## Metrics Configuration ##############################

CFG.METRICS = EasyDict()
# Metrics settings
CFG.METRICS.FUNCS = EasyDict({
                                'MAE' : masked_mae,
                                'MAPE': masked_mape
                            })
CFG.METRICS.TARGET = 'MAE'
#CFG.METRICS.FUNCS["MAPE"] = debug_masked_mape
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
# Optimizer settings
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {
    "lr": 0.0003,
    "weight_decay": 0.0001,
}
# Learning rate scheduler settings
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    "milestones": [1, 25],
    "gamma": 0.5
}
CFG.TRAIN.CLIP_GRAD_PARAM = {
    'max_norm': 5.0
}
# Train data loader settings
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 8
CFG.TRAIN.DATA.SHUFFLE = True

############################## Validation Configuration ##############################
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 8

############################## Test Configuration ##############################
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 8

############################## Evaluation Configuration ##############################

CFG.EVAL = EasyDict()

# Evaluation parameters
CFG.EVAL.USE_GPU = True # Whether to use GPU for evaluation. Default: True
