'''
nohup python experiments/train.py -c baselines/Informer/SMART-DS-SFO1.py --gpus 0,1,2,3 > logs/Informer_smartds_SFO1.out 2>&1 &
'''
import os
import sys
import torch
from easydict import EasyDict
import pandas as pd
import numpy as np
FILE_DIR = os.path.dirname(os.path.abspath(__file__))  
BASICTS_DIR = os.path.abspath(os.path.join(FILE_DIR, "..", ".."))  # .../BasicTS
REPO_ROOT = os.path.abspath(os.path.join(BASICTS_DIR, ".."))       # .../elebaseline          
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
from power.multi_day_dataset_loader.TSLoaderWeekToDayF import PureTSPowerDataset as MyPowerDataset
from power.runner.PrecomputedZScoreScaler import PrecomputedZScoreScaler


from .arch import Informer
############################## Hot Parameters ##############################
# Dataset & Metrics configuration
DATA_DIR = os.path.join(REPO_ROOT, "data")
DATA_PATH = os.path.join(DATA_DIR, "load/SFO1_2016_2018_total_load.csv")
DATA_NAME = 'SMART-DS-SFO1' 
INPUT_LEN = 672
OUTPUT_LEN = 96
TRAIN_VAL_TEST_RATIO = [0.6, 0.2, 0.2]
NORM_EACH_CHANNEL = True
RESCALE = True
NULL_VAL = 0.0
# Model architecture and parameters
MODEL_ARCH = Informer
NUM_NODES = 1
MODEL_PARAM = {
    "enc_in": NUM_NODES,                              # num nodes
    "dec_in": NUM_NODES,
    "c_out": NUM_NODES,
    "seq_len": INPUT_LEN,           # input sequence length
    "label_len": INPUT_LEN//2,       # start token length used in decoder
    "out_len": OUTPUT_LEN,          # prediction sequence length\
    "factor": 3,                                # probsparse attn factor
    "d_model": 512,
    "n_heads": 8,
    "e_layers": 2,                              # num of encoder layers
    # "e_layers": [4, 2, 1],                    # for InformerStack
    "d_layers": 1,                              # num of decoder layers
    "d_ff": 2048,
    "dropout": 0.05,
    "attn": 'prob',                             # attention used in encoder, options:[prob, full]
    "embed": "timeF",                           # [timeF, fixed, learned]
    "activation": "gelu",
    "output_attention": False,
    "distil": True,                             # whether to use distilling in encoder, using this argument means not using distilling
    "mix": True,                                # use mix attention in generative decoder
    "num_time_features": 4,                     # number of used time features [time_of_day, day_of_week, day_of_month, day_of_year]
    "time_of_day_size": 96,
    "day_of_week_size": 7,
    "day_of_month_size": 31,
    "day_of_year_size": 366
    }
NUM_EPOCHS = 300

############################## General Configuration ##############################
CFG = EasyDict()
# General settings
CFG.DESCRIPTION = 'SMART-DS with Informer (in SFO1)'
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
full_df = pd.read_csv(DATA_PATH, usecols=["TotalPower_kW"])
full_df["TotalPower_kW"] = (full_df["TotalPower_kW"]
                  .astype(str)
                  .str.replace(",", "")
                  .astype(np.float32))

full_df = full_df.dropna()

train_len = int(len(full_df) * TRAIN_VAL_TEST_RATIO[0])
train_series = full_df.iloc[:train_len, 0].values     # ndarray

train_mean = train_series.mean()
train_std  = train_series.std()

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
CFG.MODEL.FORWARD_FEATURES = [0,1,2,3,4]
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
