import sys
sys.path.append("../")
import os
import argparse
import logging
import time
import math
import random
import torch
from utils.YParams import YParams
from utils.data import load_dataset, SampleData, init_one_feat, remove_zero_std
from models.LSTM_HCMTL import LSTM_HCMTL
from models.LSTM_HMTL_CMB import LSTM_HMTL_CMB
import numpy as np
import matplotlib.pyplot as plt
import gc

parser = argparse.ArgumentParser()
parser.add_argument("--run_num", default='00', type=str)
parser.add_argument("--yaml_config", default='../config/caravan_tmp.yaml', type=str)
parser.add_argument("--config", default='camelsgb_sf_rmb', type=str)
parser.add_argument("--device", default=0, type=int)
args = parser.parse_args()
params = YParams(os.path.abspath(args.yaml_config), args.config)

# RUN INFO
run_num = args.run_num
# MODEL INFO
architecture = params.architecture
# DIRECTORIES - DATA
DATA_DIR = params.DATA_DIR
DATASET = params.DATASET
RESULT_DIR = params.RESULT_DIR
PREPROCESSED_DIR = os.path.join(DATA_DIR, DATASET, "PREPROCESSED")
RAW_DIR = os.path.join(DATA_DIR, DATASET, "RAW")
# DIRECTORIES - EXPERIMENTS
EXPERIMENT_DIR = os.path.join(RESULT_DIR, DATASET, args.config)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, 'MODEL')
if os.path.isdir(EXPERIMENT_DIR)==False:
    try:
        os.makedirs(EXPERIMENT_DIR)
    except OSError:
        pass
if os.path.isdir(MODEL_DIR)==False:
    try:
        os.makedirs(MODEL_DIR)
    except OSError:
        pass

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# Setup File Handler
file_handler = logging.FileHandler(os.path.join(RESULT_DIR, DATASET, args.config, f"{architecture}{run_num}.log"), 'w')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
# Setup Stream Handler (console)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
# Add handlers to logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

logger.info("------------------ Configuration ------------------")
logger.info("Configuration file: "+args.yaml_config)
logger.info("Configuration name: "+args.config)
for key, val in params.params.items():
    logger.info(str(key) + ' : ' + str(val))
logger.info("---------------------------------------------------")

if args.device == -1:
    device = torch.device("cpu")
else:
    device = args.device

# CHANNELS INFO
columns = np.load(os.path.join(RAW_DIR, "feature_names.npy"), allow_pickle=True)
static_channels_names = params.static_channels_names
dynamic_channels_names = params.dynamic_channels_names
state_channels_names = params.state_channels_names
output_channels_names = params.output_channels_names
output_channels_names_flat = [item for sublist in output_channels_names for item in sublist]

static_channels = [i for i, column in enumerate(columns) if column in static_channels_names]
dynamic_channels = [i for i, column in enumerate(columns) if column in dynamic_channels_names]
state_channels = [i for i, column in enumerate(columns) if column in state_channels_names]
output_channels = [i for i, column in enumerate(columns) if column in output_channels_names_flat]
assert(len(static_channels) == len(static_channels_names))
assert(len(dynamic_channels) == len(dynamic_channels_names))
assert(len(state_channels) == len(state_channels_names))
assert(len(output_channels) == len(output_channels_names_flat))

# HYPERPARAMETERS
window = params.window
stride = params.stride
code_dim = params.code_dim
batch_size = params.batch_size
epochs = params.epochs
learning_rate = params.learning_rate
lr_min = params.lr_min
dropout_ratio = params.dropout_ratio
scheduler = params.scheduler
tracker = params.tracker
n_basins = params.n_basins
# LABELS INFO
unknown = params.unknown
tr_year = params.tr_year

# LOAD means and stds
file, index = "train", "train_index"
dataset = load_dataset(file, PREPROCESSED_DIR)
train_data_means_static = dataset["train_data_means"][static_channels]
train_data_stds_static = dataset["train_data_stds"][static_channels]
train_data_means_static, train_data_stds_static = remove_zero_std(
    train_data_means_static, train_data_stds_static, static_channels, columns, logger)
train_data_means_dynamic = dataset["train_data_means"][dynamic_channels]
train_data_stds_dynamic = dataset["train_data_stds"][dynamic_channels]
train_data_means_dynamic, train_data_stds_dynamic = remove_zero_std(
    train_data_means_dynamic, train_data_stds_dynamic, dynamic_channels, columns, logger)
train_data_means_state = dataset["train_data_means"][state_channels]
train_data_stds_state = dataset["train_data_stds"][state_channels]
train_data_means_state, train_data_stds_state = remove_zero_std(
    train_data_means_state, train_data_stds_state, state_channels, columns, logger)
train_data_means_output = dataset["train_data_means"][output_channels]
train_data_stds_output = dataset["train_data_stds"][output_channels]
train_data_means_output, train_data_stds_output = remove_zero_std(
    train_data_means_output, train_data_stds_output, output_channels, columns, logger)

# Train data
data = dataset['data'][dataset[index]]
data_static = data[:,:,static_channels]
data_dynamic = data[:,:,dynamic_channels]
data_state = data[:,:,state_channels]
data_output = data[:,:,output_channels]
## Normalize data
data_static = (data_static-train_data_means_static)/train_data_stds_static
data_dynamic = (data_dynamic-train_data_means_dynamic)/train_data_stds_dynamic
data_state = (data_state-train_data_means_state)/train_data_stds_state
data_output = (data_output-train_data_means_output)/train_data_stds_output
data_init = data_output.copy()
if len(data_init.shape)==4:
    data_init = np.squeeze(data_init)
data_init[:,1:] = data_init[:,:-1]
## Control the training data size.
if tr_year * 365 < data_output.shape[1]:
    data_static = data_static[:, -tr_year*365:]
    data_dynamic = data_dynamic[:, -tr_year*365:]
    data_state = data_state[:, -tr_year*365:]
    data_output = data_output[:, -tr_year*365:]
    data_init = data_init[:, -tr_year*365:]
# Control the number of basins
if n_basins < data_output.shape[0]:
    state = np.random.get_state()
    # Set a specific seed for a chunk of code
    np.random.seed(42)
    n_basins_idx = np.random.choice(data_output.shape[0], n_basins, replace=False)
    # Restore the original state
    np.random.set_state(state)
    data_static = data_static[n_basins_idx]
    data_dynamic = data_dynamic[n_basins_idx]
    data_state = data_state[n_basins_idx]
    data_output = data_output[n_basins_idx]
## Stride data
train_idx = np.arange(data_output.shape[1])
train_idx_arr = SampleData(train_idx,window,stride,0)
train_data_static = data_static[:,train_idx_arr]
train_data_dynamic = data_dynamic[:,train_idx_arr]
train_data_state = data_state[:,train_idx_arr]
train_data_output = data_output[:,train_idx_arr]
train_data_init = data_init[:,train_idx_arr]
train_data_init = init_one_feat(train_data_init, np.arange(train_data_init.shape[-1]))

logger.info("train_data_static shape: {}".format(train_data_static.shape))
logger.info("train_data_dynamic shape: {}".format(train_data_dynamic.shape))
logger.info("train_data_state shape: {}".format(train_data_state.shape))
logger.info("train_data_output shape: {}".format(train_data_output.shape))
logger.info("train_data_init shape: {}".format(train_data_init.shape))

# Valid DATA
file, index = "valid", "train_index"
dataset = load_dataset(file, PREPROCESSED_DIR)
## Load data
data = dataset['data'][dataset[index]]
data_static = data[:,:,static_channels]
data_dynamic = data[:,:,dynamic_channels]
data_state = data[:,:,state_channels]
data_output = data[:,:,output_channels]
# Normalize data
data_static = (data_static-train_data_means_static)/train_data_stds_static
data_dynamic = (data_dynamic-train_data_means_dynamic)/train_data_stds_dynamic
data_state = (data_state-train_data_means_state)/train_data_stds_state
data_output = (data_output-train_data_means_output)/train_data_stds_output
data_init = data_output.copy()
if len(data_init.shape)==4:
    data_init = np.squeeze(data_init)
data_init[:,1:] = data_init[:,:-1]
## Stride data
valid_idx = np.arange(data_output.shape[1])
valid_idx_arr = SampleData(valid_idx,window,stride,0)
valid_data_static = data_static[:,valid_idx_arr]
valid_data_dynamic = data_dynamic[:,valid_idx_arr]
valid_data_state = data_state[:,valid_idx_arr]
valid_data_output = data_output[:,valid_idx_arr]
valid_data_init = data_init[:,valid_idx_arr]
valid_data_init = init_one_feat(valid_data_init, np.arange(valid_data_init.shape[-1]))

logger.info("valid_data_static shape: {}".format(valid_data_static.shape))
logger.info("valid_data_dynamic shape: {}".format(valid_data_dynamic.shape))
logger.info("valid_data_state shape: {}".format(valid_data_state.shape))
logger.info("valid_data_output shape: {}".format(valid_data_output.shape))
logger.info("valid_data_init shape: {}".format(valid_data_init.shape))

# Delete dataset to free up memory
del dataset
del data
del data_static
del data_dynamic
del data_state
del data_output
gc.collect()

# # BUILD MODEL
if architecture == 'stlstm_hcmtl':
    model = LSTM_HCMTL(
        input_dynamic_1_channels=len(dynamic_channels)+1,
        input_dynamic_2_channels=len(dynamic_channels)+1,
        input_dynamic_3_channels=len(dynamic_channels)+1,
        input_static_channels=len(static_channels),
        code_dim=code_dim,
        n1_out=len(output_channels_names[0]),
        n2_out=len(output_channels_names[1]),
        n3_out=len(output_channels_names[2]),
        dropout=dropout_ratio,
        batch_first=True
        )
elif architecture == 'stlstm_hmtl_cmb':
    model = LSTM_HMTL_CMB(
        input_dynamic_1_channels=len(dynamic_channels)+1,
        input_dynamic_2_channels=len(dynamic_channels)+1,
        input_dynamic_3_channels=len(dynamic_channels)+1,
        input_static_channels=len(static_channels),
        code_dim=code_dim,
        n1_out=len(output_channels_names[0]),
        n2_out=len(output_channels_names[1]),
        n3_out=len(output_channels_names[2]),
        dropout=dropout_ratio,
        batch_first=True
        )
else:
    raise ValueError("Architecture not supported")

model = model.to(device)
pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
logger.info("#Parameters : {}".format(pytorch_total_params))
logger.info(f'model : {model}')
criterion = torch.nn.MSELoss(reduction="none")
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
if scheduler == 'ReduceLROnPlateau':
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=5)
elif scheduler == 'CosineAnnealingLR':
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_min)
else:
    lr_scheduler = None

# # TRAIN MODEL
train_loss = []
train_loss1 = []
train_loss2 = []
train_loss3 = []
valid_loss = []
valid_loss1 = []
valid_loss2 = []
valid_loss3 = []
min_loss = 10000
epoch_best = 0

train_time=0
for epoch in range(1,epochs+1):
    starttime=time.time()
    model.train()
    nodes, segs, window, _ = train_data_output.shape
    # GET RANDOM SEGMENTS
    random_segs = np.zeros((nodes, segs))
    for node in range(nodes):
        random_segs[node] = random.sample(range(segs), segs)
    random_segs = random_segs.astype(np.int64)
    # LOSS
    epoch_loss = 0
    epoch_loss1 = 0
    epoch_loss2 = 0
    epoch_loss3 = 0
    for seg in range(random_segs.shape[1]):
        node_dynamic = train_data_dynamic[np.arange(nodes), random_segs[:,seg]]
        node_init = train_data_init[np.arange(nodes), random_segs[:,seg]]
        node_static = train_data_static[np.arange(nodes), random_segs[:,seg]]
        node_output = train_data_output[np.arange(nodes), random_segs[:,seg]]
        random_batches = random.sample(range(node_output.shape[0]),node_output.shape[0])
        for batch in range(math.ceil(nodes/batch_size)):
            optimizer.zero_grad()
            # GET BATCH INPUT
            random_batch = random_batches[batch*batch_size:(batch+1)*batch_size]
            batch_dynamic_input = torch.from_numpy(node_dynamic[random_batch]).to(device)
            batch_init_input = torch.from_numpy(node_init[random_batch]).to(device)
            batch_dynamic_1_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,0].unsqueeze(-1)), dim=-1)
            batch_dynamic_2_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,1].unsqueeze(-1)), dim=-1)
            batch_dynamic_3_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,2].unsqueeze(-1)), dim=-1)
            batch_static_input = torch.from_numpy(node_static[random_batch]).to(device)
            # GET BATCH LABEL
            batch_label = torch.from_numpy(node_output[random_batch]).to(device)
            batch_label1 = batch_label[:, :, 0].unsqueeze(-1)
            batch_label2 = batch_label[:, :, 1].unsqueeze(-1)
            batch_label3 = batch_label[:, :, 2].unsqueeze(-1)
            # GET INITIAL STATE
            state1 = model.init_state(batch_label.shape[0])
            state2 = model.init_state(batch_label.shape[0])
            state3 = model.init_state(batch_label.shape[0])

            # GET OUTPUT
            if architecture == 'stlstm_hmtl' or architecture == 'stlstm_hmtl_v2': 
                batch_pred1, _, _, batch_pred2, _, _, batch_pred3, _, _ = \
                    model(x_dynamic=batch_dynamic_input, x_static=batch_static_input, state1=state1, state2=state2, state3=state3)
            elif architecture == 'stlstm_hcmtl' or architecture == 'stlstm_hmtl_cmb':
                batch_pred1, _, _, batch_pred2, _, _, batch_pred3, _, _ = \
                    model(x_dynamic_1=batch_dynamic_1_input, x_dynamic_2=batch_dynamic_2_input, x_dynamic_3=batch_dynamic_3_input, x_static=batch_static_input, state1=state1, state2=state2, state3=state3)
            else:
                raise ValueError("Architecture not supported")

            # CALCULATE LOSS
            batch_loss1 = criterion(batch_label1, batch_pred1)                                      # PER CHANNEL LOSS
            mask1 = (batch_label1!=unknown).float()                                                 # CREATE MASK
            batch_loss1 = batch_loss1 * mask1                                                       # MULTIPLY MASK
            batch_loss1 = torch.sum(batch_loss1)/torch.sum(mask1)                                   # MEAN SEGMENT LOSS
            batch_loss2 = criterion(batch_label2, batch_pred2)                                      # PER CHANNEL LOSS
            mask2 = (batch_label2!=unknown).float()                                                 # CREATE MASK
            batch_loss2 = batch_loss2 * mask2                                                       # MULTIPLY MASK
            batch_loss2 = torch.sum(batch_loss2)/torch.sum(mask2)                                   # MEAN SEGMENT LOSS
            batch_loss3 = criterion(batch_label3, batch_pred3)                                      # PER CHANNEL LOSS
            mask3 = (batch_label3!=unknown).float()                                                 # CREATE MASK
            batch_loss3 = batch_loss3 * mask3                                                       # MULTIPLY MASK
            batch_loss3 = torch.sum(batch_loss3)/torch.sum(mask3)                                   # MEAN SEGMENT LOSS
            batch_loss = batch_loss1 + batch_loss2 + batch_loss3
            # LOSS BACKPROPOGATE
            batch_loss.backward()
            optimizer.step()
            # AGGREGATE LOSS
            epoch_loss1 += batch_loss1.item()
            epoch_loss2 += batch_loss2.item()
            epoch_loss3 += batch_loss3.item()
            epoch_loss += batch_loss.item()

    epoch_loss /= ((batch+1)*(seg+1))
    epoch_loss1 /= ((batch+1)*(seg+1))
    epoch_loss2 /= ((batch+1)*(seg+1))
    epoch_loss3 /= ((batch+1)*(seg+1))
    logger.info('Epoch:{}\tTrain Loss1:{:.4f}\tTrain Loss2:{:.4f}\tTrain Loss3:{:.4f}'.format(epoch, epoch_loss1, epoch_loss2, epoch_loss3))
    logger.info('Epoch:{}\tTrain Loss:{:.4f}\tlr:{:.6f}'.format(epoch, epoch_loss, optimizer.param_groups[0]['lr']))
    train_loss.append(epoch_loss)
    train_loss1.append(epoch_loss1)
    train_loss2.append(epoch_loss2)
    train_loss3.append(epoch_loss3)
    endtime=time.time()
    train_time = train_time + endtime - starttime
    # SCORE ON VALIDATION SET
    model.eval()
    nodes, segs, window, _ = valid_data_output.shape
    epoch_loss = 0
    for seg in range(segs):
        node_dynamic = valid_data_dynamic[np.arange(nodes), seg]
        node_init = valid_data_init[np.arange(nodes), seg]
        node_static = valid_data_static[np.arange(nodes), seg]
        node_output = valid_data_output[np.arange(nodes), seg]
        for batch in range(math.ceil(nodes/batch_size)):
            # GET BATCH INPUT
            batch_dynamic_input = torch.from_numpy(node_dynamic[batch*batch_size:(batch+1)*batch_size]).to(device)
            batch_init_input = torch.from_numpy(node_init[batch*batch_size:(batch+1)*batch_size]).to(device)
            batch_dynamic_1_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,0].unsqueeze(-1)), dim=-1)
            batch_dynamic_2_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,1].unsqueeze(-1)), dim=-1)
            batch_dynamic_3_input = torch.cat((batch_dynamic_input, batch_init_input[:,:,2].unsqueeze(-1)), dim=-1)
            batch_static_input = torch.from_numpy(node_static[batch*batch_size:(batch+1)*batch_size]).to(device)
            # GET BATCH LABEL
            batch_label = torch.from_numpy(node_output[batch*batch_size:(batch+1)*batch_size]).to(device)
            batch_label1 = batch_label[:, :, 0].unsqueeze(-1)
            batch_label2 = batch_label[:, :, 1].unsqueeze(-1)
            batch_label3 = batch_label[:, :, 2].unsqueeze(-1)
            # GET INITIAL STATE
            state1 = model.init_state(batch_label.shape[0])
            state2 = model.init_state(batch_label.shape[0])
            state3 = model.init_state(batch_label.shape[0])
            # GET OUTPUT
            if architecture == 'stlstm_hmtl' or architecture == 'stlstm_hmtl_v2':
                batch_pred1, _, _, batch_pred2, _, _, batch_pred3, _, _ = \
                    model(x_dynamic=batch_dynamic_input, x_static=batch_static_input, state1=state1, state2=state2, state3=state3)
            elif architecture == 'stlstm_hcmtl' or architecture == 'stlstm_hmtl_cmb':
                batch_pred1, _, _, batch_pred2, _, _, batch_pred3, _, _ = \
                    model(x_dynamic_1=batch_dynamic_1_input, x_dynamic_2=batch_dynamic_2_input, x_dynamic_3=batch_dynamic_3_input, x_static=batch_static_input, state1=state1, state2=state2, state3=state3)
            else:
                raise ValueError("Architecture not supported")
            # CALCULATE LOSS
            batch_loss1 = criterion(batch_label1, batch_pred1)                                      # PER CHANNEL LOSS
            mask1 = (batch_label1!=unknown).float()                                                 # CREATE MASK
            batch_loss1 = batch_loss1 * mask1                                                       # MULTIPLY MASK
            batch_loss1 = torch.sum(batch_loss1)/torch.sum(mask1)                                   # MEAN SEGMENT LOSS

            batch_loss2 = criterion(batch_label2, batch_pred2)                                      # PER CHANNEL LOSS
            mask2 = (batch_label2!=unknown).float()                                                 # CREATE MASK
            batch_loss2 = batch_loss2 * mask2                                                       # MULTIPLY MASK
            batch_loss2 = torch.sum(batch_loss2)/torch.sum(mask2)                                   # MEAN SEGMENT LOSS
            
            batch_loss3 = criterion(batch_label3, batch_pred3)                                      # PER CHANNEL LOSS
            mask3 = (batch_label3!=unknown).float()                                                 # CREATE MASK
            batch_loss3 = batch_loss3 * mask3                                                       # MULTIPLY MASK
            batch_loss3 = torch.sum(batch_loss3)/torch.sum(mask3)                                   # MEAN SEGMENT LOSS

            batch_loss = batch_loss1 + batch_loss2 + batch_loss3

            # AGGREGATE LOSS
            epoch_loss1 += batch_loss1.item()
            epoch_loss2 += batch_loss2.item()
            epoch_loss3 += batch_loss3.item()
            epoch_loss += batch_loss.item()

    epoch_loss /= ((batch+1)*(seg+1))
    epoch_loss1 /= ((batch+1)*(seg+1))
    epoch_loss2 /= ((batch+1)*(seg+1))
    epoch_loss3 /= ((batch+1)*(seg+1))
    logger.info('Epoch:{}\tVal Loss1:{:.4f}\tVal Loss2:{:.4f}\tVal Loss3:{:.4f}'.format(epoch, epoch_loss1, epoch_loss2, epoch_loss3))
    logger.info("Epoch:{}\tVal Loss:{:.4f}\tMin Loss:{:.4f}".format(epoch,epoch_loss, min_loss))

    valid_loss.append(epoch_loss)
    valid_loss1.append(epoch_loss1)
    valid_loss2.append(epoch_loss2)
    valid_loss3.append(epoch_loss3)

    if tracker == 'all':
        track_loss = valid_loss
    elif tracker == 'sno':
        track_loss = valid_loss1
    elif tracker == 'sw':
        track_loss = valid_loss2
    elif tracker == 'sf':
        track_loss = valid_loss3
    else:
        raise ValueError("Tracker not supported")

    if min_loss>=track_loss[-1]:
        min_loss = track_loss[-1]
        epoch_best = epoch
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, architecture+run_num+'_best'))
    if scheduler == 'ReduceLROnPlateau':
        lr_scheduler.step(track_loss[-1])
    elif scheduler == 'CosineAnnealingLR':
        lr_scheduler.step()
    else:
        pass

logger.info("total Training time: {:.4f}s".format(train_time))
logger.info("Training time: {:.4f}s/epoch".format(train_time/epoch))

torch.save({'epoch': epoch,
            'train_losses': train_loss,
            'train_losses1': train_loss1,
            'train_losses2': train_loss2,
            'train_losses3': train_loss3,
            'val_losses': valid_loss,
            'val_losses1': valid_loss1,
            'val_losses2': valid_loss2,
            'val_losses3': valid_loss3,
            'train_time': train_time,
            'model_state_dict_fs': model.state_dict(),
            }, os.path.join(MODEL_DIR, architecture+run_num+'_final'))
    
# PLOT LOSS
fig = plt.figure()
ax1 = fig.add_subplot(111)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE")
# PLOT best epoch
ax1.vlines(epoch_best-1, 0, np.max(valid_loss), colors='r')
ax1.plot(train_loss, color='red', label=f"Total TRAIN LOSS, tracker: {tracker}")
ax1.plot(train_loss1, color='blue', label=output_channels_names[0][0])
ax1.plot(train_loss2, color='green', label=output_channels_names[1][0])
ax1.plot(train_loss3, color='orange', label=output_channels_names[2][0])
ax1.legend(loc="upper right")
plt.tight_layout(pad=0.0,h_pad=0.0,w_pad=0.0)
plt.savefig(os.path.join(EXPERIMENT_DIR, "TRAIN_{}{}_SCORE.png".format(architecture, run_num)), format = "png")
plt.close()

fig = plt.figure()
ax1 = fig.add_subplot(111)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE")
# PLOT best epoch
ax1.vlines(epoch_best-1, 0, np.max(valid_loss), colors='r')
ax1.plot(valid_loss, color='red', label=f"Total VAL LOSS, tracker: {tracker}")
ax1.plot(valid_loss1, color='blue', label=output_channels_names[0][0])
ax1.plot(valid_loss2, color='green', label=output_channels_names[1][0])
ax1.plot(valid_loss3, color='orange', label=output_channels_names[2][0])
ax1.legend(loc="upper right")
plt.tight_layout(pad=0.0,h_pad=0.0,w_pad=0.0)
plt.savefig(os.path.join(EXPERIMENT_DIR, "VAL_{}{}_SCORE.png".format(architecture, run_num)), format = "png")
plt.close()


