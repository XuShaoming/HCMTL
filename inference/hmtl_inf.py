import sys
sys.path.append("../")
import os
import argparse
import logging
import math
import torch
from utils.YParams import YParams
from utils.data import load_dataset, SampleData, get_pred_agg_non_overlap, remove_zero_std
from models.LSTM_HMTL import LSTM_HMTL
from models.LSTM_HMTL_PE import LSTM_HMTL_PE
import numpy as np
torch.manual_seed(0)

def get_device(preferred_device=None):
    if preferred_device is not None and torch.cuda.is_available():
        device = torch.device(preferred_device)
    elif torch.cuda.is_available():
        device = torch.device(f'cuda:{torch.cuda.current_device()}')
    else:
        device = torch.device("cpu")
    return device

parser = argparse.ArgumentParser()
parser.add_argument("--yaml_config", default='../config/caravan.yaml', type=str)
parser.add_argument("--config", default='base', type=str)
parser.add_argument("--device", default=0, type=int)
args = parser.parse_args()
params = YParams(os.path.abspath(args.yaml_config), args.config)
customer = params.customer

# RUN INFO
run_nums = params.run_nums
# MODEL INFO
architecture = params.architecture
select=params.select
# DIRECTORIES - DATA
DATA_DIR = params.DATA_DIR
DATASET = params.DATASET
RESULT_DIR = params.RESULT_DIR
PREPROCESSED_DIR = os.path.join(DATA_DIR, DATASET, "PREPROCESSED")
RAW_DIR = os.path.join(DATA_DIR, DATASET, "RAW")
# DIRECTORIES - EXPERIMENTS
EXPERIMENT_DIR = os.path.join(RESULT_DIR, DATASET, customer)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, 'MODEL')
IF_DIR = os.path.join(EXPERIMENT_DIR, 'IIF')
os.makedirs(IF_DIR, exist_ok=True)

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# Setup File Handler
file_handler = logging.FileHandler(os.path.join(EXPERIMENT_DIR, 'IIF',f"{architecture}.log"), 'w')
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

device = get_device(args.device)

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
dropout_ratio = params.dropout_ratio
n_basins = params.n_basins
# LABELS INFO
unknown = params.unknown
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

# Test data
file, index = "test", "train_index"
dataset = load_dataset(file, PREPROCESSED_DIR)
## Load data
data = dataset['data'][dataset[index]]
basin_ids = np.asarray(dataset['basin_list'])[dataset[index]]
nodes, days, _ = data.shape
logger.info(f'data.shape : {data.shape}')
data_static = data[:,:,static_channels]
data_dynamic = data[:,:,dynamic_channels]
data_state = data[:,:,state_channels]
data_output = data[:,:,output_channels]
## Normalize data
data_static = (data_static-train_data_means_static)/train_data_stds_static
data_dynamic = (data_dynamic-train_data_means_dynamic)/train_data_stds_dynamic
data_state = (data_state-train_data_means_state)/train_data_stds_state
data_output = (data_output-train_data_means_output)/train_data_stds_output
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
    basin_ids = basin_ids[n_basins_idx]
## Stride data
test_idx = np.arange(data.shape[1])
test_idx_arr = SampleData(test_idx,window,stride,0)
test_data_static = data_static[:,test_idx_arr]
test_data_dynamic = data_dynamic[:,test_idx_arr]
test_data_state = data_state[:,test_idx_arr]
test_data_output = data_output[:,test_idx_arr]
nodes, segs, window, _ = test_data_output.shape
logger.info(f'test_data_output.shape : {test_data_output.shape}')

# # BUILD MODEL
if architecture == 'stlstm_hmtl':
    model = LSTM_HMTL(
        input_dynamic_channels=len(dynamic_channels),
        input_static_channels=len(static_channels),
        code_dim=code_dim,
        n1_out=len(output_channels_names[0]),
        n2_out=len(output_channels_names[1]),
        n3_out=len(output_channels_names[2]),
        dropout=dropout_ratio,
        batch_first=True
        )
elif architecture == 'stlstm_hmtl_pe':
    model = LSTM_HMTL_PE(
        input_dynamic_channels=len(dynamic_channels),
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

segments_pred = []
sequences_pred = []
for run in run_nums:
    if select=='best':
        model_name = architecture+"{}_best".format(run)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, model_name), map_location=device))
    elif select=='final':
        model_name = architecture+"{}_final".format(run)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, model_name), map_location=device)['model_state_dict_fs'])
    else:
        raise ValueError("Select either 'best' or 'final'")
    model.eval()
    segment_true = np.ones((nodes, segs, window, len(output_channels)), dtype=np.float32)
    segment_pred = np.ones((nodes, segs, window, len(output_channels)), dtype=np.float32)
    for seg in range(segs):
        node_dynamic = test_data_dynamic[:, seg]
        node_static = test_data_static[:, seg]
        node_output = test_data_output[:, seg]
        for batch in range(math.ceil(nodes/batch_size)):
            batch_dynamic_input = torch.from_numpy(node_dynamic[batch*batch_size:(batch+1)*batch_size]).to(device)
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
            if architecture == 'stlstm_hmtl' or architecture == 'stlstm_hmtl_pe':
                batch_pred1, _, _, batch_pred2, _, _, batch_pred3, _, _ = \
                    model(x_dynamic=batch_dynamic_input, x_static=batch_static_input, state1=state1, state2=state2, state3=state3)
            else:
                raise ValueError("Architecture not supported")
            # STORE OUTPUT
            batch_label = batch_label.detach()
            batch_pred = torch.cat((batch_pred1, batch_pred2, batch_pred3), dim=-1).detach()
            segment_true[batch*batch_size:(batch+1)*batch_size, seg] = batch_label.cpu().numpy()
            segment_pred[batch*batch_size:(batch+1)*batch_size, seg] = batch_pred.cpu().numpy()

    segment_true = (segment_true*train_data_stds_output)+train_data_means_output
    segment_pred = (segment_pred*train_data_stds_output)+train_data_means_output
    segments_pred.append(segment_pred)
    # Convert segments back to time series
    sequence_pred = get_pred_agg_non_overlap(segment_pred, data_output, test_idx_arr, window, stride) 
    sequences_pred.append(sequence_pred)

sequence_true = get_pred_agg_non_overlap(segment_true, data_output, test_idx_arr, window, stride)
data_output = (data_output*train_data_stds_output)+train_data_means_output
assert(np.all(sequence_true == data_output))
sequences_pred = np.array(sequences_pred)
segments_pred = np.array(segments_pred)
np.save(os.path.join(IF_DIR, "{}_{}_{}_{}_{}".format(file, index,'agg_all','pred',select)), sequences_pred)
np.save(os.path.join(IF_DIR, "{}_{}_{}_{}_{}".format(file, index,'seg_all','pred',select)), segments_pred)
np.save(os.path.join(IF_DIR, "{}_{}_{}_{}".format(file, index,"sequence" ,"true")), sequence_true)
np.save(os.path.join(IF_DIR, "{}_{}_{}_{}".format(file, index,"segment" ,"true")), segment_true)
np.save(os.path.join(IF_DIR, f"{file}_{index}_basin_ids.npy"), basin_ids)
logger.info(f"Done - {args.config}")
