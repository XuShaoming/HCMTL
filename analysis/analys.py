import sys
sys.path.append("../")
import os
import argparse
import logging
from utils.YParams import YParams
from utils.data import load_dataset
from utils.metrics import per_node_RMSE_segment, per_node_R2_segment, per_node_RMSE, per_node_R2
from utils import plotutils
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--yaml_config", default='../config/caravan.yaml', type=str)
parser.add_argument("--config", default='gb_sf_analy', type=str)
args = parser.parse_args()
params = YParams(os.path.abspath(args.yaml_config), args.config)

methods_sel_id = np.array([0,1])

unknown = params.unknown
select =  params.select
output_names = params.output_names
name = params.name
name_idx = output_names.index(name)
experiments = params.experiments

# DIRECTORIES - DATA
customer = params.customer
DATA_DIR = params.DATA_DIR
DATASET = params.DATASET
RESULT_DIR = params.RESULT_DIR
PREPROCESSED_DIR = os.path.join(DATA_DIR, DATASET, "PREPROCESSED")
RAW_DIR = os.path.join(DATA_DIR, DATASET, "RAW")
EXPERIMENT_DIR = os.path.join(RESULT_DIR, DATASET, customer)
SAVE_DIR = os.path.join(RESULT_DIR, DATASET, customer, select)
if os.path.isdir(SAVE_DIR)==False:
    try:
        os.makedirs(SAVE_DIR)
    except OSError:
        pass

if DATASET == 'camels_caravan_merged' or DATASET == 'caravan_camels':
    region = 'USA'
elif DATASET == 'caravan_camelsgb':
    region = 'Great Britain'
elif DATASET == 'caravan_lamah':
    region = 'Austria'
elif DATASET == 'caravan_camelsbr':
    region = 'Brazil'
else:
    raise ValueError(f"Unknown dataset {DATASET}")

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# Setup File Handler
file_handler = logging.FileHandler(os.path.join(RESULT_DIR, DATASET, customer, f"{name}_{select}.log"), 'w')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
# Setup Stream Handler (console)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
# Add handlers to logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

colors = [
    "red", "blue", "lime", "yellow", "cyan",
    "magenta", "orange", "purple", "lime", "pink",
    "teal", "lavender", "brown", "beige", "maroon"
]

# methods_style = [(experiment[0]+f'_{experiment[2]}', experiment[3], experiment[4], experiment[5])  for experiment in experiments]
methods_style = [(experiment[6], experiment[3], experiment[4], experiment[5])  for experiment in experiments]
colors = ['black'] + [style[1] for style in methods_style]
colors = np.array(colors)
methods = np.array([method[0] for method in methods_style])
logger.info(methods)
# file, index = "test", "train_index"
file = params.file
index = params.index
dataset = load_dataset(file, PREPROCESSED_DIR)
indices = dataset[index]
nodes = len(indices)
exps_id_R2 = (1,0)
exps_id_RMSE = (0,1)

exps_segment = []
exps_sequence = []

EXPERIMENT_DIR = os.path.join(RESULT_DIR, DATASET, experiments[0][0])
IF_DIR = os.path.join(EXPERIMENT_DIR, 'IIF')
segment_true = np.load(os.path.join(IF_DIR, "{}_{}_{}_{}.npy".format(file, index,"segment" ,"true")),allow_pickle=False)
sequence_true = np.load(os.path.join(IF_DIR, "{}_{}_{}_{}.npy".format(file, index,"sequence" ,"true")),allow_pickle=False)
if 'MTL' in experiments[0][1]:
    segment_true = segment_true[:,:,:,:,name_idx][:,:,:,:,None]
    sequence_true = sequence_true[:,:,:,name_idx][:,:,:,None]

for experiment in experiments:
    exp_name = experiment[0]
    task = experiment[1]
    inference = experiment[2]
    print(exp_name, task, inference)
    EXPERIMENT_DIR = os.path.join(RESULT_DIR, DATASET, exp_name)
    IF_DIR = os.path.join(EXPERIMENT_DIR, inference)
    segments_pred = np.load(os.path.join(IF_DIR, "{}_{}_{}_{}_{}.npy".format(file, index,"seg_all","pred",select)),allow_pickle=False)
    sequences_pred = np.load(os.path.join(IF_DIR, "{}_{}_{}_{}_{}.npy".format(file, index,"agg_all","pred",select)),allow_pickle=False)
    if 'MTL' in task:
        segments_pred = segments_pred[:,:,:,:,name_idx][:,:,:,:,None]
        sequences_pred = sequences_pred[:,:,:,name_idx][:,:,:,None]
    # Ensemble
    exps_segment.append(np.mean(segments_pred, axis=0))
    exps_sequence.append(np.mean(sequences_pred,axis=0))

# Convert to numpy array
exps_segment = np.array(exps_segment)
exps_sequence = np.array(exps_sequence)
# Replace all negative values with zero
assert(np.all(sequence_true>=0))
exps_segment = np.maximum(exps_segment, 0)
exps_sequence = np.maximum(exps_sequence, 0)

if name == 'sf':
    unit = 'mm/day'
elif name == 'sno':
    unit = 'mm'
elif name == 'sw':
    unit = 'dm3/m3'
    exps_segment = exps_segment * 1000
    exps_sequence = exps_sequence * 1000
    segment_true = segment_true * 1000
    sequence_true = sequence_true * 1000

# Segment analysis
logger.info("\nsegment analysis")
exps_segment_RMSE = []
exps_segment_R2 = []
for i, method in enumerate(methods):
    basins_RMSE = per_node_RMSE_segment(segment_true, exps_segment[i], unknown)
    basins_R2 = per_node_R2_segment(segment_true, exps_segment[i], unknown)
    exps_segment_RMSE.append(basins_RMSE)
    exps_segment_R2.append(basins_R2)
    logger.info(f"{name} - segment analysis - {method}")
    logger.info(f"\tRMSE:  median {np.median(basins_RMSE):.3f} mean {np.mean(basins_RMSE):.3f} std {np.std(basins_RMSE):.3f} ({unit})")
    logger.info(f"\tR2: median {np.median(basins_R2):.3f} mean {np.mean(basins_R2):.3f} std {np.std(basins_R2):.3f}") 
    logger.info(f"\tR2: median {np.median(basins_R2[basins_R2>=0]):.3f} mean {np.mean(basins_R2[basins_R2>=0]):.3f} std {np.std(basins_R2[basins_R2>=0]):.3f} (hide negative)")
    logger.info(f"\tNumber of R2<0 : {np.sum(basins_R2<0)}")

exps_segment_RMSE = np.asarray(exps_segment_RMSE)
if args.config == 'camels_sf_analy':
    exps_segment_RMSE_process = np.minimum(exps_segment_RMSE, 5)
else:
    exps_segment_RMSE_process = exps_segment_RMSE

exps_segment_R2 = np.asarray(exps_segment_R2)
exps_segment_R2_process = np.maximum(exps_segment_R2, 0)

plotutils.analyze_by_size(
    methods=methods,
    exps_RMSE=exps_segment_RMSE,
    exps_R2=exps_segment_R2,
    indices=indices,
    name=name,
    logger=logger
)

plotutils.plot_metric_trend(
    metric_data = exps_segment_RMSE_process[methods_sel_id], 
    methods = methods[methods_sel_id],
    colors = colors[[0]+list(methods_sel_id+1)],
    title = f"RMSE Values Across Basins Ordered by Increasing Streamflow ({region})",
    xlable="",
    ylable = "Streamflow RMSE (mm/day)",
    save_dir = os.path.join(SAVE_DIR, f"{name}_segment_RMSE_trend_{region}")
)

plotutils.plot_metric_trend(
    metric_data = exps_segment_R2_process[methods_sel_id], 
    methods = methods[methods_sel_id],
    colors = colors[[0]+list(methods_sel_id+1)],
    title = f"NSE Values Across Basins Ordered by Increasing Streamflow ({region})",
    xlable="",
    ylable = "Streamflow NSE",
    save_dir = os.path.join(SAVE_DIR, f"{name}_segment_R2_trend_{region}")
)

plotutils.plot_best_worst(
    exps_segment = exps_segment,
    segment_true = segment_true,
    metric_data = exps_segment_R2,
    exps_id = exps_id_R2,
    seg_ids = range(8, 9),
    methods = methods, 
    colors = colors, 
    save_dir = os.path.join(SAVE_DIR, f"{name}_"),
    metric_name = "R2")

plotutils.plot_best_worst(
    exps_segment = exps_segment,
    segment_true = segment_true,
    metric_data = exps_segment_RMSE,
    exps_id = exps_id_RMSE,
    seg_ids = range(8, 9),
    methods = methods, 
    colors = colors, 
    save_dir = os.path.join(SAVE_DIR, f"{name}_"),
    metric_name = "RMSE")

# R2 Plot empirical cummulative density
plotutils.plot_empirical_cdf(
    exps_values = exps_segment_R2, 
    methods_style = methods_style, 
    save_path = os.path.join(SAVE_DIR, f"{name}_segment_R2_CDF"), 
    title = f"Empirical CDF of R-Squared across {nodes} river basins")

# R2 Plot violin
plotutils.plot_violin(
    exps_values = exps_segment_R2, 
    methods_style = methods_style, 
    save_path = os.path.join(SAVE_DIR, f"{name}_segment_R2_violin.png"), 
    title = f"Empirical CDF of R-Squared across {nodes} river basins")

# R2: Scatter matrix
plotutils.scatter_matrix_with_diagonal_line(
    exps_metric = exps_segment_R2, 
    methods_style = methods_style, 
    title_suffix = "R2 (segments)", 
    save_path = os.path.join(SAVE_DIR, f"{name}_segment_R2_scatterplot"))

# RMSE: Scatter matrix
plotutils.scatter_matrix_with_diagonal_line(
    exps_metric = exps_segment_RMSE, 
    methods_style = methods_style, 
    title_suffix = "RMSE (segments)", 
    save_path = os.path.join(SAVE_DIR, f"{name}_segment_RMSE_scatterplot"))

'''
Keep last part of segments to recreate the time series
'''
# Sequence analysis
logger.info(f"****************************************")
logger.info(f"{name} - sequence analysis")
exps_sequence_RMSE = []
exps_sequence_R2 = []
low = 0
high = sequence_true.shape[1]
period = range(low, high)
for i, method in enumerate(methods):
    basins_RMSE = per_node_RMSE(sequence_true[:,period][:,:,None], exps_sequence[i][:,period][:,:,None], unknown)
    basins_R2 = per_node_R2(sequence_true[:,period][:,:,None], exps_sequence[i][:,period][:,:,None], unknown)
    exps_sequence_RMSE.append(basins_RMSE.squeeze())
    exps_sequence_R2.append(basins_R2.squeeze())
    logger.info(f"{name} - sequence analysis - {method}")
    logger.info(f"\tRMSE:  median {np.median(basins_RMSE):.3f} mean {np.mean(basins_RMSE):.3f} std {np.std(basins_RMSE):.3f} ({unit})")
    logger.info(f"\tR2: median {np.median(basins_R2):.3f} mean { np.mean(basins_R2):.3f} std {np.std(basins_R2):.3f}")  
    logger.info(f"\tR2: median {np.median(basins_R2[basins_R2>=0]):.3f} mean {np.mean(basins_R2[basins_R2>=0]):.3f} std {np.std(basins_R2[basins_R2>=0]):.3f} (hide negative)")
    logger.info(f"\tNumber of R2<0 : {np.sum(basins_R2<0)}")


exps_sequence_RMSE = np.asarray(exps_sequence_RMSE)
best_id = np.argmin(exps_sequence_RMSE[methods_sel_id], axis=0)
unique_values, counts = np.unique(best_id, return_counts=True)
count_dict_rmse = dict(zip(unique_values, counts))

if args.config == 'camels_sf_analy' or args.config == 'merged_sf_analy':
    exps_sequence_RMSE_process = np.minimum(exps_sequence_RMSE, 3)
    orders = np.argsort(exps_sequence_RMSE_process[0])
    exps_sequence_RMSE_process = exps_sequence_RMSE_process[:,orders]
else:
    exps_sequence_RMSE_process = exps_sequence_RMSE

exps_sequence_R2 = np.asarray(exps_sequence_R2)
best_id = np.argmax(exps_sequence_R2[methods_sel_id], axis=0)
unique_values, counts = np.unique(best_id, return_counts=True)
count_dict_r2 = dict(zip(unique_values, counts))
exps_sequence_R2_process = np.maximum(exps_sequence_R2, 0)
orders = np.argsort(-exps_sequence_R2_process[0])
exps_sequence_R2_process = exps_sequence_R2_process[:,orders]

exps_sequence_R2_subset = exps_sequence_R2_process[methods_sel_id]
methods_style_subset = [methods_style[i] for i in methods_sel_id]

plotutils.analyze_by_size(
    methods=methods,
    exps_RMSE=exps_sequence_RMSE,
    exps_R2=exps_sequence_R2,
    indices=indices,
    name=name,
    logger=logger
)

plotutils.plot_metric_trend(
    metric_data = exps_sequence_RMSE_process[methods_sel_id], 
    methods = methods[methods_sel_id],
    colors = colors[[0]+list(methods_sel_id+1)],
    title = f"HCMTL achieves the lowest RMSEs in 123 out of 319 basins in {region}",
    xlable = "Basins (Ordered by Increasing RMSEs)",
    ylable = "Streamflow RMSE (mm/day)",
    save_dir = os.path.join(SAVE_DIR, f"{name}_sequence_RMSE_trend_{region}")
)

plotutils.plot_metric_trend(
    metric_data = exps_sequence_R2_process[methods_sel_id], 
    methods = methods[methods_sel_id],
    colors = colors[[0]+list(methods_sel_id+1)],
    title = f"HCMTL achieves the highest NSEs in 123 out of 319 basins in {region}",
    xlable="Basins (Ordered by Decreasing NSEs)",
    ylable = "NSE",
    save_dir = os.path.join(SAVE_DIR, f"{name}_sequence_R2_trend_{region}")
)

# R2 Plot empirical cummulative density
plotutils.plot_empirical_cdf(
    exps_values = exps_sequence_R2_subset, 
    methods_style = methods_style_subset, 
    save_path = os.path.join(SAVE_DIR, f"{name}_sequence_R2_CDF"), 
    title = f"Cumulative density functions of NSE across {nodes} river basins")

# R2 Plot violin
plotutils.plot_violin(
    exps_values = exps_sequence_R2, 
    methods_style = methods_style, 
    save_path = os.path.join(SAVE_DIR, f"{name}_sequence_R2_violin.png"), 
    title = f"Empirical CDF of R-Squared across {nodes} river basins")

plotutils.plot_best_worst_sequence(
    exps_sequence = exps_sequence[:,:,:][:,:,:,None],
    sequence_true = sequence_true[:,:][:,:,None],
    metric_data = exps_sequence_R2,
    exps_id = exps_id_R2,
    period = np.arange(int(365*0),int(365*2)),
    methods = methods, 
    colors = colors, 
    save_dir = os.path.join(SAVE_DIR, f"{name}_"),
    metric_name = "R2")

plotutils.plot_best_worst_sequence(
    exps_sequence = exps_sequence[:,:,:][:,:,:,None],
    sequence_true = sequence_true[:,:][:,:,None],
    metric_data = exps_sequence_RMSE,
    exps_id = exps_id_RMSE,
    period = np.arange(int(365*0),int(365*2)),
    methods = methods, 
    colors = colors, 
    save_dir = os.path.join(SAVE_DIR, f"{name}_"),
    metric_name = "RMSE")

# Scatter matrix
plotutils.scatter_matrix_with_diagonal_line(
    exps_metric = exps_sequence_R2, 
    methods_style = methods_style, 
    title_suffix = "R2 (time series)", 
    save_path = os.path.join(SAVE_DIR, f"{name}_sequence_R2_scatterplot"))

plotutils.scatter_matrix_with_diagonal_line(
    exps_metric = exps_sequence_RMSE,
    methods_style = methods_style, 
    title_suffix = "RMSE (time series)", 
    save_path = os.path.join(SAVE_DIR, f"{name}_sequence_RMSE_scatterplot"))