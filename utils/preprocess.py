
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import pairwise_distances
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

def visualize_nan_years(data, dataset, column, columns, years, VIS_DIR):
    """
    Visualizes the number of NaN values per year in a specified channel of the data as a table.

    Parameters:
    data (numpy.ndarray): The data array.
    dataset (str): The name of the dataset.
    column (str): The name of the column.
    columns (list of str): The names of the columns.
    years (list): a list years to consider for NaN calculation.
    VIS_DIR (str): The directory where the output image will be saved.

    Returns:
    None
    """
    years_len = len(years)
    if isinstance(columns, np.ndarray):
        columns = columns.tolist()
    channel = columns.index(column)
    data_channel = data[:, :, channel]
    basin_nan_year = np.zeros((data_channel.shape[0], years_len))

    for i in range(data_channel.shape[0]):
        for j in range(years_len):
            basin_nan_year[i, j] = np.sum(np.isnan(data_channel[i][j * 365:(j + 1) * 365]))

    fig, ax = plt.subplots(figsize=(20, 10))
    cax = ax.imshow(basin_nan_year, aspect='auto', cmap='viridis')

    # Add white lines to separate the years
    for j in range(years_len - 1):
        ax.axvline(x=j + 0.5, color='white', linewidth=2)

    ax.set_xlabel('Year')
    ax.set_ylabel('Cell')
    ax.set_title(f'NaN Counts Per Year for {column} - {dataset}')

    # Set x-ticks to use the years array
    ax.set_xticks(np.arange(years_len))
    ax.set_xticklabels(years, rotation=45)

    plt.colorbar(cax, ax=ax, orientation='vertical')
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f"{column}_nan_years_{dataset}.png"))
    plt.close()

def plot_rc_mackay(data, date, dataset, train_years, test_years, static_channels, VIS_DIR):
    """
    Plots the RC Mackay plot for static features.

    Parameters:
    data (numpy.ndarray): The data array.
    date (numpy.ndarray): Array of dates corresponding to the data.
    dataset (str): The name of the dataset.
    train_years (list of int): List of training years.
    test_years (list of int): List of testing years.
    static_channels (list of int): List of static feature channels.
    VIS_DIR (str): The directory where the output image will be saved.

    Returns:
    None
    """
    total_data = data[:, np.where(date == pd.Timestamp(train_years[0], 10, 1, 0).date())[0][0]:
                      np.where(date == pd.Timestamp(test_years[-1], 10, 1, 0).date())[0][0]]
    static_features = total_data[:, 0, static_channels]
    static_dist = pairwise_distances(static_features)
    static_dist_sparse = static_dist.copy()
    mean_static = np.nanmean(static_dist_sparse)
    static_dist_sparse[static_dist >= mean_static] = 1
    static_dist_sparse[static_dist < mean_static] = 0
    static_dist_sparse = csr_matrix(static_dist_sparse)
    row_permutation = reverse_cuthill_mckee(static_dist_sparse)
    dummy = static_dist[row_permutation, :][:, row_permutation]

    fig = plt.figure(figsize=(8, 8))
    fontsize = 20
    im = plt.imshow(dummy)
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    for t in cbar.ax.get_yticklabels():
        t.set_fontsize(fontsize * 0.75)
    plt.title(f"Pairwise Dist w Static - {dataset}", fontsize=fontsize)
    plt.xlabel("Catchments({})".format(dummy.shape[0]), fontsize=fontsize)
    plt.ylabel("Catchments({})".format(dummy.shape[0]), fontsize=fontsize)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f"static_rcm_{dataset}.png"))
    plt.close()

def plot_node_flow(node_flow, indices, filename, dataset, VIS_DIR, factor=4, fontsize=10, width=0.4):
    """
    Plots and saves a bar chart for node flow data.

    Parameters:
    node_flow (numpy.ndarray): The node flow data array.
    indices (list of int): The indices corresponding to the node flow data.
    filename (str): The name of the file to save the plot as.
    dataset (str): The name of the dataset.
    VIS_DIR (str): The directory where the output image will be saved.
    factor (int, optional): The factor to scale the figure size. Default is 4.
    fontsize (int, optional): The font size for the x-tick labels. Default is 10.
    width (float, optional): The width of the bars in the bar chart. Default is 0.4.

    Returns:
    None
    """
    fig = plt.figure(figsize=(node_flow.shape[0] // factor, node_flow.shape[0] // (factor * 2)))
    ax = fig.add_subplot(111)
    ax.set_xticks(range(len(node_flow[:, 0])))
    ax.set_xticklabels(indices, fontsize=fontsize, rotation=90)
    ax.bar(np.array(range(len(node_flow))), node_flow[:, 0], width=width, color="Green", label="Mean")
    ax.bar(np.array(range(len(node_flow))), node_flow[:, 1], width=width, color="Blue", label="Median")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f'{filename}-{dataset}.png'))
    plt.close()

def plot_features(data, basin_index, col_1, col_2, columns, dataset, VIS_DIR):
    """
    Plots and saves a graph for the dynamic feature of a specified basin.

    Parameters:
    data (numpy.ndarray): The data array.
    basin_index (int): The index of the basin to plot.
    col_1 (str): The name of the first column to plot.
    col_2 (str): The name of the second column to plot.
    columns (list of str): The names of the columns corresponding to the channels.
    dataset (str): The name of the dataset.
    VIS_DIR (str): The directory where the output image will be saved.

    Returns:
    None
    """
    if isinstance(columns, np.ndarray):
        columns = columns.tolist()

    index_1 = columns.index(col_1)
    index_2 = columns.index(col_2)

    fig = plt.figure(figsize=(10, 4))
    fontsize = 10
    ax = fig.add_subplot(111)
    ax.plot(data[basin_index, :, index_1], label=col_1)
    ax.plot(data[basin_index, :, index_2], label=col_2)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, f"basin_{basin_index}-{dataset}.png"))
    plt.close()

# # CREATE STRIDED DATA
def createStridedData(date, data, window, stride):
	strided_data = np.zeros((data.shape[0], 2*(len(date)//window), window, data.shape[-1])).astype(np.float32)
	i = 0
	k = 0
	while i<len(date):
		strided_data[:, k] = data[:, i:i+window]
		k += 1
		if strided_data[:, k].shape == data[:, i+stride:i+stride+window].shape:
			strided_data[:, k] = data[:, i+stride:i+stride+window]
			k += 1
		i = i+window
	strided_data = strided_data[:, :k]
	return strided_data