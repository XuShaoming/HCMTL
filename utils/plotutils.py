"""
This file is part of the accompanying code to our manuscript:

Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., Nearing, G., "Benchmarking
a Catchment-Aware Long Short-Term Memory Network (LSTM) for Large-Scale Hydrological Modeling".
submitted to Hydrol. Earth Syst. Sci. Discussions (2019)

You should have received a copy of the Apache-2.0 license along with the code. If not,
see <https://opensource.org/licenses/Apache-2.0>
"""

import os
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shapely.geometry import Point
from geopandas import GeoDataFrame
import geopandas as gpd
import seaborn as sns

def analyze_by_size(methods, exps_RMSE, exps_R2, indices, name, logger):
    nodes = len(indices)
    threshold = nodes // 3
    sizes = ['small', 'medium', 'large']
    for j, size in enumerate(sizes):
        logger.info(f"\n{name} - {size} streams analysis")
        for i, method in enumerate(methods):            
            logger.info(f"{method} - {size} streams analysis:")
            logger.info(f"\tRMSE:median {np.median(exps_RMSE[i,j*threshold:(j+1)*threshold]):.3f},mean {np.mean(exps_RMSE[i,j*threshold:(j+1)*threshold]):.3f},std {np.std(exps_RMSE[i,j*threshold:(j+1)*threshold]):.3f}")
            logger.info(f"\tR2: median {np.median(exps_R2[i,j*threshold:(j+1)*threshold]):.3f}, mean {np.mean(exps_R2[i,j*threshold:(j+1)*threshold]):.3f}, std {np.std(exps_R2[i,j*threshold:(j+1)*threshold]):.3f}")
                            
            logger.info(f"\tNumber of R2 < 0: {np.sum(exps_R2[i,j*threshold:(j+1)*threshold] < 0)}")

def plot_metric_trend(metric_data, methods, colors, title, xlable, ylable, save_dir):
    fig = plt.figure(figsize=(8, 8))
    basin_ids = np.arange(len(metric_data[0]))
    for i, method in enumerate(methods):
        if method == 'STL' or method == 'HCMTL':
            plt.plot(basin_ids, metric_data[i], label=method, marker='.', alpha=0.7, color=colors[i+1],linestyle='None')
        else:
            plt.plot(basin_ids, metric_data[i], label=method, marker='.', alpha=0.7, color=colors[i+1], linestyle='None', markersize=3)

    plt.xlabel(xlable, fontsize=14)
    plt.ylabel(ylable, fontsize=14)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir))
    plt.show()
    plt.close()

def plot_best_worst(exps_segment, segment_true, metric_data, exps_id, seg_ids, methods, colors, save_dir, metric_name):
    diff = metric_data[exps_id[0]] - metric_data[exps_id[1]],
    sorted_basins = np.argsort(diff).flatten()
    for basin_idx, condition in [(-1, "best"), (0, "worst")]:
        basin = sorted_basins[basin_idx]
        for segID in seg_ids:
            fig = plt.figure(figsize=(12, 3))
            plt.title(f"Basin:{basin}, Segment:{segID}")
            plt.plot(segment_true[basin, segID , :,0], label="Observed", c=colors[0], marker='.', linestyle='None')
            for i, method in enumerate(methods):
                if i in exps_id:
                    plt.plot(exps_segment[i, basin, segID ,:, 0], label=f"{method}, {metric_name} {metric_data[i, basin]:.3f}", c=colors[i+1], alpha=0.7)
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_dir + f"segment_{metric_name}_{condition}")
            plt.show()
            plt.close()

def plot_best_worst_sequence(exps_sequence, sequence_true, metric_data, exps_id, period, methods, colors, save_dir, metric_name):
    diff = metric_data[exps_id[0]] - metric_data[exps_id[1]]
    sorted_basins = np.argsort(diff).flatten()
    for basin_idx, condition in [(-1, "best"), (0, "worst")]:
        basin = sorted_basins[basin_idx]
        fig = plt.figure(figsize=(12, 3))
        plt.title(f"Basin {basin}, period: {(period[0], period[-1])}")
        plt.plot(period,sequence_true[basin, period , 0], label="Observed",c=colors[0],marker='.', markersize=3, linestyle='None')
        for i, method in enumerate(methods):
            if i in exps_id:
                plt.plot(period,exps_sequence[i,basin, period ,0], label=f"{method}, {metric_name} {metric_data[i, basin]:.3f}", c=colors[i+1], alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir + f"sequence_{metric_name}_{condition}_{period[0]}to{period[-1]}")
        plt.show()
        plt.close()

def ecdf(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate empirical cummulative density function
    
    Parameters
    ----------
    x : np.ndarray
        Array containing the data
    
    Returns
    -------
    x : np.ndarray
        Array containing the sorted metric values
    y : np.ndarray]
        Array containing the sorted cdf values
    """
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1) / float(len(xs))
    return xs, ys

def plot_empirical_cdf(exps_values, methods_style, save_path, title):
    methods = [method[0] for method in methods_style]
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, values in enumerate(exps_values):
        bin_, cdf_ = ecdf(values)
        ax.plot(bin_, cdf_, label=methods[i], c=methods_style[i][1], linestyle=methods_style[i][2])
    ax.set_xlim(0, 1)
    ax.grid(True)
    ax.legend(loc='upper left', fontsize=14, handlelength=2)
    ax.set_xlabel('NSE', fontsize=14)
    ax.set_ylabel('CDF', fontsize=14)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_boxplot(exps_values, methods_style, save_path, title):
    methods = [method[0] for method in methods_style]
    
    # Prepare the data for the boxplot
    data = []
    for method, values in zip(methods, exps_values):
        for value in values:
            data.append((method, value))
    # Create a DataFrame
    df = pd.DataFrame(data, columns=['Method', 'Value'])
    # Remove outliers using IQR method
    def remove_outliers(df):
        Q1 = df['Value'].quantile(0.25)
        Q3 = df['Value'].quantile(0.75)
        IQR = Q3 - Q1
        return df[(df['Value'] >= Q1 - 1 * IQR) & (df['Value'] <= Q3 + 1 * IQR)]
    df_filtered = df.groupby('Method').apply(remove_outliers).reset_index(drop=True)
    # Plot the boxplot
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Method', y='Value', data=df_filtered, palette="Set2")
    plt.title(title, fontsize=13)
    plt.xlabel('Method')
    plt.ylabel('Values')
    plt.xticks(rotation=45)
    plt.tight_layout()
    # Save the plot
    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_violin(exps_values, methods_style, save_path, title):
    methods = [method[0] for method in methods_style]
    colors = [method[1] for method in methods_style]
    
    # Prepare the data for the violin plot
    data = []
    for method, values in zip(methods, exps_values):
        for value in values:
            data.append((method, value))
    
    # Create a DataFrame
    df = pd.DataFrame(data, columns=['Method', 'Value'])
    
    # Remove outliers using IQR method
    def remove_outliers(df):
        Q1 = df['Value'].quantile(0.25)
        Q3 = df['Value'].quantile(0.75)
        IQR = Q3 - Q1
        return df[(df['Value'] >= Q1 - 1.5 * IQR) & (df['Value'] <= Q3 + 1.5 * IQR)]

    df_filtered = df.groupby('Method').apply(remove_outliers).reset_index(drop=True)
    
    # Create a custom color palette
    palette = dict(zip(methods, colors))
    
    # Plot the violin plot
    plt.figure(figsize=(10, 6))
    sns.violinplot(x='Method', y='Value', data=df_filtered, palette=palette, cut=0, order=methods)
    plt.title(title, fontsize=13)
    plt.xlabel('Method')
    plt.ylabel('Values')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(save_path)


def scatter_matrix_with_diagonal_line(exps_metric, methods_style, title_suffix, save_path):
    def adjust_pairplot_limits(g, lower_limit=None, upper_limit=None):
        """Adjusts the limits of the axes for a seaborn pairplot."""
        for ax in g.axes.flatten():
            ax.set_xlim(lower_limit, upper_limit)
            ax.set_ylim(lower_limit, upper_limit)
            ax.plot([lower_limit, upper_limit], [lower_limit, upper_limit], 'k--', alpha=0.75, zorder=10)
            ax.set_xticks(np.linspace(lower_limit, upper_limit, 5))
            ax.set_yticks(np.linspace(lower_limit, upper_limit, 5))
    methods = [method[0] for method in methods_style]
    data = {method: np.maximum(0, exps_metric[i]) for i, method in enumerate(methods)}
    df = pd.DataFrame(data)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # min_value = df.min().min()
    # max_value = df.max().max()
    min_value = df.quantile(0.01).min()
    max_value = df.quantile(0.99).max()
    g = sns.pairplot(df, plot_kws={'s': 10})
    adjust_pairplot_limits(g, lower_limit=min_value, upper_limit=max_value)
    # Rotate x-axis tick labels
    for ax in g.axes.flatten():
        for label in ax.get_xticklabels():
            label.set_rotation(45)
    plt.tight_layout()
    plt.suptitle(f'Scatterplot Matrix of {title_suffix}')
    plt.savefig(save_path)
    plt.show()
    plt.close()

# ## Map 
def customize_marker_color(mid, methods_style):
    return methods_style[mid][1], methods_style[mid][3]

def plot_best_prediction_map(indices, exps_metric, metric, methods_style, map_shapefile_path, latlong_path, save_path):
    nodes = len(indices)
    if metric == 'R2':
        mids = np.argmax(exps_metric, axis=0)
    elif metric == 'RMSE':
        mids = np.argmin(exps_metric, axis=0)
    else:
        raise ValueError(f"Invalid metric: {metric}")
    # Generate custom color map
    lower_n, higher_n = 50, 50
    lower = plt.cm.seismic(np.linspace(0, 0.5, lower_n))
    upper = plt.cm.seismic(np.linspace(1 - 0.5, 1, higher_n))
    colors_map = np.vstack((lower, upper))
    # tmap = plt.get_cmap('terrain_map_white')
    tmp = matplotlib.colors.LinearSegmentedColormap.from_list('terrain_map_white', colors_map)

    # Load and process the geographic data
    latlong = np.load(latlong_path, allow_pickle=True)
    df = pd.DataFrame(latlong, columns=["lat", "long"])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    geometry = [Point(xy) for xy in zip(df['long'], df['lat'])]
    gdf = GeoDataFrame(df, geometry=geometry, crs='epsg:4326').to_crs(crs='epsg:32630')

    gdf_points = gdf.iloc[indices]
    gdf_points.insert(3, 'mid', mids)
    
    # Load region data
    region = gpd.read_file(map_shapefile_path)
    
    # Plotting
    fig, ax = plt.subplots(figsize=(8, 8))
    region.plot(ax=ax, color='#737373')
    labeled_mids = set()

    for idx, row in gdf_points.sort_values(by='mid').iterrows():
        color, marker = customize_marker_color(row['mid'], methods_style)
        if row['mid'] not in labeled_mids:
            ax.plot(row['geometry'].x, row['geometry'].y, marker=marker, markersize=4, color=color, linestyle='none', alpha=0.8, label=methods_style[row['mid']][0])
            labeled_mids.add(row['mid'])
        else:
            ax.plot(row['geometry'].x, row['geometry'].y, marker=marker, markersize=4, color=color, alpha=0.8)

    # Create custom legend elements
    legend_elements = [Line2D([0], [0], marker=methods_style[mid][3], color='#aaaaaa', markerfacecolor=methods_style[mid][1], markersize=8, linestyle='none', label="{}, {}".format(np.sum(mids == mid), methods_style[mid][0])) for mid in range(len(methods_style))]
    
    plt.legend(loc="lower left", fontsize=10, facecolor='#ffffff', handles=legend_elements)
    plt.title(f'{nodes} basins, {metric}' )
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_difference_map_R2(indices, exps_metric, metric, methods, exps_id,map_shapefile_path, latlong_path, save_path):
    nodes = len(indices)
    colors_map = np.vstack((
        plt.cm.seismic(np.linspace(0, 0.5, 50)),  # Lower half from blue to white
        plt.cm.seismic(np.linspace(1-0.5, 1, 50)) # Upper half from white to red
    ))
    tmap = matplotlib.colors.LinearSegmentedColormap.from_list('terrain_map_white', colors_map)

    # Calculate differences in measures
    diff_measures = exps_metric[exps_id[0]] - exps_metric[exps_id[1]]
    good_count = np.sum(diff_measures >= 0)
    bound = np.max(np.abs(diff_measures))
    threshold = len(indices) // 3

    # Load and process geographic data
    latlong = np.load(latlong_path, allow_pickle=True)
    df = pd.DataFrame(latlong, columns=["lat", "long"])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df['geometry'] = [Point(xy) for xy in zip(df['long'], df['lat'])]
    gdf = GeoDataFrame(df, crs='epsg:4326').to_crs(crs='epsg:32630')
    gdf_points = gdf.loc[indices].copy()  # Using .copy() to ensure it's not a view
    gdf_points['diff'] = diff_measures

    # Load and plot the region map
    region = gpd.read_file(map_shapefile_path)
    fig, ax = plt.subplots(figsize=(8, 8))
    region.plot(ax=ax, color='#737373')

    # # Plot differences
    gdf_points.iloc[:threshold].plot(ax=ax,column='diff',marker='o',cmap=tmap,vmin=-bound,vmax=bound,
                                    markersize=15,legend=True,label=f"{threshold} small streams")
    gdf_points.iloc[threshold:2*threshold].plot(ax=ax, column='diff',marker='^',cmap=tmap,vmin=-bound,
                                                vmax=bound,markersize=15,label=f"{threshold} medium streams")
    gdf_points.iloc[2*threshold:].plot(ax=ax, column='diff',marker='s',cmap=tmap,vmin=-bound,
                                    vmax=bound,markersize=15, label=f"{nodes-2*threshold} large streams")

    plt.legend(loc="upper left", fontsize=10, facecolor='#ffffff')
    plt.title(f"{methods[exps_id[0]]} is better than {methods[exps_id[1]]} on {good_count} basins\nTotal: {len(indices)} basins")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

def plot_streams_map(indices, map_shapefile_path, latlong_path, save_path):
    # Load and process geographic data
    latlong = np.load(latlong_path, allow_pickle=True)
    df = pd.DataFrame(latlong, columns=["lat", "long"])
    df['geometry'] = [Point(xy) for xy in zip(df['long'], df['lat'])]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    gdf = GeoDataFrame(df, crs='epsg:4326').to_crs(crs='epsg:32630')
    gdf_points = gdf.loc[indices].copy()  # Using .copy() to ensure it's not a view

    # Load and plot the region map
    region = gpd.read_file(map_shapefile_path)
    fig, ax = plt.subplots(figsize=(8, 8))
    region.plot(ax=ax, color='#dddddd')  # Light grey background for the map

    # Calculate thresholds for stream sizes
    nodes = len(indices)
    threshold = nodes // 3

    # Plot categorized streams based on their indices
    marker_styles = ['o', '^', 's']  # Circle, triangle up, square
    labels = ['small streams', 'medium streams', 'large streams']
    sizes = [10, 15, 20]  # Different sizes for different stream categories
    colors = ['#1f78b4', '#33a02c', '#e31a1c']  # Blue, green, red
    for i, marker in enumerate(marker_styles):
        start = i * threshold
        end = nodes if i == 2 else start + threshold
        gdf_points.iloc[start:end].plot(ax=ax, marker=marker, color=colors[i], markersize=sizes[i],
                                        label=f"{end - start} {labels[i]}")

    plt.legend(loc="upper left", fontsize=10, facecolor='#ffffff')
    plt.title(f"Stream Sizes Distribution\nTotal: {nodes} basins")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()


def get_shape_collections(data: Dict):
    shapes = []

    for points in data.values():
        shapes.append(Polygon(np.array([points['lons'], points['lats']]).T, closed=True))

    collection = PatchCollection(shapes)
    collection.set_facecolor('#eeeeee')
    collection.set_edgecolor('black')
    collection.set_linewidth(0.2)

    return collection


model_draw_style = {
    'ealstm_NSE': {
        'ensemble_color': '#1b9e77',
        'single_color': '#b3e2cd',
        'linestyle': '-',
        'marker': 's',
        'label': 'EA-LSTM NSE'
    },
    'ealstm_MSE': {
        'ensemble_color': '#1b9e77',
        'single_color': '#b3e2cd',
        'linestyle': '--',
        'marker': 's',
        'label': 'EA-LSTM MSE'
    },
    'lstm_NSE': {
        'ensemble_color': '#d95f02',
        'single_color': '#fdcdac',
        'linestyle': '-',
        'marker': 's',
        'label': 'LSTM NSE'
    },
    'lstm_MSE': {
        'ensemble_color': '#d95f02',
        'single_color': '#fdcdac',
        'linestyle': '--',
        'marker': 's',
        'label': 'LSTM MSE'
    },
    'lstm_no_static_MSE': {
        'ensemble_color': '#7570b3',
        'single_color': '#cbd5e8',
        'linestyle': '--',
        'marker': '^',
        'label': 'LSTM (no static inputs) MSE'
    },
    'lstm_no_static_NSE': {
        'ensemble_color': '#7570b3',
        'single_color': '#cbd5e8',
        'linestyle': '-',
        'marker': '^',
        'label': 'LSTM (no static inputs) NSE'
    },
    'SAC_SMA': {
        'color': '#e7298a',
        'linestyle': '-.',
        'marker': None,
        'label': 'SAC-SMA'
    },
    'VIC_basin': {
        'color': '#66a61e',
        'linestyle': '-.',
        'marker': None,
        'label': 'VIC (basin-wise calibrated)'
    },
    'VIC_conus': {
        'color': '#66a61e',
        'linestyle': '-.',
        'marker': None,
        'label': 'VIC (CONUS-wide calibrated)'
    },
    'mHm_basin': {
        'color': '#e6ab02',
        'linestyle': '-.',
        'marker': None,
        'label': 'mHm (basin-wise calibrated)'
    },
    'mHm_conus': {
        'color': '#e6ab02',
        'linestyle': '-.',
        'marker': None,
        'label': 'mHm (CONUS-wide calibrated)'
    },
    'HBV_lb': {
        'color': '#a6761d',
        'linestyle': '-.',
        'marker': 'x',
        'label': 'HBV lower bound (n=1000 uncalibrated)'
    },
    'HBV_ub': {
        'color': '#a6761d',
        'linestyle': '-.',
        'marker': None,
        'label': 'HBV upper bound (n=100 calibrated)'
    },
    'q_sim_fuse_900': {
        'color': '#666666',
        'linestyle': '-.',
        'marker': None,
        'label': 'FUSE (900)'
    },
    'q_sim_fuse_902': {
        'color': '#666666',
        'linestyle': '-.',
        'marker': '.',
        'label': 'FUSE (902)'
    },
    'q_sim_fuse_904': {
        'color': '#666666',
        'linestyle': '-.',
        'marker': 'd',
        'label': 'FUSE (904)'
    }
}

model_specs = {
    'ealstm_MSE': {
        'model': 'ealstm',
        'loss': 'MSELoss'
    },
    'ealstm_NSE': {
        'model': 'ealstm',
        'loss': 'NSELoss'
    },
    'lstm_MSE': {
        'model': 'lstm',
        'loss': 'MSELoss'
    },
    'lstm_NSE': {
        'model': 'lstm',
        'loss': 'NSELoss'
    },
    'lstm_no_static_MSE': {
        'model': 'lstm_no_static',
        'loss': 'MSELoss'
    },
    'lstm_no_static_NSE': {
        'model': 'lstm_no_static',
        'loss': 'NSELoss'
    }
}

attribute_draw_style = {
    # soil features
    'silt_frac': {
        'color': '#ffffe5',
        'marker': 'v'
    },
    'soil_depth_pelletier': {
        'color': '#fff7bc',
        'marker': 'v'
    },
    'clay_frac': {
        'color': '#fee391',
        'marker': 'v'
    },
    'soil_conductivity': {
        'color': '#fec44f',
        'marker': 'v'
    },
    'max_water_content': {
        'color': '#fe9929',
        'marker': 'v'
    },
    'geol_permeability': {
        'color': '#ec7014',
        'marker': 'v'
    },
    'soil_porosity': {
        'color': '#cc4c02',
        'marker': 'v'
    },
    'sand_frac': {
        'color': '#993404',
        'marker': 'v'
    },
    'soil_depth_statsgo': {
        'color': '#662506',
        'marker': 'v'
    },
    'carbonate_rocks_frac': {
        'color': '#000000',
        'marker': 'v'
    },
    # climate indices
    'p_seasonality': {
        'color': '#fff7fb',
        'marker': 'o'
    },
    'low_prec_dur': {
        'color': '#ece7f2',
        'marker': 'o'
    },
    'aridity': {
        'color': '#d0d1e6',
        'marker': 'o'
    },
    'pet_mean': {
        'color': '#a6bddb',
        'marker': 'o'
    },
    'frac_snow': {
        'color': '#74a9cf',
        'marker': 'o'
    },
    'low_prec_freq': {
        'color': '#3690c0',
        'marker': 'o'
    },
    'p_mean': {
        'color': '#0570b0',
        'marker': 'o'
    },
    'high_prec_dur': {
        'color': '#045a8d',
        'marker': 'o'
    },
    'high_prec_freq': {
        'color': '#023858',
        'marker': 'o'
    },
    # vegetation properties
    'gvf_max': {
        'color': '#d9f0a3',
        'marker': '*'
    },
    'frac_forest': {
        'color': '#addd8e',
        'marker': '*'
    },
    'lai_max': {
        'color': '#78c679',
        'marker': '*'
    },
    'lai_diff': {
        'color': '#41ab5d',
        'marker': '*'
    },
    'gvf_diff': {
        'color': '#238443',
        'marker': '*'
    },
    # general
    'slope_mean': {
        'color': '#fcc5c0',
        'marker': 's'
    },
    'elev_mean': {
        'color': '#f768a1',
        'marker': 's'
    },
    'area_gages2': {
        'color': '#7a0177',
        'marker': 's'
    },
}
