"""Evaluate model errors during high flow, low flow, and flood-peak events.

The high- and low-flow thresholds are calculated independently for every basin
from observations in the training period.  The thresholds are then applied to
the observed test-period flow, so test observations do not influence the
definition of either flow regime. MAE, RMSE, and NSE are calculated separately
on the test dates belonging to each regime. NSE is undefined when the selected
observations have zero variance and is reported as NaN in that case.
"""

import argparse
import csv
import logging
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.append(PROJECT_DIR)

from utils.YParams import YParams  # noqa: E402
from utils.data import load_dataset  # noqa: E402


REGIONS = {
    "usa": {
        "label": "USA",
        "dataset": "camels_caravan_merged",
        "config": "merged_sf_analy",
    },
    "gb": {
        "label": "Great Britain",
        "dataset": "caravan_camelsgb",
        "config": "gb_sf_analy",
    },
    "austria": {
        "label": "Austria",
        "dataset": "caravan_lamah",
        "config": "lamah_sf_analy",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare high-flow, low-flow, and peak-event errors."
    )
    parser.add_argument("--yaml_config", default="../config/HCMTL.yaml")
    parser.add_argument(
        "--region",
        choices=sorted(REGIONS),
        help="Region shortcut: usa, gb, or austria.",
    )
    parser.add_argument(
        "--config",
        help="YAML analysis config. Overrides the config selected by --region.",
    )
    parser.add_argument("--high_quantile", type=float, default=0.95)
    parser.add_argument("--low_quantile", type=float, default=0.10)
    parser.add_argument(
        "--peak_window",
        type=int,
        default=3,
        help="Days on either side of an observed peak used to find the predicted peak.",
    )
    parser.add_argument(
        "--min_peak_distance",
        type=int,
        default=30,
        help="Minimum separation in days between selected observed peaks.",
    )
    parser.add_argument("--baseline_model", default="STL")
    parser.add_argument("--proposed_model", default="HCMTL")
    parser.add_argument("--bootstrap_samples", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=42)
    parser.add_argument(
        "--plot_half_window",
        type=int,
        default=15,
        help="Days on either side of a peak shown in representative hydrographs.",
    )
    return parser.parse_args()


def resolve_region_and_config(region_key, config_name):
    if region_key is None and config_name is None:
        region_key = "usa"
    if config_name is None:
        config_name = REGIONS[region_key]["config"]
    return region_key, config_name


def region_from_dataset(dataset):
    for key, details in REGIONS.items():
        if details["dataset"] == dataset:
            return key, details["label"]
    raise ValueError(
        f"Unsupported dataset {dataset!r}; expected one of "
        f"{[details['dataset'] for details in REGIONS.values()]}"
    )


def valid_values(values, unknown):
    values = np.asarray(values)
    return np.isfinite(values) & (values != unknown)


def select_observed_peaks(observed, threshold, min_distance, unknown=-999):
    """Select local maxima above ``threshold`` with non-maximum suppression.

    Candidate peaks are ranked by flow.  Starting with the largest, candidates
    within ``min_distance`` days of a selected peak are discarded.  Returned
    indices are chronological.  This gives every model exactly the same events.
    """
    observed = np.asarray(observed, dtype=float)
    if observed.ndim != 1:
        raise ValueError("observed must be one-dimensional")
    if min_distance < 1:
        raise ValueError("min_distance must be at least 1")

    valid = valid_values(observed, unknown)
    candidates = []
    for index in np.flatnonzero(valid & (observed >= threshold)):
        left = observed[index - 1] if index > 0 and valid[index - 1] else -np.inf
        right = (
            observed[index + 1]
            if index + 1 < observed.size and valid[index + 1]
            else -np.inf
        )
        if observed[index] >= left and observed[index] >= right:
            candidates.append(int(index))

    candidates.sort(key=lambda index: (-observed[index], index))
    selected = []
    for index in candidates:
        if all(abs(index - other) >= min_distance for other in selected):
            selected.append(index)
    return np.asarray(sorted(selected), dtype=int)


def event_peak_metrics(
    observed,
    predicted,
    peak_indices,
    window,
    unknown=-999,
    common_valid=None,
):
    """Match each observed peak to the predicted maximum within +/- ``window``."""
    if window < 0:
        raise ValueError("peak_window cannot be negative")

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    events = []
    for observed_index in peak_indices:
        observed_peak = observed[observed_index]
        if not np.isfinite(observed_peak) or observed_peak <= 0:
            # Relative error is undefined for a zero-flow peak.
            continue

        start = max(0, int(observed_index) - window)
        stop = min(observed.size, int(observed_index) + window + 1)
        window_prediction = predicted[start:stop]
        valid = valid_values(window_prediction, unknown)
        if common_valid is not None:
            valid &= np.asarray(common_valid[start:stop], dtype=bool)
        if not np.any(valid):
            continue

        valid_offsets = np.flatnonzero(valid)
        relative_index = valid_offsets[np.argmax(window_prediction[valid])]
        predicted_index = start + int(relative_index)
        predicted_peak = predicted[predicted_index]
        magnitude_error = abs(predicted_peak - observed_peak) / observed_peak * 100.0
        timing_error = predicted_index - int(observed_index)
        events.append(
            {
                "event_index": int(observed_index),
                "window_start": start,
                "window_end": stop - 1,
                "observed_peak": float(observed_peak),
                "predicted_peak": float(predicted_peak),
                "peak_error_pct": float(magnitude_error),
                "timing_error_days": timing_error,
                "absolute_timing_error_days": abs(timing_error),
                "at_matching_window_boundary": int(
                    predicted_index == start or predicted_index == stop - 1
                ),
            }
        )
    return events


def paired_comparison(
    baseline, proposed, n_boot=5000, seed=42, higher_is_better=False
):
    """Summarize paired basin errors; positive differences favor ``proposed``."""
    baseline = np.asarray(baseline, dtype=float)
    proposed = np.asarray(proposed, dtype=float)
    valid = np.isfinite(baseline) & np.isfinite(proposed)
    if higher_is_better:
        differences = proposed[valid] - baseline[valid]
    else:
        differences = baseline[valid] - proposed[valid]
    if differences.size == 0:
        return None
    if n_boot < 1:
        raise ValueError("bootstrap_samples must be at least 1")

    rng = np.random.default_rng(seed)
    samples = rng.choice(
        differences, size=(n_boot, differences.size), replace=True
    )
    bootstrap_medians = np.median(samples, axis=1)
    ci_low, ci_high = np.percentile(bootstrap_medians, [2.5, 97.5])
    return {
        "n_basins": int(differences.size),
        "improved_basin_count": int(np.sum(differences > 0)),
        "not_improved_basin_count": int(np.sum(differences <= 0)),
        "median_improvement": float(np.median(differences)),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "improved_fraction": float(np.mean(differences > 0)),
    }


def calculate_rmse(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.square(observed - predicted))))


def calculate_nse(observed, predicted):
    """Calculate Nash-Sutcliffe efficiency; return NaN for constant observations."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.size == 0:
        return np.nan
    denominator = np.sum(np.square(observed - np.mean(observed)))
    if denominator <= 0:
        return np.nan
    numerator = np.sum(np.square(observed - predicted))
    return float(1.0 - numerator / denominator)


def nan_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": np.nan, "median": np.nan, "std": np.nan}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
    }


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_data_paths(params):
    data_dir = params.DATA_DIR
    result_dir = params.RESULT_DIR
    if not os.path.isabs(data_dir):
        data_dir = os.path.abspath(os.path.join(SCRIPT_DIR, data_dir))
    if not os.path.isabs(result_dir):
        result_dir = os.path.abspath(os.path.join(SCRIPT_DIR, result_dir))
    preprocessed_dir = os.path.join(data_dir, params.DATASET, "PREPROCESSED")
    raw_dir = os.path.join(data_dir, params.DATASET, "RAW")
    return preprocessed_dir, raw_dir, result_dir


def selected_test_basins(dataset, index_name, n_basins):
    """Reproduce the basin selection used by the inference scripts."""
    selected_rows = np.asarray(dataset[index_name], dtype=int)
    if n_basins < selected_rows.size:
        random_state = np.random.RandomState(42)
        positions = random_state.choice(selected_rows.size, n_basins, replace=False)
        selected_rows = selected_rows[positions]
    return selected_rows


def load_observations_and_predictions(params, result_dir, preprocessed_dir):
    experiments = params.experiments
    file_name = params.file
    index_name = params.index
    output_index = params.output_names.index(params.name)

    test_dataset = load_dataset(file_name, preprocessed_dir)
    selected_rows = selected_test_basins(
        test_dataset,
        index_name,
        getattr(params, "n_basins", len(test_dataset[index_name])),
    )
    basin_names = np.asarray(test_dataset["basin_list"])[selected_rows].astype(str)
    dates = np.asarray(test_dataset["date"])

    true_dir = os.path.join(
        result_dir, params.DATASET, experiments[0][0], experiments[0][2]
    )
    true_path = os.path.join(
        true_dir, f"{file_name}_{index_name}_sequence_true.npy"
    )
    observed = np.load(true_path, allow_pickle=False)
    if "MTL" in experiments[0][1]:
        observed = observed[:, :, output_index]
    else:
        observed = np.squeeze(observed, axis=-1)

    methods = []
    predictions = []
    for experiment in experiments:
        experiment_name, task, inference = experiment[:3]
        method = experiment[6]
        prediction_path = os.path.join(
            result_dir,
            params.DATASET,
            experiment_name,
            inference,
            f"{file_name}_{index_name}_agg_all_pred_{params.select}.npy",
        )
        basin_id_path = os.path.join(
            os.path.dirname(prediction_path), f"{file_name}_{index_name}_basin_ids.npy"
        )
        if os.path.exists(basin_id_path):
            saved_basin_names = np.load(basin_id_path, allow_pickle=True).astype(str)
            if not np.array_equal(saved_basin_names, basin_names):
                raise ValueError(
                    f"Saved basin IDs for {method} do not match the selected dataset "
                    "rows or their ordering."
                )
        run_predictions = np.load(prediction_path, allow_pickle=False)
        if "MTL" in task:
            run_predictions = run_predictions[:, :, :, output_index]
        else:
            run_predictions = np.squeeze(run_predictions, axis=-1)
        run_predictions = np.asarray(run_predictions, dtype=float)
        run_valid = valid_values(run_predictions, params.unknown)
        all_runs_valid = np.all(run_valid, axis=0)
        ensemble = np.full(run_predictions.shape[1:], params.unknown, dtype=float)
        ensemble[all_runs_valid] = np.mean(run_predictions, axis=0)[all_runs_valid]
        methods.append(method)
        predictions.append(ensemble)

    predictions = np.asarray(predictions, dtype=float)
    prediction_valid = valid_values(predictions, params.unknown)
    predictions[prediction_valid] = np.maximum(predictions[prediction_valid], 0.0)
    if predictions.shape[1:] != observed.shape:
        raise ValueError(
            f"Prediction shape {predictions.shape} does not match observation "
            f"shape {observed.shape}."
        )

    if basin_names.size != observed.shape[0]:
        raise ValueError(
            f"Found {basin_names.size} selected basins but {observed.shape[0]} "
            "basins in the saved predictions."
        )
    return (
        basin_names,
        dates,
        selected_rows,
        observed.astype(float),
        methods,
        predictions,
    )


def streamflow_column(raw_dir):
    feature_names = np.load(
        os.path.join(raw_dir, "feature_names.npy"), allow_pickle=True
    ).tolist()
    return feature_names.index("streamflow")


def load_training_flow(params, preprocessed_dir, raw_dir, basin_names):
    train_dataset = load_dataset("train", preprocessed_dir)
    flow_column = streamflow_column(raw_dir)

    train_basin_names = np.asarray(train_dataset["basin_list"]).astype(str)
    basin_to_row = {name: row for row, name in enumerate(train_basin_names)}
    try:
        rows = np.asarray([basin_to_row[str(name)] for name in basin_names], dtype=int)
    except KeyError as error:
        raise ValueError(f"Basin {error.args[0]} is missing from train.npz") from error
    return train_dataset["data"][rows, :, flow_column].astype(float)


def verify_observation_alignment(
    params, preprocessed_dir, raw_dir, selected_rows, observed
):
    """Verify prediction-row basin order and streamflow scale against test.npz."""
    test_dataset = load_dataset(params.file, preprocessed_dir)
    raw_observed = test_dataset["data"][
        selected_rows, :, streamflow_column(raw_dir)
    ].astype(float)
    if raw_observed.shape != observed.shape:
        raise ValueError(
            f"Raw streamflow shape {raw_observed.shape} does not match saved "
            f"observations {observed.shape}."
        )
    raw_valid = valid_values(raw_observed, params.unknown)
    saved_valid = valid_values(observed, params.unknown)
    if not np.array_equal(raw_valid, saved_valid):
        raise ValueError("Raw and saved observations have different missing-value masks.")
    max_difference = (
        float(np.max(np.abs(raw_observed[raw_valid] - observed[raw_valid])))
        if np.any(raw_valid)
        else 0.0
    )
    # Saved observations were normalized and inverse-transformed as float32
    # during inference, so allow only sub-0.0001 mm/day roundoff.
    if max_difference > 1e-4:
        raise ValueError(
            "Saved observations do not align with raw streamflow by basin/day; "
            f"maximum absolute difference is {max_difference}."
        )
    if np.any(raw_observed[raw_valid] < 0):
        raise ValueError("Valid streamflow observations contain negative values.")
    return max_difference


def load_basin_attribute(preprocessed_dir, raw_dir, basin_names, attribute_name):
    dataset = load_dataset("test", preprocessed_dir)
    feature_names = np.load(
        os.path.join(raw_dir, "feature_names.npy"), allow_pickle=True
    ).tolist()
    if attribute_name not in feature_names:
        return np.full(len(basin_names), np.nan)
    column = feature_names.index(attribute_name)
    source_names = np.asarray(dataset["basin_list"]).astype(str)
    basin_to_row = {name: row for row, name in enumerate(source_names)}
    rows = np.asarray([basin_to_row[str(name)] for name in basin_names], dtype=int)
    return dataset["data"][rows, 0, column].astype(float)


def load_snow_fraction(preprocessed_dir, raw_dir, basin_names):
    """Load the available snow-fraction attribute across supported datasets."""
    feature_names = np.load(
        os.path.join(raw_dir, "feature_names.npy"), allow_pickle=True
    ).tolist()
    for attribute_name in ("camels_frac_snow", "frac_snow"):
        if attribute_name in feature_names:
            return load_basin_attribute(
                preprocessed_dir, raw_dir, basin_names, attribute_name
            )
    raise ValueError(
        "Cannot select a verified snow-dominated basin because neither "
        "'camels_frac_snow' nor 'frac_snow' exists in feature_names.npy."
    )


def evaluate(
    basin_names,
    dates,
    train_flow,
    observed,
    methods,
    predictions,
    high_quantile,
    low_quantile,
    peak_window,
    min_peak_distance,
    unknown,
):
    basin_rows = []
    event_rows = []
    pooled = {
        method: {
            "high_abs_error": [],
            "low_abs_error": [],
            "high_squared_error": [],
            "low_squared_error": [],
        }
        for method in methods
    }
    common_prediction_valid = np.all(valid_values(predictions, unknown), axis=0)

    for basin_index, basin_name in enumerate(basin_names):
        train_valid = valid_values(train_flow[basin_index], unknown)
        if not np.any(train_valid):
            raise ValueError(f"No valid training observations for basin {basin_name}")
        train_values = train_flow[basin_index][train_valid]
        low_threshold = float(np.quantile(train_values, low_quantile))
        high_threshold = float(np.quantile(train_values, high_quantile))

        basin_observed = observed[basin_index]
        observed_valid = valid_values(basin_observed, unknown)
        common_valid = observed_valid & common_prediction_valid[basin_index]
        high_mask = common_valid & (basin_observed >= high_threshold)
        low_mask = common_valid & (basin_observed <= low_threshold)
        peak_indices = select_observed_peaks(
            basin_observed, high_threshold, min_peak_distance, unknown
        )

        for method_index, method in enumerate(methods):
            basin_prediction = predictions[method_index, basin_index]
            high_errors = np.abs(
                basin_observed[high_mask] - basin_prediction[high_mask]
            )
            low_errors = np.abs(
                basin_observed[low_mask] - basin_prediction[low_mask]
            )
            high_observed = basin_observed[high_mask]
            high_predicted = basin_prediction[high_mask]
            low_observed = basin_observed[low_mask]
            low_predicted = basin_prediction[low_mask]
            high_mae = float(np.mean(high_errors)) if high_errors.size else np.nan
            low_mae = float(np.mean(low_errors)) if low_errors.size else np.nan
            high_rmse = calculate_rmse(high_observed, high_predicted)
            low_rmse = calculate_rmse(low_observed, low_predicted)
            high_nse = calculate_nse(high_observed, high_predicted)
            low_nse = calculate_nse(low_observed, low_predicted)
            pooled[method]["high_abs_error"].extend(high_errors.tolist())
            pooled[method]["low_abs_error"].extend(low_errors.tolist())
            pooled[method]["high_squared_error"].extend(
                np.square(high_observed - high_predicted).tolist()
            )
            pooled[method]["low_squared_error"].extend(
                np.square(low_observed - low_predicted).tolist()
            )

            events = event_peak_metrics(
                basin_observed,
                basin_prediction,
                peak_indices,
                peak_window,
                unknown,
                common_valid=common_valid,
            )
            peak_errors = [event["peak_error_pct"] for event in events]
            timing_errors = [
                event["absolute_timing_error_days"] for event in events
            ]
            boundary_events = sum(
                event["at_matching_window_boundary"] for event in events
            )
            basin_rows.append(
                {
                    "basin": str(basin_name),
                    "model": method,
                    "training_q10": low_threshold,
                    "training_q95": high_threshold,
                    "high_flow_count": int(high_errors.size),
                    "high_flow_mae": high_mae,
                    "high_flow_rmse": high_rmse,
                    "high_flow_nse": high_nse,
                    "low_flow_count": int(low_errors.size),
                    "low_flow_mae": low_mae,
                    "low_flow_rmse": low_rmse,
                    "low_flow_nse": low_nse,
                    "peak_event_count": len(events),
                    "mean_peak_error_pct": (
                        float(np.mean(peak_errors)) if peak_errors else np.nan
                    ),
                    "median_peak_error_pct": (
                        float(np.median(peak_errors)) if peak_errors else np.nan
                    ),
                    "mean_absolute_timing_error_days": (
                        float(np.mean(timing_errors)) if timing_errors else np.nan
                    ),
                    "matching_window_boundary_count": boundary_events,
                    "matching_window_boundary_fraction": (
                        boundary_events / len(events) if events else np.nan
                    ),
                }
            )
            for event_number, event in enumerate(events, start=1):
                event["observed_peak_date"] = str(dates[event["event_index"]])
                predicted_index = event["event_index"] + event["timing_error_days"]
                event["predicted_peak_date"] = str(dates[predicted_index])
                event_rows.append(
                    {
                        "basin": str(basin_name),
                        "model": method,
                        "event_number": event_number,
                        **event,
                    }
                )

    summary_rows = []
    for method in methods:
        model_rows = [row for row in basin_rows if row["model"] == method]
        high = nan_summary([row["high_flow_mae"] for row in model_rows])
        low = nan_summary([row["low_flow_mae"] for row in model_rows])
        high_rmse = nan_summary([row["high_flow_rmse"] for row in model_rows])
        low_rmse = nan_summary([row["low_flow_rmse"] for row in model_rows])
        high_nse = nan_summary([row["high_flow_nse"] for row in model_rows])
        low_nse = nan_summary([row["low_flow_nse"] for row in model_rows])
        peak = nan_summary([row["mean_peak_error_pct"] for row in model_rows])
        timing = nan_summary(
            [row["mean_absolute_timing_error_days"] for row in model_rows]
        )
        event_count = sum(row["peak_event_count"] for row in model_rows)
        boundary_count = sum(
            row["matching_window_boundary_count"] for row in model_rows
        )
        summary_rows.append(
            {
                "model": method,
                "basin_count": len(model_rows),
                "basins_with_high_flow": sum(
                    row["high_flow_count"] > 0 for row in model_rows
                ),
                "pooled_high_flow_mae": float(
                    np.mean(pooled[method]["high_abs_error"])
                ),
                "basin_high_flow_mae_mean": high["mean"],
                "basin_high_flow_mae_median": high["median"],
                "basin_high_flow_mae_std": high["std"],
                "pooled_high_flow_rmse": float(
                    np.sqrt(np.mean(pooled[method]["high_squared_error"]))
                ),
                "basin_high_flow_rmse_mean": high_rmse["mean"],
                "basin_high_flow_rmse_median": high_rmse["median"],
                "basin_high_flow_rmse_std": high_rmse["std"],
                "basins_with_defined_high_flow_nse": sum(
                    np.isfinite(row["high_flow_nse"]) for row in model_rows
                ),
                "basin_high_flow_nse_mean": high_nse["mean"],
                "basin_high_flow_nse_median": high_nse["median"],
                "basin_high_flow_nse_std": high_nse["std"],
                "basins_with_low_flow": sum(
                    row["low_flow_count"] > 0 for row in model_rows
                ),
                "pooled_low_flow_mae": float(
                    np.mean(pooled[method]["low_abs_error"])
                ),
                "basin_low_flow_mae_mean": low["mean"],
                "basin_low_flow_mae_median": low["median"],
                "basin_low_flow_mae_std": low["std"],
                "pooled_low_flow_rmse": float(
                    np.sqrt(np.mean(pooled[method]["low_squared_error"]))
                ),
                "basin_low_flow_rmse_mean": low_rmse["mean"],
                "basin_low_flow_rmse_median": low_rmse["median"],
                "basin_low_flow_rmse_std": low_rmse["std"],
                "basins_with_defined_low_flow_nse": sum(
                    np.isfinite(row["low_flow_nse"]) for row in model_rows
                ),
                "basin_low_flow_nse_mean": low_nse["mean"],
                "basin_low_flow_nse_median": low_nse["median"],
                "basin_low_flow_nse_std": low_nse["std"],
                "peak_event_count": event_count,
                "basin_peak_error_pct_mean": peak["mean"],
                "basin_peak_error_pct_median": peak["median"],
                "basin_peak_error_pct_std": peak["std"],
                "basin_abs_timing_error_days_mean": timing["mean"],
                "basin_abs_timing_error_days_median": timing["median"],
                "matching_window_boundary_event_count": boundary_count,
                "matching_window_boundary_event_fraction": (
                    boundary_count / event_count if event_count else np.nan
                ),
            }
        )
    return basin_rows, event_rows, summary_rows


def build_paired_rows(
    basin_rows, baseline_model, proposed_model, n_boot, seed
):
    metric_fields = [
        ("high_flow_mae", "mm/day", False),
        ("high_flow_rmse", "mm/day", False),
        ("high_flow_nse", "dimensionless", True),
        ("low_flow_mae", "mm/day", False),
        ("low_flow_rmse", "mm/day", False),
        ("low_flow_nse", "dimensionless", True),
        ("mean_peak_error_pct", "%", False),
        ("mean_absolute_timing_error_days", "days", False),
    ]
    rows_by_model = {}
    for row in basin_rows:
        rows_by_model.setdefault(row["model"], {})[row["basin"]] = row
    if baseline_model not in rows_by_model or proposed_model not in rows_by_model:
        raise ValueError(
            f"Paired comparison requires {baseline_model} and {proposed_model}."
        )

    common_basins = sorted(
        set(rows_by_model[baseline_model]) & set(rows_by_model[proposed_model])
    )
    paired_rows = []
    for metric, unit, higher_is_better in metric_fields:
        baseline = [rows_by_model[baseline_model][basin][metric] for basin in common_basins]
        proposed = [rows_by_model[proposed_model][basin][metric] for basin in common_basins]
        result = paired_comparison(
            baseline,
            proposed,
            n_boot=n_boot,
            seed=seed,
            higher_is_better=higher_is_better,
        )
        if result is None:
            continue
        paired_rows.append(
            {
                "metric": metric,
                "unit": unit,
                "baseline_model": baseline_model,
                "proposed_model": proposed_model,
                "difference_definition": (
                    "proposed_score_minus_baseline_score"
                    if higher_is_better
                    else "baseline_error_minus_proposed_error"
                ),
                "total_basin_count": len(common_basins),
                **result,
                "unevaluable_basin_count": len(common_basins) - result["n_basins"],
                "bootstrap_samples": n_boot,
                "bootstrap_seed": seed,
                "uncertainty_note": (
                    "Descriptive basin-level bootstrap; spatial dependence is not modeled."
                ),
            }
        )
    return paired_rows


def select_representative_events(
    event_rows,
    basin_names,
    snow_fractions,
    baseline_model,
    proposed_model,
):
    """Select four events using fixed, non-visual selection rules."""
    event_lookup = {}
    for row in event_rows:
        key = (row["basin"], row["event_index"])
        event_lookup.setdefault(key, {})[row["model"]] = row

    basin_index = {str(name): index for index, name in enumerate(basin_names)}
    candidates = []
    for (basin, event_index), model_rows in event_lookup.items():
        if baseline_model not in model_rows or proposed_model not in model_rows:
            continue
        baseline = model_rows[baseline_model]
        proposed = model_rows[proposed_model]
        index = basin_index[basin]
        candidates.append(
            {
                "basin": basin,
                "basin_index": index,
                "event_index": event_index,
                "observed_peak_date": proposed["observed_peak_date"],
                "observed_peak": proposed["observed_peak"],
                "baseline_peak_error_pct": baseline["peak_error_pct"],
                "proposed_peak_error_pct": proposed["peak_error_pct"],
                "peak_error_improvement_pct_points": (
                    baseline["peak_error_pct"] - proposed["peak_error_pct"]
                ),
                "snow_fraction": float(snow_fractions[index]),
            }
        )
    if len(candidates) < 4:
        raise ValueError("At least four comparable peak events are required for plots.")

    chosen_keys = set()

    def choose(candidates_to_rank, ranking_key, reverse=False):
        available = [
            candidate
            for candidate in candidates_to_rank
            if (candidate["basin"], candidate["event_index"]) not in chosen_keys
        ]
        selected = sorted(available, key=ranking_key, reverse=reverse)[0]
        chosen_keys.add((selected["basin"], selected["event_index"]))
        return selected

    worse_events = [
        row
        for row in candidates
        if row["peak_error_improvement_pct_points"] < 0
    ]
    if not worse_events:
        worse_events = candidates
    challenging = choose(
        worse_events,
        lambda row: row["observed_peak"],
        reverse=True,
    )
    large = choose(candidates, lambda row: row["observed_peak"], reverse=True)
    snow_candidates = [row for row in candidates if np.isfinite(row["snow_fraction"])]
    snow = choose(
        snow_candidates,
        lambda row: (row["snow_fraction"], row["observed_peak"]),
        reverse=True,
    )
    median_improvement = float(
        np.median([row["peak_error_improvement_pct_points"] for row in candidates])
    )
    typical = choose(
        candidates,
        lambda row: abs(
            row["peak_error_improvement_pct_points"] - median_improvement
        ),
    )

    selections = [
        ("A", "Large peak", large, "largest observed peak"),
        (
            "B",
            "Typical improvement",
            typical,
            "peak-error improvement nearest the all-event median",
        ),
        (
            "C",
            "Snow-dominated basin",
            snow,
            "highest available CAMELS snow fraction",
        ),
        (
            "D",
            "Challenging peak",
            challenging,
            f"largest observed peak where {proposed_model} did not outperform {baseline_model}",
        ),
    ]
    return [
        {"panel": panel, "category": category, "selection_rule": rule, **event}
        for panel, category, event, rule in selections
    ]


def plot_representative_hydrographs(
    observed,
    predictions,
    methods,
    dates,
    selections,
    output_prefix,
    region_label,
    half_window=15,
):
    """Plot observed, STL, HMTL, and HCMTL hydrographs for selected events."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Peak hydrographs require matplotlib. Install the dependencies from "
            "environment.yml or run with the project's configured environment."
        ) from error
    display_methods = [method for method in ("STL", "HMTL", "HCMTL") if method in methods]
    if len(display_methods) != 3:
        raise ValueError("Hydrographs require STL, HMTL, and HCMTL predictions.")
    method_indices = {method: methods.index(method) for method in display_methods}
    styles = {
        "STL": {"color": "#277DA1", "linestyle": "--"},
        "HMTL": {"color": "#F8961E", "linestyle": "-."},
        "HCMTL": {"color": "#D62728", "linestyle": "-"},
    }
    plot_dates = np.asarray(dates).astype("datetime64[D]")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True)
    for axis, selection in zip(axes.flat, selections):
        basin_index = selection["basin_index"]
        peak_index = selection["event_index"]
        start = max(0, peak_index - half_window)
        stop = min(observed.shape[1], peak_index + half_window + 1)
        x = plot_dates[start:stop]
        axis.plot(
            x,
            observed[basin_index, start:stop],
            label="Observed",
            color="black",
            linewidth=2.4,
        )
        for method in display_methods:
            axis.plot(
                x,
                predictions[method_indices[method], basin_index, start:stop],
                label=method,
                linewidth=1.7,
                **styles[method],
            )
        axis.axvline(plot_dates[peak_index], color="0.45", linestyle=":", linewidth=1)
        title = (
            f"{selection['panel']}. {selection['category']} | {selection['basin']}\n"
            f"Observed peak: {selection['observed_peak_date']}"
        )
        if selection["panel"] == "C":
            title += f" | snow fraction={selection['snow_fraction']:.2f}"
        axis.set_title(title, fontsize=10)
        axis.set_ylabel("Streamflow (mm/day)")
        axis.grid(alpha=0.25)
        axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        axis.tick_params(axis="x", rotation=30)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        f"Representative high-flow events in {region_label} "
        f"({2 * half_window + 1}-day hydrographs)",
        fontsize=14,
        y=1.06,
    )
    fig.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if not 0 < args.low_quantile < args.high_quantile < 1:
        raise ValueError("Quantiles must satisfy 0 < low < high < 1")
    if args.plot_half_window < args.peak_window:
        raise ValueError("plot_half_window must be at least peak_window")

    requested_region, config_name = resolve_region_and_config(
        args.region, args.config
    )
    params = YParams(os.path.abspath(args.yaml_config), config_name)
    if params.name != "sf":
        raise ValueError("High/low-flow analysis requires a streamflow ('sf') config")
    detected_region, region_label = region_from_dataset(params.DATASET)
    if requested_region is not None and requested_region != detected_region:
        raise ValueError(
            f"--region {requested_region!r} expects dataset "
            f"{REGIONS[requested_region]['dataset']!r}, but config {config_name!r} "
            f"uses {params.DATASET!r}."
        )

    preprocessed_dir, raw_dir, result_dir = resolve_data_paths(params)
    save_dir = os.path.join(
        result_dir, params.DATASET, params.customer, params.select
    )
    os.makedirs(save_dir, exist_ok=True)

    logger = logging.getLogger("high_low_flow_analysis")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(
        os.path.join(save_dir, f"{params.name}_high_low_flow.log"), mode="w"
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    (
        basin_names,
        dates,
        selected_rows,
        observed,
        methods,
        predictions,
    ) = load_observations_and_predictions(params, result_dir, preprocessed_dir)
    alignment_difference = verify_observation_alignment(
        params, preprocessed_dir, raw_dir, selected_rows, observed
    )
    train_flow = load_training_flow(params, preprocessed_dir, raw_dir, basin_names)
    basin_rows, event_rows, summary_rows = evaluate(
        basin_names=basin_names,
        dates=dates,
        train_flow=train_flow,
        observed=observed,
        methods=methods,
        predictions=predictions,
        high_quantile=args.high_quantile,
        low_quantile=args.low_quantile,
        peak_window=args.peak_window,
        min_peak_distance=args.min_peak_distance,
        unknown=params.unknown,
    )
    paired_rows = build_paired_rows(
        basin_rows,
        baseline_model=args.baseline_model,
        proposed_model=args.proposed_model,
        n_boot=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    snow_fractions = load_snow_fraction(
        preprocessed_dir, raw_dir, basin_names
    )
    representative_events = select_representative_events(
        event_rows,
        basin_names,
        snow_fractions,
        baseline_model=args.baseline_model,
        proposed_model=args.proposed_model,
    )
    for rows in (
        basin_rows,
        event_rows,
        summary_rows,
        paired_rows,
        representative_events,
    ):
        for row in rows:
            row["region"] = region_label
            row["dataset"] = params.DATASET

    prefix = os.path.join(save_dir, params.name)
    basin_path = f"{prefix}_high_low_flow_by_basin.csv"
    event_path = f"{prefix}_peak_events.csv"
    summary_path = f"{prefix}_high_low_flow_summary.csv"
    paired_path = f"{prefix}_paired_comparison.csv"
    representative_path = f"{prefix}_representative_peak_events.csv"
    hydrograph_prefix = f"{prefix}_representative_peak_hydrographs"
    basin_fields = [
        "region",
        "dataset",
        "basin",
        "model",
        "training_q10",
        "training_q95",
        "high_flow_count",
        "high_flow_mae",
        "high_flow_rmse",
        "high_flow_nse",
        "low_flow_count",
        "low_flow_mae",
        "low_flow_rmse",
        "low_flow_nse",
        "peak_event_count",
        "mean_peak_error_pct",
        "median_peak_error_pct",
        "mean_absolute_timing_error_days",
        "matching_window_boundary_count",
        "matching_window_boundary_fraction",
    ]
    event_fields = [
        "region",
        "dataset",
        "basin",
        "model",
        "event_number",
        "event_index",
        "observed_peak_date",
        "predicted_peak_date",
        "window_start",
        "window_end",
        "observed_peak",
        "predicted_peak",
        "peak_error_pct",
        "timing_error_days",
        "absolute_timing_error_days",
        "at_matching_window_boundary",
    ]
    write_csv(basin_path, basin_rows, basin_fields)
    write_csv(event_path, event_rows, event_fields)
    write_csv(summary_path, summary_rows, list(summary_rows[0]))
    write_csv(paired_path, paired_rows, list(paired_rows[0]))
    representative_fields = [
        "region",
        "dataset",
        "panel",
        "category",
        "selection_rule",
        "basin",
        "basin_index",
        "event_index",
        "observed_peak_date",
        "observed_peak",
        "baseline_peak_error_pct",
        "proposed_peak_error_pct",
        "peak_error_improvement_pct_points",
        "snow_fraction",
    ]
    write_csv(representative_path, representative_events, representative_fields)
    plot_representative_hydrographs(
        observed,
        predictions,
        methods,
        dates,
        representative_events,
        hydrograph_prefix,
        region_label,
        half_window=args.plot_half_window,
    )

    invalid_counts = {
        method: int(np.size(predictions[index]) - np.sum(valid_values(predictions[index], params.unknown)))
        for index, method in enumerate(methods)
    }
    logger.info(
        "Region: %s | dataset: %s | config: %s",
        region_label,
        params.DATASET,
        config_name,
    )
    logger.info(
        "Verified %d basin rows and streamflow scale against raw test observations "
        "(maximum absolute difference %.3g mm/day)",
        len(basin_names),
        alignment_difference,
    )
    logger.info("Invalid ensemble predictions by model: %s", invalid_counts)
    logger.info(
        "Thresholds: basin-specific training Q%.0f and Q%.0f; peak window: +/- %d "
        "days; minimum peak distance: %d days",
        args.low_quantile * 100,
        args.high_quantile * 100,
        args.peak_window,
        args.min_peak_distance,
    )
    for row in summary_rows:
        logger.info(
            "%s | high-flow MAE median %.4f | low-flow MAE median %.4f | "
            "peak error median %.2f%% | absolute timing error median %.2f days",
            row["model"],
            row["basin_high_flow_mae_median"],
            row["basin_low_flow_mae_median"],
            row["basin_peak_error_pct_median"],
            row["basin_abs_timing_error_days_median"],
        )
        logger.info(
            "%s | high-flow RMSE/NSE medians %.4f/%.4f | low-flow RMSE/NSE "
            "medians %.4f/%.4f",
            row["model"],
            row["basin_high_flow_rmse_median"],
            row["basin_high_flow_nse_median"],
            row["basin_low_flow_rmse_median"],
            row["basin_low_flow_nse_median"],
        )
        logger.info(
            "%s | basins high/low %d/%d | peak events %d | matching-window "
            "boundary fraction %.3f",
            row["model"],
            row["basins_with_high_flow"],
            row["basins_with_low_flow"],
            row["peak_event_count"],
            row["matching_window_boundary_event_fraction"],
        )
    for row in paired_rows:
        logger.info(
            "%s vs %s | %s median improvement %.4f %s (descriptive 95%% CI "
            "%.4f, %.4f); improved in %d/%d evaluable basins (%.1f%%); "
            "%d/%d basins unevaluable",
            row["proposed_model"],
            row["baseline_model"],
            row["metric"],
            row["median_improvement"],
            row["unit"],
            row["ci_95_low"],
            row["ci_95_high"],
            row["improved_basin_count"],
            row["n_basins"],
            row["improved_fraction"] * 100,
            row["unevaluable_basin_count"],
            row["total_basin_count"],
        )
    logger.info("Wrote %s", summary_path)
    logger.info("Wrote %s", basin_path)
    logger.info("Wrote %s", event_path)
    logger.info("Wrote %s", paired_path)
    logger.info("Wrote %s", representative_path)
    logger.info("Wrote %s.[png|pdf]", hydrograph_prefix)


if __name__ == "__main__":
    main()
