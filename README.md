# Hierarchical Conditional Multi-Task Learning for Streamflow Modeling

This repository accompanies [Xu et al. (2026), *Hierarchical Conditional Multi-Task Learning for Streamflow Modeling*](https://doi.org/10.3389/frwa.2026.2009593), in *Frontiers in Water*. It contains code for training, running inference, and evaluating daily streamflow predictions.

HCMTL models soil water and snowpack as intermediate tasks. It passes learned task embeddings to downstream modules and uses Conditional Mini-Batch (CMB) learning to carry recurrent state across time-series segments.

In the study, HCMTL achieved the lowest mean streamflow RMSE among the six models compared in each region. It also achieved the lowest basin-level RMSE in 138 of 319 U.S. basins, 120 of 191 Great Britain basins, and 121 of 250 Austrian basins.

## Setup

On Linux, with Conda installed, clone the repository and create the environment defined in [`environment.yml`](environment.yml).

```bash
git clone https://github.com/XuShaoming/HCMTL.git
cd HCMTL
conda env create -f environment.yml
conda activate diffusers
```

## Data and experiment files

The study uses CAMELS and Caravan data. Streamflow targets are gauge observations, and the intermediate soil-water and snowpack targets are ERA5-Land reanalysis estimates. See the paper and supplement for the regional input variables and experimental design.

The paper links to a [Google Drive folder for reproduction files](https://drive.google.com/drive/folders/1W0JEC0Ov3bu-FC2HxAtBOXrsTtDiNLc3?usp=drive_link). Use [`config/HCMTL.yaml`](config/HCMTL.yaml) to match the downloaded files to the selected experiment. The default layout is:

| Path relative to the repository root | Contents |
| --- | --- |
| `DATA/<DATASET>/RAW/` | Raw arrays and metadata, including `feature_names.npy` |
| `DATA/<DATASET>/PREPROCESSED/` | Preprocessed dataset splits |
| `results/<DATASET>/` | Experiment directories containing checkpoints and saved predictions |

Keep the experiment subdirectory names and file layout intact. Set `DATA_DIR` and `RESULT_DIR` in the YAML if you store the files elsewhere. Analysis uses saved predictions and dataset files, inference uses trained checkpoints and dataset files, and training uses the dataset files.

## Analyze saved predictions

Run the high-flow, low-flow, and peak-event analysis for all three study regions:

```bash
(cd analysis && bash analys.sh)
```

To analyze a single region, use `--region` with `usa`, `gb`, or `austria`:

```bash
(cd analysis && python3 high_low_flow_analy.py --region usa --yaml_config ../config/HCMTL.yaml)
```

The analysis writes CSV summaries and peak-event figures.

## Run inference

The [inference launcher](inference/infer.sh) uses the U.S. configurations and launches the six model variants. With the required checkpoints in place, run:

```bash
(cd inference && bash infer.sh)
```

The launcher assigns GPU indices 0 through 3. Adjust those assignments for your machine, or run only the HCMTL configuration on GPU 0:

```bash
(cd inference && python3 hmtl_cmb_inf.py --config merged_sf_hcmtl_scif --device=0 --yaml_config ../config/HCMTL.yaml)
```

## Train models

The [training launcher](train/run_bash.sh) starts six runs per model variant for the U.S. configurations and assumes four GPUs. To train a single HCMTL run on GPU 0:

```bash
(cd train && python3 hmtl_cmb.py --run_num=0 --config=merged_sf_hcmtl --device=0 --yaml_config=../config/HCMTL.yaml)
```

To launch the full set of training runs, review the GPU assignments and available memory, then run:

```bash
(cd train && bash run_bash.sh)
```

## Citation

```bibtex
@article{xu2026hcmtl,
  title   = {Hierarchical Conditional Multi-Task Learning for Streamflow Modeling},
  author  = {Xu, Shaoming and Renganathan, Arvind and Khandelwal, Ankush and
             Ghosh, Rahul and Li, Xiang and Liu, Licheng and Tayal, Kshitij and
             Harrington, Peter and Jia, Xiaowei and Jin, Zhenong and
             Nieber, John and Kumar, Vipin},
  journal = {Frontiers in Water},
  year    = {2026},
  doi     = {10.3389/frwa.2026.2009593}
}
```
