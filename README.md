# PP-SRL: County-level winter wheat yield estimation

Core research code for **A phenology-aligned and physics-informed framework for county-level winter wheat yield estimation in the U.S. Great Plains**.

The framework integrates state-level phenological references, local canopy dynamics, environmentally adjusted radiation-based productivity proxies, hierarchical residual learning and spatiotemporal mixed-effect residual learning. The study uses retrospective leave-one-year-out validation across Nebraska, Kansas and Oklahoma (2017–2023).

## Repository structure

```text
.
├── src/
│   ├── phenology_productivity.py
│   ├── hierarchical_residual.py
│   ├── spatiotemporal_residual.py
│   ├── model_evaluation.py
│   ├── controlled_ablation.py
│   ├── interaction_statistics.py
│   ├── field_phenology_validation.py
│   ├── temporal_sensitivity.py
│   ├── environmental_stratification.py
├── data/README.md
├── results/README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Analysis workflow

| Script | Purpose |
| --- | --- |
| `phenology_productivity.py` | Dual-scale temporal alignment and productivity features |
| `hierarchical_residual.py` | Physics-informed hierarchical residual learning (PH-Hier) |
| `spatiotemporal_residual.py` | Spatiotemporal mixed-effect residual learning (PP-SRL) |
| `model_evaluation.py` | Overall performance, spatial diagnostics, independent extensions, environmental associations and interval calibration |
| `controlled_ablation.py` | Controlled feature and structural ablations |
| `interaction_statistics.py` | Factorial interaction contrasts, block bootstrap and Holm adjustment |
| `field_phenology_validation.py` | Independent field-based temporal consistency assessment |
| `temporal_sensitivity.py` | Alternative temporal references and productivity features |
| `environmental_stratification.py` | Conditional predictive contributions across agricultural environments |

## Installation

Use the original experimental Python environment where possible. The dependency list is not a version-locked environment; the tree libraries are included to support the original ensemble evaluation.

```bash
python -m pip install -r requirements.txt
```

## Data and upstream dependencies

This is a source-only repository. No raw data, processed data, trained models, prediction caches, results or plotting code are included. See [data/README.md](data/README.md) and [results/README.md](results/README.md) for required external inputs. The available core scripts start from precomputed upstream tensors and cross-fitted baseline predictions; upstream training and remote-sensing preprocessing source code are not included.

## Run

From the repository root, after supplying the external inputs and caches:

```bash
python src/phenology_productivity.py --threads 4
python src/hierarchical_residual.py --threads 4
python src/spatiotemporal_residual.py --threads 4
python src/model_evaluation.py --threads 4
python src/controlled_ablation.py --threads 4
python src/temporal_sensitivity.py --threads 4
python src/environmental_stratification.py
python src/interaction_statistics.py --nboot 20000
python src/field_phenology_validation.py --bootstrap 20000
```

Default input and output paths are relative to the repository. Use `--help` for script-specific arguments. The three core model scripts and ablation/sensitivity scripts accept `--root` pointing to the results directory; model evaluation and field validation accept `--root` pointing to the project directory. Existing cache names are preserved for compatibility. Back up existing results before rerunning.

## Citation

Xiao, W., Zhu, C., Zhang, L., Wu, W., Liao, M., and Zhao, L. *A phenology-aligned and physics-informed framework for county-level winter wheat yield estimation in the U.S. Great Plains.* Publication details to be added after publication.

## License

A distribution license has not yet been specified by the authors. Confirm licensing before public release.
