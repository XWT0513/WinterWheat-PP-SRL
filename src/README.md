# WinterWheat-PP-SRL

Core model implementation for county-level winter wheat yield estimation.

- `src/phenology_productivity.py`: phenological alignment and productivity features.
- `src/hierarchical_residual.py`: hierarchical residual learning.
- `src/spatiotemporal_residual.py`: spatiotemporal residual learning.

Install dependencies with `pip install -r requirements.txt`. Run the scripts in the order listed above. Use `--help` for input options. Original processed tensors and upstream prediction caches are required; they are not included. This repository contains the core residual-stage implementation, not the complete upstream training pipeline.
