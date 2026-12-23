# External inputs

No data are distributed with this repository. Supply the original processed inputs and trial records locally.

- `yield.parquet`: county-year yield records (optional label-quality input to hierarchical residual learning).
- `JIA03_Field_Heading_Records_SourceAudited.csv`: independent field heading records, including state, county, FIPS, year, site, trial group, heading definition and source information.

The field validation script also accepts `--field-csv` and `--input-dir`. Other processed tensors, predictions and fold caches belong in `results/` as documented there.
