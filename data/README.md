# Data

The experimental data are not included in this repository. They are unpublished SMPS measurements
by I. Garcia (Department of Chemical Engineering and Applied Chemistry, University of Toronto, 2026)
and are available from the authors on reasonable request.

To run the code, place the workbook here as

```
data/Updated data.xlsx
```

or pass another location with `python scripts/run_all.py --data path/to/file.xlsx`.

## Expected format

The models read the sheet `Decay_ML_Ready`. Fig. 1 also reads `Experiment_Metadata` (columns
`experiment_id`, `polymer`, `first_decay_scan`) and `Raw_Number_Bins` (`experiment_id`, `scan_number` and one
column per size bin, named by its diameter in nm) to plot the initial size distributions.

In `Decay_ML_Ready`, each row is one SMPS scan taken after aerosol generation
stopped (279 scans from 20 experiments). Columns used:

| Column | Meaning |
|---|---|
| `experiment_id` | name of the experiment (run) |
| `polymer` | PET, PS or PVC |
| `concentration_wt_pct` | polymer concentration in the SBS solution (wt%) |
| `gas_pressure_psi` | SBS gas pressure (psi) |
| `solution_flow_mL_min` | SBS solution flow rate (mL/min) |
| `elapsed_min` | time since the first decay scan (min) |
| `normalized_N` | number concentration divided by its value at the first decay scan, N(t)/N0 |
| `number_weighted_mean_Dp_nm` | number-weighted mean mobility diameter (nm) |
| `N0_cm3` | number concentration at the first decay scan (cm⁻³) |
| `D0_nm` | mean diameter at the first decay scan (nm) |
| `initial_std_Dp_nm` | standard deviation of the size distribution at the first decay scan (nm) |
