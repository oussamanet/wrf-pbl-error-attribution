# WRF PBL error attribution: analysis scripts and WRF configuration

Python scripts and WRF/WPS namelists for "Error Attribution in WRF Boundary-Layer Simulations Using Aircraft Observations over the Red Sea Coast of Saudi Arabia: A Single-Flight Case Study" (Atmosphere, manuscript atmosphere-4702514).

Author: Oussama Douba

## What is shared

Only the scripts and this README. No observational or model data are distributed with this package.

## Contents

- `namelists/namelist.wps`: WPS configuration, three domains (9, 3, 1 km), ERA5 boundary data every 3 hours (`interval_seconds = 10800`).
- `namelists/namelist.input.YSU`, `.MYJ`, `.MYNN`: WRF-ARW 4.6 configurations for the three experiments (`bl_pbl_physics` = 1, 2, 5; MM5 surface layer, `sf_sfclay_physics = 1`; one-way nesting, `feedback = 0`).
- `extraction/remote_extract_wrf.py`: reads `wrfout` files and writes `data/model_fields.csv`.
- `extraction/remote_pblh.py`: computes model boundary-layer heights and writes `data/pblh_theta.csv`.
- `analysis/`: the statistical and turbulence analysis (see run order).

## Directory layout expected by the scripts

Set the base directory once: `export WRF_PBL_BASE=/path/to/base` (default: current directory).

```
$WRF_PBL_BASE/
  YSU/ MYJ/ MYNN/              wrfout_d02_* and wrfout_d03_* files (extraction only)
  data/
    aimms.out                   raw AIMMS-20 record
    obs_clean.csv               quality-controlled observations
    model_fields.csv            written by extraction/remote_extract_wrf.py
    pblh_theta.csv              written by extraction/remote_pblh.py
    obs_tke_blocks.csv          30 s observed TKE blocks
    merged_WRF_OBS_v81.csv      observations matched with the three schemes at 1 and 3 km
  outputs/                      created automatically; all results are written here
```

`merged_WRF_OBS_v81.csv` is the single table used by every analysis script. Its columns are `Datetime`, `Z`, `OBS_Temp`, `OBS_RH`, `OBS_Wind`, `OBS_WindDir` and `WRF_<variable>_<scheme>` with the suffix `_3km` for the 3 km nest (variables Temp, RH, Wind, WindDir; schemes MYJ, MYNN, YSU).

## Run order and inputs

| Step | Script | Reads | Writes (`outputs/` unless stated) |
|---|---|---|---|
| 1 | `extraction/remote_extract_wrf.py` | `data/obs_clean.csv`, `wrfout` files | `data/model_fields.csv` |
| 2 | `extraction/remote_pblh.py` | `data/obs_clean.csv`, `wrfout` files | `data/pblh_theta.csv` |
| 3 | `analysis/phase2_turbulence.py` | `data/aimms.out` | spectra, sigma, TKE, dissipation, window sensitivity |
| 4 | `analysis/phase3_pblh.py` | `data/aimms.out`, `data/obs_tke_blocks.csv`, `data/pblh_theta.csv`, `data/merged_WRF_OBS_v81.csv` | observed and modelled boundary-layer height, block counts |
| 5 | `analysis/phase4_stats.py` | `data/merged_WRF_OBS_v81.csv`, `data/obs_tke_blocks.csv` | metrics, pairwise tests, resolution comparison |
| 6 | `analysis/phase4b_holm.py` | `data/merged_WRF_OBS_v81.csv` | Holm-adjusted pairwise tests |
| 7 | `analysis/phase9_error_attribution.py` | `data/merged_WRF_OBS_v81.csv`, `data/obs_tke_blocks.csv` | scheme spread S, common error E, S/E |
| 8 | `analysis/recompute_winddir_v81.py` | `data/merged_WRF_OBS_v81.csv` | wind-direction metrics and vector pairwise tests |
| 9 | `analysis/resolution_analysis.py` | `data/merged_WRF_OBS_v81.csv` | 1 km versus 3 km comparison |

Steps 1 and 2 need the raw WRF output; steps 3 to 9 need only the tables in `data/`.

## Settings used throughout

Boundary-layer height z_i = 442 m (observed, ±50 m); moving-block bootstrap with 200 s blocks; Holm correction for pairwise comparisons.

## Requirements

Python 3.10 or later with numpy, pandas, scipy and netCDF4 (netCDF4 only for the extraction scripts).
