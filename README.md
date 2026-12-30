# Air Pollution Analysis: Satellite AOD, Meteorology and PM2.5 in Bangladesh

A data analysis exercise completed for a Research Assistant recruitment. It asks two questions:

1. Does adding ground meteorology to satellite aerosol optical depth (AOD) improve estimates of daily PM2.5, and does this differ between the dry and wet seasons?
2. How does PM2.5 vary by season and by hour of day?

## Data

- Hourly PM2.5 and meteorology from the Department of Environment (DoE) continuous air monitoring stations
- Daily MODIS AOD at the station locations, 2014 to 2021

Ten stations have matching AOD data and are used here. **The dataset was provided for the exercise only, so it is not included.**

## Quality control

- Mixed date formats rebuilt into one hourly timestamp
- Duplicate hours and blank rows removed
- Records with PM2.5 above PM10, or above 1000 µg/m³, removed
- Daily means kept only when at least 75% of the hours are valid

## Results

| Model (daily PM2.5) | n | R² | RMSE (µg/m³) |
|---|---|---|---|
| AOD | 8,434 | 0.032 | 61.8 |
| AOD + RH | 5,282 | 0.074 | 58.1 |
| AOD + RH + temperature | 4,869 | 0.304 | 49.4 |

The number of days falls as predictors are added, because each model uses only days with complete records.

![R² as meteorology is added](figures/fig_r2_progression.png)

The final model explains more in the dry season (R² = 0.177, n = 3,716) than in the wet season (R² = 0.121, n = 1,153).

| Season | Mean daily PM2.5 (µg/m³) |
|---|---|
| Winter | 142.0 |
| Pre-monsoon | 67.9 |
| Monsoon | 29.8 |
| Post-monsoon | 78.5 |

![Hourly PM2.5 in winter and monsoon](figures/fig_diurnal_pattern.png)

## Code

| Script | Purpose |
|---|---|
| `Code/qaqc_utils.py` | Shared quality control functions |
| `Code/01_qaqc_ground_data.py` | Clean the station data and make daily means |
| `Code/02_merge_with_aod.py` | Merge with daily AOD |
| `Code/03_regression_models.py` | Regression models, all year and by season |
| `Code/04_direction2_seasonal_diurnal.py` | Seasonal and hourly patterns |

Install the packages with `pip install -r requirements.txt`, then run the numbered scripts in order. They expect the data in a `Datasets` folder beside `Code`.
