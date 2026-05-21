# Pump Sensor EDA Summary

- Rows: 220,320
- Columns: 56
- Sensor columns: 52
- Time range: 2018-04-01 00:00:00 to 2018-08-31 23:59:00

## Label Distribution
| machine_status   |   count |       rate |
|:-----------------|--------:|-----------:|
| NORMAL           |  205836 | 0.934259   |
| RECOVERING       |   14477 | 0.065709   |
| BROKEN           |       7 | 3.1772e-05 |

## Highest Missing Sensors
| sensor    |   missing_count |   missing_rate |
|:----------|----------------:|---------------:|
| sensor_15 |          220320 |     1          |
| sensor_50 |           77017 |     0.349569   |
| sensor_51 |           15383 |     0.0698212  |
| sensor_00 |           10208 |     0.0463326  |
| sensor_07 |            5451 |     0.0247413  |
| sensor_08 |            5107 |     0.0231799  |
| sensor_06 |            4798 |     0.0217774  |
| sensor_09 |            4595 |     0.020856   |
| sensor_01 |             369 |     0.00167484 |
| sensor_30 |             261 |     0.00118464 |

## Modeling Decision
- `BROKEN` has only 7 records, so the primary modeling task is binary anomaly detection.
- Target: `is_anomaly = 1` for `RECOVERING` or `BROKEN`, otherwise 0.
- `BROKEN` rows are preserved for error analysis because missing a true breakdown is operationally important.