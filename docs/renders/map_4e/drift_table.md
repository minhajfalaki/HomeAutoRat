## Error over each walk, beside 4d

| walk | IMU + legs + VO (4d): max error, max heading error | **IMU + legs + VO + map (4e)**: max error, RMSE, max heading error | within 5 cm and 2 deg all walk | IMU + legs + map (4e, no VO): max error, max heading error |
|---|---|---|---|---|
| slow_loop | 0.176 m, 1.74 deg | **0.026 m, 0.012 m, 0.52 deg** | yes | 0.076 m, 0.83 deg |
| fast_loop | 0.154 m, 1.27 deg | **0.036 m, 0.015 m, 0.42 deg** | yes | 0.098 m, 0.79 deg |
| spin | 0.045 m, 2.38 deg | **0.023 m, 0.012 m, 0.75 deg** | yes | 0.022 m, 0.55 deg |
| doorways | 0.129 m, 1.44 deg | **0.019 m, 0.009 m, 0.46 deg** | yes | 0.094 m, 1.16 deg |
| plain_walls | 0.059 m, 1.1 deg | **0.027 m, 0.010 m, 0.51 deg** | yes | 0.042 m, 0.96 deg |

## Map matches

| walk | config | matches | applied | rejected: fitness / rmse / implausible / few points / no map | not applied: innovation test / filter chi2 / late | fix error xy median (p95) | fix heading error median | fix NEES mean (6) | with a weak direction | ICP ms median (p95) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| slow_loop | map | 223 | 216 | 5 / 0 / 0 / 0 / 0 | 2 / 0 / 0 | 20.0 mm (65.0) | 0.23 deg | 0.26 | 5.5% | 740.6 (1358.8) | ok |
| slow_loop | legs_map | 223 | 217 | 5 / 0 / 0 / 0 / 0 | 1 / 0 / 0 | 20.4 mm (68.6) | 0.229 deg | 0.27 | 5.0% | 615.0 (931.3) | ok |
| fast_loop | map | 214 | 212 | 2 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 19.6 mm (71.1) | 0.195 deg | 0.21 | 4.7% | 748.3 (1268.1) | ok |
| fast_loop | legs_map | 214 | 212 | 2 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 20.0 mm (72.7) | 0.194 deg | 0.21 | 4.7% | 610.1 (935.4) | ok |
| spin | map | 151 | 148 | 3 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 19.4 mm (29.8) | 0.217 deg | 0.18 | 1.4% | 568.6 (871.0) | ok |
| spin | legs_map | 151 | 148 | 3 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 19.5 mm (29.2) | 0.208 deg | 0.18 | 1.4% | 470.7 (701.9) | ok |
| doorways | map | 194 | 192 | 2 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 19.8 mm (68.2) | 0.257 deg | 0.23 | 2.6% | 786.9 (1352.8) | ok |
| doorways | legs_map | 194 | 192 | 2 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 20.2 mm (67.3) | 0.266 deg | 0.23 | 3.1% | 640.8 (964.8) | ok |
| plain_walls | map | 123 | 118 | 5 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 15.1 mm (67.8) | 0.173 deg | 0.19 | 5.9% | 860.3 (1397.7) | ok |
| plain_walls | legs_map | 123 | 118 | 5 / 0 / 0 / 0 / 0 | 0 / 0 / 0 | 14.8 mm (69.8) | 0.172 deg | 0.2 | 5.9% | 676.7 (1183.4) | ok |

## Consistency (NEES)

| walk | config | NEES full pose (6) mean, in 95% | position (3) mean | attitude (3) mean | x, y, heading (3) mean, in 95% |
|---|---|---|---|---|---|
| slow_loop | map | 11.36, 75.1% | 9.35 | 1.88 | 1.62, 94.8% |
| slow_loop | legs_map | 3.36, 79.3% | 1.41 | 1.97 | 1.83, 93.0% |
| fast_loop | map | 9.52, 84.8% | 8.03 | 1.3 | 2.3, 97.1% |
| fast_loop | legs_map | 3.49, 88.7% | 2.22 | 1.24 | 2.64, 91.2% |
| spin | map | 6.85, 85.4% | 3.55 | 3.18 | 3.11, 98.6% |
| spin | legs_map | 1.53, 47.9% | 0.87 | 0.53 | 1.25, 91.7% |
| doorways | map | 8.51, 83.8% | 7.53 | 1.01 | 0.79, 83.2% |
| doorways | legs_map | 3.45, 81.1% | 1.49 | 1.95 | 2.62, 95.1% |
| plain_walls | map | 8.92, 61.7% | 7.42 | 1.39 | 1.49, 98.3% |
| plain_walls | legs_map | 2.48, 80.8% | 1.41 | 1.1 | 1.91, 98.3% |

## Weak directions (corridors, doorways)

| matches (accepted by ICP's checks) | n | with a weak horizontal direction | sigma along it (median) | sigma across, the other matches (median) | ICP's own error along it: median abs, max | sent to the filter (its own estimate kept): median abs, max |
|---|---|---|---|---|---|---|
| all walks | 888 | 26 (3%) | 0.94 m | 123.7 mm | 22 mm, 315 mm | 8 mm, 26 mm |
| within 0.6 m of a doorway | 208 | 16 (8%) | 0.93 m | 124.1 mm | 20 mm, 315 mm | 6 mm, 18 mm |
| elsewhere | 680 | 10 (1%) | 0.94 m | 123.6 mm | 23 mm, 69 mm | 13 mm, 26 mm |

Cases drawn in weak_cases.png: corridor (no doorway within 0.6 m): slow_loop at 112.8 s; doorway (door_04): fast_loop at 182.1 s
