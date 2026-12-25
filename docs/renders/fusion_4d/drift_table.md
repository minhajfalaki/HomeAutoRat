## Drift

| walk | source | end error | drift | RPE 1 m (median) | heading drift | max heading error | NEES pose (6) mean, in 95% | NEES x, y, yaw (3) mean, in 95% |
|---|---|---|---|---|---|---|---|---|
| slow_loop | VO alone (4c) | 0.035 m | 0.1% | 1.0% | 0.55 deg/min | 2.19 deg | - | - |
| slow_loop | legs + IMU heading (4c) | 3.545 m | 8.0% | 9.2% | 9.64 deg/min | 37.88 deg | - | - |
| slow_loop | IMU alone (4c) | 46737.224 m | 105543.9% | 116010.4% | 9.64 deg/min | 37.89 deg | - | - |
| slow_loop | **IMU + legs (fused)** | **1.08 m** | **2.4%** | 3.5% | **4.2 deg/min** | 17.85 deg | 3.3, 80.3% | 1.73, 99.1% |
| slow_loop | **IMU + legs + VO (fused)** | **0.17 m** | **0.4%** | 0.8% | **0.4 deg/min** | 1.74 deg | 16.86, 39.0% | 3.66, 98.6% |
| fast_loop | VO alone (4c) | 0.293 m | 0.7% | 1.1% | 1.33 deg/min | 4.61 deg | - | - |
| fast_loop | legs + IMU heading (4c) | 2.449 m | 5.5% | 9.4% | 6.62 deg/min | 31.19 deg | - | - |
| fast_loop | IMU alone (4c) | 39058.528 m | 86945.9% | 76952.0% | 6.62 deg/min | 31.19 deg | - | - |
| fast_loop | **IMU + legs (fused)** | **0.982 m** | **2.2%** | 3.5% | **4.12 deg/min** | 16.39 deg | 4.03, 97.5% | 3.04, 99.0% |
| fast_loop | **IMU + legs + VO (fused)** | **0.059 m** | **0.1%** | 0.7% | **0.17 deg/min** | 1.27 deg | 13.66, 56.4% | 3.55, 98.5% |
| spin | VO alone (4c) | 0.037 m | 0.4% | 0.7% | 1.41 deg/min | 4.05 deg | - | - |
| spin | legs + IMU heading (4c) | 0.101 m | 1.1% | 2.9% | 7.54 deg/min | 18.04 deg | - | - |
| spin | IMU alone (4c) | 7540.079 m | 79423.4% | 68213.0% | 7.54 deg/min | 18.04 deg | - | - |
| spin | **IMU + legs (fused)** | **0.015 m** | **0.2%** | 1.0% | **1.12 deg/min** | 6.68 deg | 0.79, 9.7% | 0.44, 77.8% |
| spin | **IMU + legs + VO (fused)** | **0.03 m** | **0.3%** | 0.5% | **0.88 deg/min** | 2.38 deg | 7.76, 79.9% | 3.76, 96.5% |
| doorways | VO alone (4c) | 0.059 m | 0.1% | 0.9% | 0.35 deg/min | 1.62 deg | - | - |
| doorways | legs + IMU heading (4c) | 3.389 m | 8.4% | 8.7% | 18.11 deg/min | 55.74 deg | - | - |
| doorways | IMU alone (4c) | 17108.438 m | 42309.6% | 39928.3% | 18.11 deg/min | 55.74 deg | - | - |
| doorways | **IMU + legs (fused)** | **0.196 m** | **0.5%** | 3.8% | **0.56 deg/min** | 5.14 deg | 3.63, 91.9% | 2.81, 97.8% |
| doorways | **IMU + legs + VO (fused)** | **0.127 m** | **0.3%** | 0.7% | **0.46 deg/min** | 1.44 deg | 13.12, 65.9% | 1.69, 97.3% |
| plain_walls | VO alone (4c) | 0.229 m | 0.8% | 1.0% | 1.17 deg/min | 2.94 deg | - | - |
| plain_walls | legs + IMU heading (4c) | 2.091 m | 7.3% | 8.8% | 13.08 deg/min | 26.09 deg | - | - |
| plain_walls | IMU alone (4c) | 11225.669 m | 39076.4% | 32303.9% | 13.08 deg/min | 26.09 deg | - | - |
| plain_walls | **IMU + legs (fused)** | **0.137 m** | **0.5%** | 3.3% | **0.5 deg/min** | 6.6 deg | 5.0, 97.5% | 4.46, 95.0% |
| plain_walls | **IMU + legs + VO (fused)** | **0.02 m** | **0.1%** | 0.7% | **0.16 deg/min** | 1.1 deg | 12.3, 65.8% | 2.71, 97.5% |

## Updates per source (accepted / rejected by reason)

| walk | config | legs accepted | legs chi2 | legs late | zupt accepted | zupt chi2 | vo accepted | vo inflated | vo chi2 | vo flag | vo no_clone | vo late | height accepted | height chi2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slow_loop | legs | 17080 | 13 | 0 | 9 | 0 | - | - | - | - | - | - | 213 | 0 |
| slow_loop | vo | 17078 | 15 | 0 | 9 | 0 | 3150 | 0 | 28 | 4 | 1 | 0 | 213 | 0 |
| fast_loop | legs | 16556 | 7 | 0 | 11 | 0 | - | - | - | - | - | - | 204 | 0 |
| fast_loop | vo | 16554 | 9 | 0 | 11 | 0 | 3016 | 0 | 29 | 4 | 1 | 0 | 204 | 0 |
| spin | legs | 9534 | 0 | 0 | 766 | 0 | - | - | - | - | - | - | 144 | 0 |
| spin | vo | 9534 | 0 | 0 | 766 | 0 | 2151 | 0 | 1 | 0 | 1 | 0 | 144 | 0 |
| doorways | legs | 15330 | 15 | 0 | 10 | 0 | - | - | - | - | - | - | 185 | 0 |
| doorways | vo | 15327 | 18 | 0 | 10 | 0 | 2756 | 0 | 10 | 3 | 1 | 0 | 185 | 0 |
| plain_walls | legs | 10929 | 5 | 0 | 7 | 0 | - | - | - | - | - | - | 120 | 0 |
| plain_walls | vo | 10929 | 5 | 0 | 7 | 0 | 1764 | 0 | 20 | 9 | 1 | 0 | 120 | 0 |

## VO delay into the filter (frame stamp to available: camera latency + VO compute)

- doorways: median 48.6 ms, p95 55.2 ms (VO compute median 15.6 ms)
- fast_loop: median 48.6 ms, p95 55.6 ms (VO compute median 15.6 ms)
- plain_walls: median 49.0 ms, p95 56.1 ms (VO compute median 16.0 ms)
- slow_loop: median 48.7 ms, p95 55.9 ms (VO compute median 15.7 ms)
- spin: median 42.1 ms, p95 53.5 ms (VO compute median 9.1 ms)

## Late-measurement re-runs

- doorways legs: 15345 rewinds, 639492 events re-run
- doorways vo: 18114 rewinds, 771684 events re-run
- fast_loop legs: 16563 rewinds, 694409 events re-run
- fast_loop vo: 19613 rewinds, 840215 events re-run
- plain_walls legs: 10934 rewinds, 444782 events re-run
- plain_walls vo: 12728 rewinds, 531987 events re-run
- slow_loop legs: 17093 rewinds, 718147 events re-run
- slow_loop vo: 20276 rewinds, 870590 events re-run
- spin legs: 9534 rewinds, 390477 events re-run
- spin vo: 11687 rewinds, 485682 events re-run
