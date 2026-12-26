## Start-up test

40 of 40 starts converged; time to converge median 11.3 s, max 20.5 s; max error after convergence 50.0 mm, 2.00 deg

| walk | start offset (dx, dy, dyaw) | first fix accepted | converged (error < 5 cm and 2 deg from then on) | max error after that: xy, heading | status |
|---|---|---|---|---|---|
| slow_loop | +0.30 m, +0.00 m, +15 deg | 10.34 s | 10.34 s | 22.3 mm, 0.30 deg | ok |
| slow_loop | -0.30 m, +0.00 m, -15 deg | 10.34 s | 11.26 s | 26.3 mm, 0.52 deg | ok |
| slow_loop | +0.00 m, +0.30 m, -15 deg | 10.34 s | 11.26 s | 22.3 mm, 0.44 deg | ok |
| slow_loop | +0.00 m, -0.30 m, +15 deg | 10.34 s | 10.34 s | 43.4 mm, 0.74 deg | ok |
| slow_loop | +0.21 m, +0.21 m, +15 deg | 10.34 s | 10.34 s | 29.6 mm, 0.41 deg | ok |
| slow_loop | -0.21 m, +0.21 m, -15 deg | 10.34 s | 11.26 s | 23.2 mm, 0.46 deg | ok |
| slow_loop | +0.21 m, -0.21 m, -15 deg | 10.34 s | 11.26 s | 30.8 mm, 0.70 deg | ok |
| slow_loop | -0.21 m, -0.21 m, +15 deg | 10.34 s | 10.34 s | 45.0 mm, 1.23 deg | ok |
| fast_loop | +0.30 m, +0.00 m, +15 deg | 10.33 s | 13.14 s | 25.3 mm, 1.57 deg | ok |
| fast_loop | -0.30 m, +0.00 m, -15 deg | 10.33 s | 11.26 s | 28.0 mm, 1.76 deg | ok |
| fast_loop | +0.00 m, +0.30 m, -15 deg | 10.33 s | 11.26 s | 31.1 mm, 1.84 deg | ok |
| fast_loop | +0.00 m, -0.30 m, +15 deg | 10.33 s | 13.14 s | 39.7 mm, 1.82 deg | ok |
| fast_loop | +0.21 m, +0.21 m, +15 deg | 10.33 s | 13.14 s | 23.3 mm, 1.60 deg | ok |
| fast_loop | -0.21 m, +0.21 m, -15 deg | 10.33 s | 11.26 s | 30.7 mm, 1.89 deg | ok |
| fast_loop | +0.21 m, -0.21 m, -15 deg | 10.33 s | 11.26 s | 26.8 mm, 1.39 deg | ok |
| fast_loop | -0.21 m, -0.21 m, +15 deg | 10.33 s | 13.14 s | 27.5 mm, 1.68 deg | ok |
| spin | +0.30 m, +0.00 m, +15 deg | 20.46 s | 20.48 s | 32.5 mm, 0.69 deg | ok |
| spin | -0.30 m, +0.00 m, -15 deg | 10.34 s | 11.26 s | 44.2 mm, 1.89 deg | ok |
| spin | +0.00 m, +0.30 m, -15 deg | 10.34 s | 12.32 s | 45.8 mm, 1.38 deg | ok |
| spin | +0.00 m, -0.30 m, +15 deg | 10.34 s | 12.32 s | 18.5 mm, 1.67 deg | ok |
| spin | +0.21 m, +0.21 m, +15 deg | 10.34 s | 12.32 s | 40.8 mm, 1.61 deg | ok |
| spin | -0.21 m, +0.21 m, -15 deg | 10.34 s | 12.28 s | 49.8 mm, 1.86 deg | ok |
| spin | +0.21 m, -0.21 m, -15 deg | 10.34 s | 12.32 s | 24.4 mm, 1.43 deg | ok |
| spin | -0.21 m, -0.21 m, +15 deg | 10.34 s | 12.32 s | 20.7 mm, 1.70 deg | ok |
| doorways | +0.30 m, +0.00 m, +15 deg | 10.34 s | 11.82 s | 44.4 mm, 2.00 deg | ok |
| doorways | -0.30 m, +0.00 m, -15 deg | 10.34 s | 11.26 s | 35.8 mm, 1.46 deg | ok |
| doorways | +0.00 m, +0.30 m, -15 deg | 10.34 s | 11.26 s | 38.0 mm, 1.56 deg | ok |
| doorways | +0.00 m, -0.30 m, +15 deg | 10.34 s | 12.08 s | 40.7 mm, 1.80 deg | ok |
| doorways | +0.21 m, +0.21 m, +15 deg | 10.34 s | 12.08 s | 35.6 mm, 1.81 deg | ok |
| doorways | -0.21 m, +0.21 m, -15 deg | 10.34 s | 11.26 s | 36.4 mm, 1.56 deg | ok |
| doorways | +0.21 m, -0.21 m, -15 deg | 10.34 s | 11.26 s | 40.3 mm, 1.21 deg | ok |
| doorways | -0.21 m, -0.21 m, +15 deg | 10.34 s | 13.14 s | 29.7 mm, 1.59 deg | ok |
| plain_walls | +0.30 m, +0.00 m, +15 deg | 10.33 s | 10.34 s | 47.8 mm, 1.41 deg | ok |
| plain_walls | -0.30 m, +0.00 m, -15 deg | 10.33 s | 11.58 s | 49.5 mm, 1.63 deg | ok |
| plain_walls | +0.00 m, +0.30 m, -15 deg | 10.33 s | 11.42 s | 48.7 mm, 1.51 deg | ok |
| plain_walls | +0.00 m, -0.30 m, +15 deg | 10.33 s | 11.28 s | 29.9 mm, 0.68 deg | ok |
| plain_walls | +0.21 m, +0.21 m, +15 deg | 10.33 s | 10.64 s | 50.0 mm, 1.17 deg | ok |
| plain_walls | -0.21 m, +0.21 m, -15 deg | 10.33 s | 11.48 s | 49.6 mm, 1.55 deg | ok |
| plain_walls | +0.21 m, -0.21 m, -15 deg | 10.33 s | 11.28 s | 48.7 mm, 1.70 deg | ok |
| plain_walls | -0.21 m, -0.21 m, +15 deg | 10.33 s | 11.28 s | 31.7 mm, 0.67 deg | ok |
