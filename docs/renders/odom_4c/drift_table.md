| walk | source | path | end error | drift /m | RPE over 1 m (median / p95) | heading drift | max heading err | notes |
|---|---|---|---|---|---|---|---|---|
| slow_loop | visual odometry | 44.28 m, 212.3 s, 0.209 m/s mean, 0.383 p95 | 0.035 m | 0.1% | 1.0% / 2.3% | 0.55 deg/min | 2.19 deg | 0.1% of 3183 frames bad (few_depth 3, few_inliers 1); 168 inliers median |
| slow_loop | leg odometry (+ IMU attitude) | 44.28 m, 212.3 s, 0.209 m/s mean, 0.383 p95 | 3.545 m | 8.0% | 9.2% / 13.5% | 9.64 deg/min | 37.88 deg | velocity RMS 0.034 m/s; foot switch 67.5%, slip 21.7% of samples |
| slow_loop | leg odometry, true attitude (diagnostic) | 44.28 m, 212.3 s, 0.209 m/s mean, 0.383 p95 | 0.618 m | 1.4% | 8.4% / 10.7% | 0.0 deg/min | 0.06 deg |  |
| slow_loop | IMU strapdown | 44.28 m, 212.3 s, 0.209 m/s mean, 0.383 p95 | 46737.224 m | 105543.9% | 116010.4% / 216475.1% | 9.64 deg/min | 37.89 deg |  |
| fast_loop | visual odometry | 44.92 m, 203.4 s, 0.221 m/s mean, 0.43 p95 | 0.293 m | 0.7% | 1.1% / 2.9% | 1.33 deg/min | 4.61 deg | 0.1% of 3050 frames bad (few_depth 2, few_inliers 2); 170 inliers median |
| fast_loop | leg odometry (+ IMU attitude) | 44.92 m, 203.4 s, 0.221 m/s mean, 0.43 p95 | 2.449 m | 5.5% | 9.4% / 17.0% | 6.62 deg/min | 31.19 deg | velocity RMS 0.038 m/s; foot switch 65.8%, slip 21.3% of samples |
| fast_loop | leg odometry, true attitude (diagnostic) | 44.92 m, 203.4 s, 0.221 m/s mean, 0.43 p95 | 0.603 m | 1.3% | 8.5% / 11.1% | 0.0 deg/min | 0.05 deg |  |
| fast_loop | IMU strapdown | 44.92 m, 203.4 s, 0.221 m/s mean, 0.43 p95 | 39058.528 m | 86945.9% | 76952.0% / 292668.8% | 6.62 deg/min | 31.19 deg |  |
| doorways | visual odometry | 40.44 m, 184.7 s, 0.219 m/s mean, 0.422 p95 | 0.059 m | 0.1% | 0.9% / 2.0% | 0.35 deg/min | 1.62 deg | 0.1% of 2770 frames bad (few_inliers 1, few_depth 2); 171 inliers median |
| doorways | leg odometry (+ IMU attitude) | 40.44 m, 184.7 s, 0.219 m/s mean, 0.422 p95 | 3.389 m | 8.4% | 8.7% / 10.9% | 18.11 deg/min | 55.74 deg | velocity RMS 0.038 m/s; foot switch 65.9%, slip 21.3% of samples |
| doorways | leg odometry, true attitude (diagnostic) | 40.44 m, 184.7 s, 0.219 m/s mean, 0.422 p95 | 0.353 m | 0.9% | 8.4% / 10.5% | 0.0 deg/min | 0.05 deg |  |
| doorways | IMU strapdown | 40.44 m, 184.7 s, 0.219 m/s mean, 0.422 p95 | 17108.438 m | 42309.6% | 39928.3% / 97482.1% | 18.11 deg/min | 55.74 deg |  |
| spin | visual odometry | 9.49 m, 143.6 s, 0.066 m/s mean, 0.14 p95 | 0.037 m | 0.4% | 0.7% / 1.7% | 1.41 deg/min | 4.05 deg | 0.0% of 2153 frames bad; 225 inliers median |
| spin | leg odometry (+ IMU attitude) | 9.49 m, 143.6 s, 0.066 m/s mean, 0.14 p95 | 0.101 m | 1.1% | 2.9% / 4.4% | 7.54 deg/min | 18.04 deg | velocity RMS 0.019 m/s; foot switch 46.5%, slip 16.6% of samples |
| spin | leg odometry, true attitude (diagnostic) | 9.49 m, 143.6 s, 0.066 m/s mean, 0.14 p95 | 0.046 m | 0.5% | 2.3% / 3.3% | 0.0 deg/min | 0.04 deg |  |
| spin | IMU strapdown | 9.49 m, 143.6 s, 0.066 m/s mean, 0.14 p95 | 7540.079 m | 79423.4% | 68213.0% / 261183.9% | 7.54 deg/min | 18.04 deg |  |
| plain_walls | visual odometry | 28.73 m, 119.7 s, 0.24 m/s mean, 0.438 p95 | 0.229 m | 0.8% | 1.0% / 3.4% | 1.17 deg/min | 2.94 deg | 0.5% of 1794 frames bad (few_inliers 4, few_depth 4, few_tracks 1); 157 inliers median |
| plain_walls | leg odometry (+ IMU attitude) | 28.73 m, 119.7 s, 0.24 m/s mean, 0.438 p95 | 2.091 m | 7.3% | 8.8% / 13.6% | 13.08 deg/min | 26.09 deg | velocity RMS 0.039 m/s; foot switch 65.8%, slip 21.7% of samples |
| plain_walls | leg odometry, true attitude (diagnostic) | 28.73 m, 119.7 s, 0.24 m/s mean, 0.438 p95 | 0.231 m | 0.8% | 8.3% / 10.1% | 0.0 deg/min | 0.04 deg |  |
| plain_walls | IMU strapdown | 28.73 m, 119.7 s, 0.24 m/s mean, 0.438 p95 | 11225.669 m | 39076.4% | 32303.9% / 94520.0% | 13.08 deg/min | 26.09 deg |  |
