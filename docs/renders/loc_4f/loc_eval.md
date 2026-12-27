# loc_eval (SPEC_PERCEPTION 4f)

## Walks

| run | end | legs | sim s | max error cm | RMSE cm | max heading deg | heading RMSE deg | max sigma cm | counted contact ticks | fell |
|---|---|---|---|---|---|---|---|---|---|---|
| every_room__seed0 | arrived  | 11/11 | 207.2 | 2.4 | 1.1 | 0.5 | 0.13 | 1.6 | 0 | no |
| every_room__seed1 | stuck  | 4/11 | 62.52 | 2.1 | 1.1 | 0.47 | 0.13 | 1.4 | 0 | no |
| every_room__seed2 | unreachable no_path | 10/11 | 169.56 | 3.4 | 1.4 | 0.34 | 0.11 | 1.6 | 0 | no |
| passive__every_room | lost  | 2/11 | 27.08 | 2.7 | 1.6 | 0.37 | 0.22 | 1.6 | 0 | no |
| clock_5ms__every_room | arrived  | 11/11 | 211.84 | 4.2 | 2.1 | 2.12 | 0.3 | 1.9 | 0 | no |
| plain_walls__nominal | arrived  | 7/7 | 126.04 | 3.3 | 1.2 | 0.56 | 0.25 | 1.6 | 0 | no |

## nav_eval, 100 pairs and the named and doorway cases

| pose | pairs | all reachable | unreachable reported | falls | runs with counted contact | stops (lost / uncertain / blocked) | max error cm | RMSE cm | max heading deg |
|---|---|---|---|---|---|---|---|---|---|
| true | 99/100 (99%) | 117/119 (98%) | 3/3 (100%) | 0 | 0 | - | - | - | - |
| estimate, seed0 | 95/100 (95%) | 114/119 (96%) | 3/3 (100%) | 0 | 0 | 3 / 0 / 0 | 4.5 | 1.2 | 1.14 |
| estimate, seed1 | 94/100 (94%) | 110/119 (92%) | 3/3 (100%) | 0 | 0 | 4 / 0 / 0 | 3.8 | 1.2 | 1.16 |
| estimate, seed2 | 92/100 (92%) | 110/119 (92%) | 3/3 (100%) | 0 | 0 | 5 / 0 / 0 | 4.2 | 1.2 | 1.5 |
| estimate, seed3 | 98/100 (98%) | 116/119 (97%) | 3/3 (100%) | 0 | 1 | 0 / 0 / 0 | 3.7 | 1.2 | 1.45 |
| estimate, seed4 | 98/100 (98%) | 116/119 (97%) | 3/3 (100%) | 0 | 0 | 0 / 0 / 0 | 4.0 | 1.2 | 0.94 |
| estimate, seed5 | 96/100 (96%) | 114/119 (96%) | 3/3 (100%) | 1 | 0 | 1 / 0 / 0 | 10.2 | 1.2 | 40.34 |
