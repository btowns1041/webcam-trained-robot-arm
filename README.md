# arm-by-hand

Teach a simulated robot arm by hand through a webcam, then run the learned policy on my own C++ inference engine.

## Layout

| Folder | Phase | What goes in it |
|---|---|---|
| `control/` | 1 | Simulator, hand tracking, smoothing, mapping, live control |
| `demos/` | 2 | Recording and replaying demonstrations |
| `training/` | 3 | Behavior cloning, diffusion policy, success rate tests |
| `engine/` | 4, 5 | C++ and Metal inference engine |
| `results/` | 5, 6 | Benchmark scripts, measured numbers, charts |
| `tests/` | all | Python tests |
| `data/` | 2 on | Recorded demos, trained weights, raw videos. Not in git |

Each phase is built on its own branch and merged into `main` when it is done.
`data/` lives only in the main project folder, so every phase can read the same files.
