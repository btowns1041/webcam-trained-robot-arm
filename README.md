# arm-by-hand

Teach a simulated robot arm by hand through a webcam, then run the learned policy on my own C++ inference engine.

## Layout

| Folder | Phase | What goes in it |
|---|---|---|
| `control/` | 1 | Simulator, hand tracking, smoothing, mapping, live control |
| `demos/` | 2 | Recording and replaying demonstrations |
| `policy/` | 3 | Behavior cloning with action chunking, success rate tests |
| `engine/` | 4, 5 | C++ and Metal inference engine |
| `results/` | 5, 6 | Benchmark scripts, measured numbers, charts |
| `tests/` | all | Python tests |
| `data/` | 2 on | Recorded demos, trained weights, raw videos. Not in git |

Each phase is built on its own branch and merged into `main` when it is done.
`data/` lives only in the main project folder, so every phase can read the same files.

## Phase 3 results

A small neural network learned to lift the cube from 48 of my hand-recorded demos (5 more were held back for validation).

| Policy | Lifted the cube | Test seeds |
|---|---|---|
| Predicts 1 action at a time | 2/50 (4%) | 1000-1049 |
| Predicts 10 actions at a time | **65/100 (65%)** | 4000-4099 |

Settings were chosen on seeds 1000-1049. The 65% comes from seeds that were not used for training or for choosing settings.

```
python -m policy.train
python -m policy.evaluate --first-seed 4000 --episodes 100
```
