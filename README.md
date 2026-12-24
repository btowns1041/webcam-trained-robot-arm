# arm-by-hand

Teach a simulated robot arm by hand through a webcam, then run the learned policy on my own C++ inference engine.

## Layout

| Folder | Phase | What goes in it |
|---|---|---|
| `control/` | 1 | Simulator, hand tracking, smoothing, mapping, live control |
| `demos/` | 2 | Recording and replaying demonstrations |
| `policy/` | 3 | Behavior cloning with action chunking, success rate tests |
| `engine/` | 4, 5 | C++ and Metal inference engine |
| `results/` | 4 to 6 | Benchmark scripts, measured numbers, charts |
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
## Phase 4 results

I wrote a C++ engine that runs the trained policy without PyTorch. It uses only the C++ standard library, and Python calls it through `ctypes`.

| | PyTorch (CPU) | My C++ engine |
|---|---|---|
| Lifted the cube, seeds 4000-4099 | 65/100 | 66/100 |
| Median time per prediction | 15.7 us | **6.6 us** |

- **Same answers:** across 1,000 demo observations, the biggest difference from PyTorch was 0.0000013. The one extra lift comes from tiny rounding differences, not a better policy.
- **Speed:** my first version took 22.7 us, slower than PyTorch. Keeping 16 running totals instead of 1 lets the CPU work on several numbers at once.
- **How it was timed:** one prediction at a time on a MacBook Pro M5, called from Python, normalization included, 10,000 runs after 1,000 warm-up runs. PyTorch used its default settings and the C++ engine used one thread.

```
mkdir -p build
clang++ -std=c++17 -O2 -shared engine/bridge.cpp -o build/libengine.dylib
python -m engine.export
python -m policy.evaluate --engine cpp --first-seed 4000 --episodes 100
python -m results.speed
```