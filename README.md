# Webcam-Trained Robot Arm

Teach a simulated robot arm by hand through a webcam, then run the learned policy on my own C++ and Metal (GPU) inference engines.

**1. I teach it.** A webcam tracks my hand. The arm follows it, and pinching my fingers closes the gripper.

![My hand on the webcam moving the simulated arm to pick up the cube](results/teaching_demo.gif)

**2. It does it alone.** After learning from my recorded demos, the policy lifts the cube by itself.

![The trained policy lifting the cube in two new worlds](results/policy_demo.gif)

Both clips play at real speed. The second shows two successful tries from the test below, where the policy lifted the cube 65 times out of 100.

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

## Phase 5 results

I wrote a second engine that runs the same policy on the Mac's GPU, using Metal. It can run many observations at once, called a batch.

![Time for each engine at batch sizes from 1 to 4,096](results/batch_speed.png)

Median time for the whole batch, in microseconds. The fastest in each row is in bold.

| Batch size | My C++ engine (1 core) | My Metal engine | PyTorch, CPU | PyTorch, GPU |
|---|---|---|---|---|
| 1 | **6.8** | 211.8 | 14.5 | 429.8 |
| 64 | 287.0 | 239.8 | **36.4** | 434.3 |
| 512 | 2,519.4 | 380.1 | **199.8** | 488.5 |
| 4,096 | 20,189.2 | 1,512.1 | 1,206.5 | **778.2** |

- **Metal against my C++ engine:** Metal is faster from a batch of 64, and about 13 times faster at 4,096.
- **Metal against PyTorch:** PyTorch on the CPU was faster at every size I tested. My engine beat PyTorch on the GPU up to a batch of 512.
- **For driving the arm, C++ is still the best choice.** The arm needs one prediction at a time, and sending any work to the GPU and waiting for it takes about 200 us.
- **Same answers:** across 1,000 demo observations, the biggest difference from PyTorch was 0.0000012. With Metal driving, the arm lifted the cube 66/100 times on seeds 4000-4099 (PyTorch 65, C++ 66).
- **Speed:** multiplying four pairs of numbers at a time instead of one made Metal about twice as fast on large batches.
- **How it was timed:** on a MacBook Pro M5 running on battery with some background activity, called from Python, normalization included, after warm-up runs. PyTorch on the CPU used 4 threads.

These commands need macOS and the Phase 4 steps above:

```
clang++ -std=c++17 -O2 -fobjc-arc -shared engine/bridge_gpu.mm -framework Metal -framework Foundation -o build/libengine_gpu.dylib
clang++ -std=c++17 -O2 -fobjc-arc engine/parity_gpu.mm -framework Metal -framework Foundation -o build/parity_gpu
./build/parity_gpu
python -m policy.evaluate --engine metal --first-seed 4000 --episodes 100
python -m results.batch_speed
python -m results.batch_chart
```
