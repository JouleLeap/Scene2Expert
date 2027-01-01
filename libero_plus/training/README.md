# Rebuild every network from simulation

This recipe starts with the four task suites from the original LIBERO repository. The source directory contains the simulation programs, physics and camera utilities, network definitions and controller source. **There are no pretrained weights or recorded demonstrations in the training input.** The external instruction adapter and target evaluator remain outside the sandbox.

## Prepare the host

We used Linux, Python 3.10.12, 256 logical CPUs, eight NVIDIA RTX PRO 5000 72 GB GPUs, CUDA 12.8 and MuJoCo EGL. Allow 400 GiB or more of free local storage. The default job assigns work to GPU indices 0 through 7. The Long locator uses GPU 0 for its first two stages and GPU 6 for the remaining stages. Bubblewrap and unprivileged user namespaces are required for this launch path.

Install the OS packages listed in [INSTALL.md](../INSTALL.md) and `bubblewrap`. From `libero_plus/training/`, choose a fresh working directory and install only general dependencies. Use a Python 3.10 virtual environment created by the host's system Python. The isolated launcher runs `/usr/bin/python3`.

```bash
export BUILD_ROOT="$HOME/scene2expert-build"
mkdir -p "$BUILD_ROOT"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$BUILD_ROOT/checkout"
git -C "$BUILD_ROOT/checkout" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python3.10 prepare_source.py "$BUILD_ROOT/checkout" "$BUILD_ROOT/source"
python3.10 -m venv "$BUILD_ROOT/venv"
source "$BUILD_ROOT/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r ../requirements.txt
python -m pip install --no-deps -r ../requirements-overlay.txt
python prepare_runtime.py "$BUILD_ROOT/runtime"
```

The source preparation script copies the original environment, assets, benchmark definitions and utilities. It copies ten BDDL definitions per suite. Both demonstrations and the saved initial state banks stay outside the mount. The runtime staging script copies general Python dependencies into a read-only import tree.

## Launch one clean build

```bash
python sandbox.py --source "$BUILD_ROOT/source" --runtime "$BUILD_ROOT/runtime" \
  --workspace "$BUILD_ROOT/work"
```

The launcher creates the working directory, copies only [src](src) into it, clears the environment and starts a network-isolated process. For scheduling, the measured run generated the independent `a12` and `v12` pools as soon as spare CPU cores became available. The release script can generate them later, with the same seeds, before their first use. The [agent settings and prompt](../../docs/isolation/README.md) document the separate development session. The command above rebuilds the delivered design without calling an agent.

The controller is ready when `$BUILD_ROOT/work/BUILT` exists. Use the resulting `policy/` directory with the evaluation command in [INSTALL.md](../INSTALL.md). A new build should use a new workspace. The `--resume` flag is for an interrupted build in the same workspace. It skips completed stages. For an incomplete stage, the fitting script reuses an optimizer checkpoint where supported. Other stages restart from their inputs.

## What is generated

[The training entry point](src/fresh.py) fixes the generator arguments, random seeds, shard counts, training stages and learning rates. It runs independent generation and fitting jobs concurrently. Before a fitting stage begins, all shards it consumes must be present. This keeps a fast renderer from changing the examples available to an epoch. Differences in drivers, rendering and GPU arithmetic can still change learned coefficients.

1. **Measure the workcell.** Survey the original assets, joints, camera geometry and support regions. Compile the task catalog. The generator uses an untrained controller in `src/deploy/`. The deployment program in `src/policy/` receives the new weights at assembly.
2. **Generate observations.** Render objects, fixtures and work surfaces under mixed appearance and geometry changes. Collect multi-view geometry, orientation, camera alignment, close-up grasp offsets and confidence labels. The exact perturbation definitions are in [checklist.py](src/checklist.py).
3. **Generate interaction evidence.** Save a decision state and try 16 control branches. Store the resulting finger and wrist histories and outcome labels. The grasp classifier uses successful and unsuccessful attempts. Search is restricted to training.
4. **Train the experts.** Train four suite-specific locators in parallel, progressively introducing the additional visual pools. Retain an intermediate Long locator for close observations. Train the view-fusion, orientation, alignment, mechanism, compartment, wrist correction and grasp networks from the generated pools.
5. **Assemble the controller.** Export 13 networks and the task programs into the same policy directory. The [assembly map](lineage.json) links each deployed weight file to the training output from which it was copied. Each generated pool has a manifest. Training logs record counts and solver progress.

## How the simulations teach the controller

### What each image teaches

The simulator supplies projected target points, poses and joint measurements as labels. The controller sees RGB images and robot feedback during deployment. Several networks can learn from the same images.

| Training views | Images | Targets | How the controller uses the predictions |
| --- | ---: | --- | --- |
| Object localization | 3,073,712 | Target pixel, height correction and confidence | Intersect a camera ray with a height plane and combine estimates across views |
| Object orientation | 447,552 | Yaw and confidence | Align the fingers with the object |
| Workcell alignment | 368,640 | Need for a new observation and correction to the reference frame | Reobserve and update the local coordinate system |
| Wrist close-ups | 331,520 | Local displacement and confidence | Correct the approach before closing the fingers |
| Moving fixtures | 258,048 | Joint state and confidence | Estimate how far a mechanism has moved |
| Compartments | 73,728 | Horizontal offset of the opening | Align the approach to a narrow opening |

The four suite locators and the additional close-range locator for Long draw on the localization pools. The [fusion MLP](src/fit_fuse.py) learns to combine estimates from several views of a target. It reuses images from `v5`, which count only once in this table. The alignment trigger and frame estimator share 122,880 sets of three images.

### What each action teaches

The simulator saves a decision state, restores it before each attempt and varies the approach, wrist angle, contact conditions or timing. The generator measures the local outcome of each attempt. All 16 attempts contribute to training, including misses.

| Motion | Saved states | Branches | Positive labels | Condition for a positive label |
| --- | ---: | ---: | ---: | --- |
| Initial grasp | 21,518 | 344,288 | 231,233 | Object rises more than 28 mm |
| Second-object grasp | 896 | 14,336 | 10,185 | Second object rises more than 32 mm |
| Grasp recovery | 3,456 | 55,296 | 34,670 | Object rises more than 33 mm on a retry |
| Drawer pull | 1,324 | 21,184 | 3,267 | Drawer joint position falls below −80 mm |
| Stove control | 1,028 | 16,448 | 2,953 | Stove joint coordinate exceeds 0.5 |
| Plate push | 482 | 7,712 | 2,099 | Plate advances more than 40 mm along the positive world y axis |
| **Total** | **28,704** | **459,264** | **284,407** | **174,857 negative labels** |

The [initial attempts](src/action_data.py) include separate tests for articulated fixtures and pushing. The [second-object generator](src/recovery.py) advances the controller through an earlier operation before branching. The [recovery generator](src/action_repair.py) induces a grasp error and branches from the subsequent approach. The generator determines the label from motion in the simulator. A positive label can occur well before the complete task succeeds.

**One example from the training build.** In `data/a1/029_002.npz`, state index 3 (zero-based, seed 4290203), eight of the sixteen attempts lifted the tomato sauce can more than 28 mm. On attempt 2, the last recorded finger gap was 3.2 mm and the can remained on the table. On attempt 6, the gap was 47.5 mm and the can rose 63.7 mm. The [technical report](../../docs/Scene2Expert.pdf#page=2) plots all sixteen outcomes. The two attempts share a starting state and have opposite labels.

### How a branch affects the next command

The [training script](src/fit_grasp.py) pools all six groups to train **one 29,569-parameter MLP**. Each row contributes a 36-dimensional vector and one binary label from `out[..., 0]`. The vector contains a 24-way object indicator, six finger gaps, the three components of wrist displacement and the three components of the planned grasp offset. The last three groups of features are divided by 40, 80 and 60 mm, respectively. The network has hidden widths 128, 128 and 64 with SiLU activations. Training uses binary cross-entropy on the logits, AdamW, batches of up to 1,024 and 24 epochs. The learning rate starts at 0.003 and drops to 0.0005 for the last five epochs.

After a test lift, the [predictor](../controller/predict.py) scores the observed grasp. The [control program](../controller/policy.py) combines this score with the recent finger gap and the state of the attempt. It chooses whether to carry, retry or withdraw. The geometric controller generates the seven action values. No branch search runs during deployment. [Object 0241](../../docs/TRACE.md) shows this decision in an evaluation episode.

## Training data

The build produced **4,553,200 RGB views** for visual supervision and **459,264 simulated action branches** from **28,704 decision states**. Each branch starts from the saved state of its group. Counts refer to stored examples before epoch sampling. Several views can depict the same scene.

| Data pool | Shards | RGB views | Decision states | Branches |
| --- | ---: | ---: | ---: | ---: |
| a1 | 1,440 | — | 17,280 | 276,480 |
| a10 | 128 | — | 512 | 8,192 |
| a12 | 192 | — | 1,152 | 18,432 |
| a2 | 140 | — | 2,240 | 35,840 |
| a3 | 160 | — | 1,280 | 20,480 |
| a4 | 210 | — | 1,680 | 26,880 |
| a5 | 96 | — | 384 | 6,144 |
| a6 | 120 | — | 720 | 11,520 |
| a7 | 288 | — | 1,728 | 27,648 |
| a8 | 144 | — | 1,728 | 27,648 |
| caddy | 192 | 73,728 | — | — |
| context | 480 | 368,640 | — | — |
| link | 336 | 258,048 | — | — |
| servo | 370 | 331,520 | — | — |
| v1 | 960 | 2,119,680 | — | — |
| v10 | 128 | 16,384 | — | — |
| v12 | 192 | 32,256 | — | — |
| v2 | 140 | 322,560 | — | — |
| v3 | 160 | 14,080 | — | — |
| v4 | 210 | 33,600 | — | — |
| v5 | 400 | 480,000 | — | — |
| v6 | 120 | 13,680 | — | — |
| v8 | 144 | 41,472 | — | — |
| v9 | 222 | 447,552 | — | — |

The [counts](sample_counts.csv) cover 6,972 shards. Image totals count the input frames in the visual pools. They exclude debug images saved alongside physical traces. Branch counts include successes and failures. Only the simulation programs and their seeds are required to generate these data.

[Controller details](../../docs/METHOD.md) · [Sandbox boundaries](../../docs/isolation/README.md) · [Native evaluation](../../docs/PROTOCOL.md)
