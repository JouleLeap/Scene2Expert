# Run Scene2Expert on LIBERO-Plus

Use a Linux x86-64 host with Python 3.10, NVIDIA drivers and EGL. The controller runs its neural networks on the CPU. The simulator uses a GPU to render both RGB streams.

## Install the native environment

Use the [official LIBERO-Plus source](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and the [official asset distribution](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main). Follow the upstream access and attribution terms. Place the benchmark in its own directory. Run these commands from the repository root.

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git ../LIBERO-plus
git -C ../LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
export PLUS_ROOT="$(realpath ../LIBERO-plus)"
cd libero_plus
```

Obtain `assets.zip` from the distribution above. Extract it separately. If it contains nested directories, use the innermost directory named `assets` that contains the resource tree. Put it at `$PLUS_ROOT/libero/libero/assets` or link that directory there. Leave the supplied `bddl_files`, `init_files` and `benchmark` directories in place. No demonstration or RLDS archive is needed to run the controller.

## Runtime

Install NVIDIA driver and EGL support for the host. The command below lists system dependencies on a Debian-family distribution. ImageMagick and Wand are important for native sensor perturbations.

```bash
sudo apt-get install libegl1 libgl1 libglvnd0 libexpat1 libfontconfig1-dev libpython3-stdlib libmagickwand-dev
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-overlay.txt
python -m pip install --no-deps -e "$PLUS_ROOT"
```

The overlay follows the measured installation. OpenCV 4.12 metadata on Python 3.10 requests NumPy 2, while the simulation stack used NumPy 1.26.4. Installing that overlay without dependency resolution preserves the imported versions and avoids installing two OpenCV builds. The version pins cover evaluation. The runner imports the benchmark from the supplied checkout and writes its LIBERO configuration under the output directory.

## Run an episode

In `libero_plus/`, use the following commands with `PLUS_ROOT` set to the benchmark checkout.

```bash
python run.py --libero-root "$PLUS_ROOT" --suite Object --id 241 --output runs/one
python summarize.py runs/one --out runs/one-report
```

The suite name is one of Spatial, Object, Goal or Long. The ID starts at one within a suite. A rollout writes the raw instruction, its canonical interpretation, network predictions, action phases and termination record to JSON. The adjacent NPZ contains the initial state, sampled camera frames, proprioception, target positions, commands and simulator feedback.

## Evaluate every variant

```bash
python run.py --libero-root "$PLUS_ROOT" --devices 0,1,2,3,4,5,6,7 --workers 10 --output runs/native
python summarize.py runs/native --out runs/report
```

The worker count is per GPU. Use `--devices 0 --workers 1` to run sequentially. Parallelism changes how the episodes are distributed. All workers follow the same 600-step protocol. Keep several gigabytes free for the native rollout records.

Repeat the same command to finish an interrupted run. The launcher skips a variant only when its completed JSON exists. Keep a separate output directory for each model. Use `--controller /path/to/work/policy` to evaluate a fresh build. The language adapter stays in the supplied controller directory.

## Inspect the recorded results

```bash
python summarize.py results/episodes.csv --out report
```

This command requires only standard Python. It computes the pooled score and the category macro average and writes CSV tables by suite, perturbation and their intersections.

## Inspect the controller's decisions

From the same directory, run either command below. The first reads the recorded counts. The second extracts decisions from a new run. Both commands use NumPy.

~~~bash
python activity.py results/event_counts.csv --out report
python activity.py runs/native --out runs/report
~~~

[Online decision counts](../docs/METHOD.md#how-often-the-controller-used-feedback) · [Evaluation protocol](../docs/PROTOCOL.md) · [Rebuild the controller](training/README.md)
