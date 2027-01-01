# How the agent worked

## What the agent received

We started GPT-6.3 Astra at **xhigh** reasoning effort in a new, ephemeral session. The [original prompt in Chinese](prompt.txt) is the complete task specification. It asks the agent to build a compact controller for 40 original LIBERO tasks, generate its own mixed perturbations, diagnose failures and improve the system through repeated simulation.

The prompt sets a 95% target for testing on the agent's own variations. That number is a design objective. The separately reported benchmark score comes from an external evaluator.

[Model and tool configuration](configuration.json) · [Session launch settings](launch.json) · [Linux launcher](../../libero_plus/training/sandbox.py)

The session started without a prior conversation, project documents, capability roots or imported memories. The only work tool was `lab`. It accepted a shell command or a job identifier. Each invocation ran inside a fresh Linux sandbox with persistent files in `/work`, separate temporary storage and no network route to the outside. The agent had no web search, host shell, browser, plugins or channel to other developers. The exported launch settings replace the host-specific working directory with a descriptive name.

## What the simulation process could see

| Location | Access | Contents |
| --- | --- | --- |
| `/opt/source` | Read only | Original LIBERO simulator code, benchmark definitions, utilities, assets and the four sets of ten task definitions |
| `/opt/config` | Read only | Simulator paths. Both demonstration data and saved initial states point to the empty directory `/tmp/empty` |
| `/opt/sim`, `/opt/numeric`, `/opt/images`, `/opt/python` | Read only | General simulation, numerical, image and Python dependencies |
| `/opt/bin` | Read only | Python launcher |
| `/work` | Read and write | A private workspace. The development session began with an empty directory |
| `/tmp`, `/dev/shm` | Temporary | Per-invocation scratch files, caches and shared memory |

The task input contained **no LIBERO-Plus source, instructions, assets, initial states, examples or scores**. It also excluded LIBERO human demonstrations, recorded trajectories, saved reset banks and pretrained weights. The [source preparation program](../../libero_plus/training/prepare_source.py) lists the files that enter the workspace. It selects only the four task suites and the original simulator files needed to run them.

The host exposed 256 logical CPUs and eight NVIDIA RTX PRO 5000 72 GB GPUs. The session specified up to 800 GiB of persistent workspace. Scheduling and hardware were shared. Bubblewrap created separate namespaces with `--unshare-all`, cleared the environment and dropped capabilities. The launcher mounts system executables, libraries, fonts, device information and NVIDIA devices for Linux, CUDA and EGL. Its full mount list and environment variables are in [sandbox.py](../../libero_plus/training/sandbox.py).

The model service ran outside the Linux process. The host relayed tool calls and recorded their outputs. The sandbox had no network client for model inference. The model's pretraining is separate from the files and tools available to this session.

## Development, training and evaluation

During development the agent wrote the simulation programs, neural architectures, training routines and motion code. It observed results only from the original workcells and variations it generated itself. The prompt, settings and launcher document the conditions under which that code was written. Running the training recipe does not require a model service.

For the rebuild we placed the selected source files in a separate workspace. It contained no learned weights, generated samples or previous optimizer states. We ran the same source preparation and restricted the simulator to original LIBERO. The [training recipe](../../libero_plus/training/README.md) explains how each stage constructs its data and initializes its networks.

The external evaluation process had its own simulator, language adapter and scoring code. It received a copy of the controller. No evaluation result, transcript or file went back to the development agent or the training process. The [protocol](../PROTOCOL.md) describes the language adapter and the scope of the benchmark result.
