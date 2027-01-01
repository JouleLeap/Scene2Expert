# **9.91M total parameters, 2.60M active parameters per episode on average, 94.56% success on LIBERO-Plus.**

[![Scene2Expert by JouleLeap](docs/scene2expert.png)](docs/TRACE.md)

<p align="center">
  <a href="docs/Scene2Expert.pdf"><strong>Technical report</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/INSTALL.md"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/controller"><strong>Code &amp; weights</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/training/README.md"><strong>Training</strong></a> &nbsp;·&nbsp;
  <a href="docs/isolation/prompt.txt"><strong>Original prompt</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/results/episodes.csv"><strong>Episode results</strong></a>
</p>

### **Zero human demonstrations used in training.**

### **Agent-free execution with RGB-only vision and robot feedback.**

- **9,908,998 neural parameters** across **11 visual networks and 2 MLPs**. [Active parameter counts](docs/METHOD.md#active-parameters-per-episode)
- **4,553,200 training views** and **459,264 simulated action branches**, all generated from the original workcells.
- **40 task families** with explicit programs for observation, motion and recovery.
- **40.16 MB** for all controller code, weights and task definitions.

[Read the exact prompt](docs/isolation/prompt.txt) · [Inspect the sandbox](docs/isolation/README.md) · [Rebuild from the original simulator](libero_plus/training/README.md)

## Scene2Expert — Compiling Embodied Intelligence into Tiny Neural Experts

**What would a robot need to carry on board if an agent could study its workplace in advance?**

Scene2Expert uses an offline agent as an **embodied intelligence compiler**. The agent takes a description of the workplace and the tasks, builds a simulator or works with an existing one, and generates its own training examples. It trains small neural networks and writes the control programs that call them. The resulting controller can run locally, without a connection to the agent.

[![One LIBERO task, eight simulated training views and two frames from the autonomous execution on LIBERO-Plus. The robot lifts a can of tomato sauce and puts it in the basket.](docs/workcell.png)](docs/TRACE.md#images-in-the-readme)

### From one representative scene to many possible situations

1. **Real to sim.** Measure a representative workcell. The robot geometry, camera calibration, object shapes and contact properties give the agent enough information to model the task in simulation.
2. **Sim to more sim.** Vary the scene and the physics. Try different actions from the same starting state. A successful lift and a failed grasp can both teach the robot what to do next.
3. **Sim to real.** Deploy the experts with a feedback controller. Each expert answers a specific question. Where is the rim? Has the drawer opened? Did the fingers close around the object?

### What we tested on LIBERO-Plus

The agent used the original LIBERO simulator to vary camera pose, lighting, layout, object geometry, friction and sensor response. For each of 28,704 decision states, it simulated 16 alternative actions. The images taught the visual experts where to grasp. The [action outcomes](libero_plus/training/README.md#what-each-action-teaches) taught a small network to recognize when a grasp had succeeded.

We then rebuilt all 13 networks in a fresh, isolated workspace. We started with source code and the original LIBERO workcells, regenerated the training examples and trained each network from scratch. The rebuilt weights are the ones distributed here.

This experiment measures **simulation-to-simulation transfer**. The tasks are familiar. The controller has to perform them when the scene, robot or instruction changes.

### How it acts without depth

Consider the task of placing tomato sauce in a basket. The robot moves its wrist toward the expected location of the sauce. A visual expert predicts an image point and the height of the object. The controller traces a ray from the wrist camera to that height to obtain a 3D grasp target. If the estimate is unreliable, the controller can fall back to the position recorded for the original workcell.

On a difficult approach, the robot takes a closer look. A second network predicts a correction to the grasp point. The fingers close, and the robot tries to lift the object. A grasp expert uses the finger opening and wrist motion to decide whether the robot should continue or try again.

In [Object 0241](docs/TRACE.md), the grasp score was **0.005** after the first test lift. The robot opened the gripper, withdrew and tried again. The second score was **0.987**. The simulator reported success after **348 policy steps**.

### Native evaluation results

| Suite | Successes | Episodes | Success rate |
| --- | ---: | ---: | ---: |
| Spatial | 2,347 | 2,402 | 97.71% |
| Object | 2,471 | 2,518 | 98.13% |
| Goal | 2,249 | 2,591 | 86.80% |
| Long | 2,417 | 2,519 | 95.95% |
| **Overall** | **9,484** | **10,030** | **94.56%** |

Each public variant contributes one episode. The evaluator allows **600 policy steps per episode** in all four suites after ten settling steps. It stops at the first success reported by the native environment.

[Seven perturbations](libero_plus/results/SCORES.md) · [Suite breakdown](libero_plus/results/suite_category.csv) · [Evaluation protocol](docs/PROTOCOL.md) · [Numerical example](docs/TRACE.md) · [How often the controller used feedback](docs/METHOD.md#how-often-the-controller-used-feedback)

### How to interpret the result

Scene2Expert is a **suite-conditioned hybrid controller built by an offline agent**. It combines neural estimates with explicit task sequences, geometric priors and feedback rules. The agent makes design decisions during development. During execution, the controller selects and runs its own programs without a language model, code generation or online simulation search.

**Language.** A rule-based parser maps the suite and instruction to one of the known tasks. It strips simulator suffixes and recognizes alternative names and descriptions, including aliases from public LIBERO-Plus paraphrases. The small networks handle perception and manipulation. Open-ended language understanding is outside their scope.

### Reproduce the result

To recompute the tables from the recorded outcomes, run

```bash
cd libero_plus
python summarize.py results/episodes.csv --out report
```

To run the controller, follow the [installation instructions](libero_plus/INSTALL.md). From the same directory, run one episode or the entire benchmark. Use the same output directory to resume an interrupted evaluation.

```bash
python run.py --libero-root "$PLUS_ROOT" --suite Object --id 241 --output runs/one
python run.py --libero-root "$PLUS_ROOT" --devices 0 --workers 1 --output runs/native
python summarize.py runs/native --out runs/report
```

[Controller](libero_plus/controller/policy.py) · [Training source](libero_plus/training/src) · [Third-party materials](libero_plus/THIRD_PARTY.md) · [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)

The controller occupies 40,155,040 bytes, including all weights, Python source, the instruction adapter and the task catalog. Size uses decimal megabytes and excludes the simulator, Python packages, evaluation code and training files.

---

<sub><strong>A Note from the Submitter</strong></sub>

<sub>I'm a little sorry for using a sensational headline to attract attention.</sub>

<sub>It is now an indisputable fact that agents powered by large models possess extraordinarily powerful capabilities for understanding embodied tasks, far beyond what people once imagined possible. However, how to actually make use of these capabilities of large models in real, practical, real-world tasks directly related to production remains an important, interesting, and highly promising open question. Scene2Expert is our preliminary exploration of this question. On this first day of 2027, I hope it opens an entirely new path toward embodied intelligence.</sub>

<sub>We will soon share the performance of the Scene2Expert framework on real-robot tasks.</sub>

<sub>Kangyun Zhou</sub><br>
<sub>JouleLeap 焦耳阶跃</sub>&nbsp;&nbsp;<a href="https://github.com/JouleLeap"><img src="docs/jouleleap.svg" width="130" align="middle" alt="JouleLeap on GitHub"></a>
