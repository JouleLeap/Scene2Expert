# Scene2Expert — Compiling Embodied Intelligence into Tiny Neural Experts

Kangyun Zhou · JouleLeap

**Benchmark** · LIBERO-Plus, native simulation  
**Method** · Suite-conditioned hybrid controller with neural perception and explicit manipulation programs  
**Result** · 94.56% pooled success (9,484 of 10,030 episodes). The mean of the seven category rates is 94.32%.  
**Neural parameters** · 9,908,998 total, [2.60M active per episode on average](../docs/METHOD.md#active-parameters-per-episode)  
**Training demonstrations** · 0

An offline agent built the manipulation system using the original LIBERO robot, cameras, objects and 40 task definitions. It wrote simulation programs to generate training data, designed the neural experts and implemented the feedback controller. We rebuilt the system from source in an isolated workspace. Neither the agent nor the training process had access to LIBERO-Plus or human demonstrations.

A separate rule-based adapter maps the suite and instruction to a known task. It includes aliases derived from public benchmark paraphrases. The controller uses task-specific sequences, geometric priors, two RGB cameras and robot proprioception. It has no access to depth maps, simulator state, contacts or reward. It runs without an online agent or language model.

Each variant receives one attempt with seed 0 and the first provided initial state. We allow 10 settling steps followed by at most 600 policy steps in every suite. The native success signal terminates the episode. We pool all variants to calculate the main score.

We suggest listing Scene2Expert under hybrid controllers or systems built by offline agents. The result measures robustness on known tasks under perturbations.

[Technical report, p. 4](../docs/Scene2Expert.pdf) · [Results](results/SCORES.md) · [Protocol](../docs/PROTOCOL.md) · [Controller](controller) · [Training](training/README.md) · [Prompt and isolation](../docs/isolation/README.md)
