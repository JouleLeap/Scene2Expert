# Evaluation protocol

## Episodes

We use the [native LIBERO-Plus implementation](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182). The controller receives the suite and one instruction at the beginning of an episode. The four suites share a single set of weights and one controller implementation.

| Suite | Registry key | Public variants | Settling steps | Policy limit |
| --- | --- | ---: | ---: | ---: |
| Spatial | libero_spatial | 2,402 | 10 | 600 |
| Object | libero_object | 2,518 | 10 | 600 |
| Goal | libero_goal | 2,591 | 10 | 600 |
| Long | libero_10 | 2,519 | 10 | 600 |

Each variant receives one scored attempt. The evaluator constructs a fresh offscreen environment with both cameras at 128 × 128. It seeds Python, NumPy, PyTorch and the environment with zero, calls `reset()` and applies the first supplied state with `set_init_state()`. Consequently, the result for robot initialization measures the state that survives that sequence. We leave the upstream reset and rendering behavior intact.

The evaluator takes ten zero-motion steps with an open gripper. The policy then receives up to 600 steps, including its own ten-step observation period. This limit matches the [default in the benchmark repository](https://github.com/sylvestf/LIBERO-plus/blob/main/libero/configs/eval/default.yaml). Some evaluations use shorter, suite-specific limits. The controller's own waiting, inspections, grasp tests and retries all count toward its budget.

We used Python seed 20270101 to shuffle the evaluation order. The native task index starts at zero. The public IDs in the tables and the command line start at one. Independent processes distribute episodes across devices. They share no action history or online updates.

## Controller interface

The [language adapter](../libero_plus/controller/s2e_instruction.py) accepts the suite and raw instruction. It attempts an exact match, removes simulator suffixes and uses ordered phrase and object rules to resolve paraphrases when needed. The vocabulary includes aliases derived from public LIBERO-Plus paraphrases. The resulting canonical instruction selects a task program. An unmatched instruction counts as failure. In this run, removing simulator suffixes resolved 8,308 instructions. The phrase rules resolved 1,720 more. These counts describe which code path returned a program. A match alone does not establish that the program captured the intended meaning.

| Field | Representation | Use |
| --- | --- | --- |
| Third-person RGB | 128 × 128 × 3 uint8 | Assess global alignment and mechanism state |
| Wrist RGB | 128 × 128 × 3 uint8 | Locate and orient objects, refine grasps and assess fixtures |
| End-effector position | Three values in metres, world frame | Visual geometry and position feedback |
| End-effector orientation | Quaternion in xyzw order | Camera rays and orientation feedback |
| Finger positions | Two joint positions in metres | Gripper opening and grasp evidence |
| Command | Seven normalized values in [−1, 1] | Translation, axis-angle rotation and gripper command, with +1 closing and −1 opening |

The policy estimates a local working frame from images and proprioception. It stores recent observations, action history and the current program stage. Expected object locations, object-specific offsets and task sequences are explicit. The controller can fall back to a nominal location when the visual prediction is unreliable. The evaluator keeps simulator state, scene identifiers, perturbation labels, object poses, contact events, rewards and success flags outside the policy.

## Scoring

The first native success signal ends an episode. Reaching the horizon without success is a failure. A program can finish its planned motions without satisfying the environment. In that case the controller waits with zero motion and an open gripper. Environment construction errors are logged separately. When resumed, the launcher processes missing outputs, including unresolved exceptions. Completed failures keep their original score.

The evaluator recorded 9,484 successes, 544 timeouts and two instructions that the parser could not resolve. Two scene construction calls required an internal retry after a randomization error. Both retries happened before the controller started. No completed episode was retried. No runtime exception remained unresolved.

The headline score divides successes by 10,030. Each suite and each perturbation category is also reported using its own number of episodes. The category macro average gives each of the seven categories equal weight. These statistics answer different questions because the categories have unequal sizes.

## Scope

The offline agent developed the physical controller using original LIBERO assets and self-generated data. The separate training process started from source code and zero trained weights. The external evaluator was the only process that ran the target environment. The reported system includes the rule-based language adapter. No test-time model fitting, simulator branching or agent calls take place.

[Installation and commands](../libero_plus/INSTALL.md) · [Numerical example](TRACE.md) · [Sandbox configuration](isolation/README.md)
