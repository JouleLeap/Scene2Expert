# How a grasp recovers in Object 0241

**Background Textures · 348 policy steps · Native success**

The controller tested its first grasp, received a score of **0.0053** and started recovery at step 162. Its second closure began at step 239. The next test lift scored **0.9866**. The median finger gaps over the last four observations of the two tests were 3.13 and 62.73 mm. The score is a local estimate of grasp quality. The environment determined success independently.

[Controller predictions](../libero_plus/examples/case.json) · [Phase table](../libero_plus/examples/phases.csv) · [Numerical trace](../libero_plus/examples/worked.npz)

## A single decision

At step 162, the observed world position of the end effector was `[0.04528, -0.11291, 0.10817]` m, with quaternion `[0.99961, -0.02386, 0.01435, -0.00350]` in xyzw order. The finger positions were `[0.00128, -0.00117]` m. The current target in local workcell coordinates was `[0.06295, -0.07819, 0.21000]` m.

The controller sent `[-0.05220, 0.00474, 0.89887, -0.00159, -0.00331, -0.00068, -1.00000]`. The first three entries control translation, the next three control rotation and the last controls the gripper. The simulator returned a position of `[0.04448, -0.11275, 0.11259]` m, reward 0 and done 0. The policy saw the next observation. Reward and done remained in the evaluator.

## Complete phase sequence

Steps start at zero. Negative indices are the ten settling commands. Each row compares the observation before the first command with the observation after the last. Height is the end-effector z coordinate in the world frame.

| Steps | Phase | Height, mm | Finger gap, mm |
| ---: | --- | ---: | ---: |
| -10 to -1 | warm | 256.4 → 257.3 | 41.7 → 77.4 |
| 0 to 9 | start | 257.3 → 257.3 | 77.4 → 78.5 |
| 10 to 20 | survey | 257.3 → 350.4 | 78.5 → 79.1 |
| 21 to 30 | inspect | 350.4 → 355.5 | 79.1 → 79.4 |
| 31 to 39 | survey | 355.5 → 275.7 | 79.4 → 79.6 |
| 40 to 45 | settle | 275.7 → 272.5 | 79.6 → 79.7 |
| 46 to 54 | observe | 272.5 → 201.7 | 79.7 → 79.8 |
| 55 to 63 | inspect | 201.7 → 206.3 | 79.8 → 79.9 |
| 64 to 66 | align | 206.3 → 204.4 | 79.9 → 79.9 |
| 67 to 77 | servo | 204.4 → 111.2 | 79.9 → 79.9 |
| 78 to 86 | inspect | 111.2 → 109.1 | 79.9 → 79.9 |
| 87 to 131 | descend | 109.1 → 82.8 | 79.9 → 80.3 |
| 132 to 154 | close | 82.8 → 87.5 | 80.3 → 17.4 |
| 155 to 161 | test | 87.5 → 108.2 | 17.4 → 2.5 |
| 162 to 172 | recover | 108.2 → 199.7 | 2.5 → 74.4 |
| 173 to 180 | survey | 199.7 → 272.3 | 74.4 → 78.1 |
| 181 to 187 | settle | 272.3 → 267.3 | 78.1 → 78.6 |
| 188 to 197 | observe | 267.3 → 202.5 | 78.6 → 79.1 |
| 198 to 206 | inspect | 202.5 → 207.6 | 79.1 → 79.4 |
| 207 to 210 | align | 207.6 → 204.6 | 79.4 → 79.5 |
| 211 to 220 | servo | 204.6 → 117.6 | 79.5 → 79.7 |
| 221 to 229 | inspect | 117.6 → 114.8 | 79.7 → 79.8 |
| 230 to 238 | descend | 114.8 → 47.8 | 79.8 → 79.9 |
| 239 to 260 | close | 47.8 → 45.6 | 79.9 → 62.7 |
| 261 to 272 | test | 45.6 → 109.6 | 62.7 → 62.7 |
| 273 to 292 | lift | 109.6 → 270.3 | 62.7 → 62.7 |
| 293 to 327 | carry | 270.3 → 248.5 | 62.7 → 62.4 |
| 328 to 338 | place | 248.5 → 193.3 | 62.4 → 62.2 |
| 339 to 347 | release | 193.3 → 190.2 | 62.2 → 71.3 |

## Read the arrays

The trace includes 358 commands with ten settling steps and 359 observations. For policy step t, use array index t + 10. The command at index i connects observations i and i + 1.

| Array | Shape | Meaning |
| --- | --- | --- |
| proprio | 359 × 9 | World xyz in metres, xyzw quaternion, two finger positions in metres |
| action | 358 × 7 | Commands sent to the native step function |
| stage | 358 | Controller phase for each command |
| waypoint_after_step | 358 × 3 | Latest local goal after computing the action, in metres. An unchanged value may persist across steps. NaN means no goal was available |
| feedback | 358 × 2 | Native reward and terminal signal, for scoring only |
| frame_t | 9 | Time indices of sampled RGB frames in the evaluator's log |

The distributed trace omits simulator states and images. To render the episode locally, follow the [installation guide](../libero_plus/INSTALL.md), then run the command below from the libero_plus directory.

~~~bash
python run.py --libero-root "$PLUS_ROOT" --suite Object --id 241 --output runs/example
~~~

## Images in the README

The first panel and the eight training views come from the original LIBERO task “pick up the tomato sauce and place it in the basket.” Each image is a training render. The grid samples different conditions and cameras.

The first panel uses row 1129 of `data/v1/29_000.npz`. Reading the grid from left to right, the top row uses indices 1659, 1294, 1518 and 436 from the same file. The bottom row uses index 1084 from `29_001.npz`, index 1123 from `29_000.npz`, then indices 869 and 337 from `29_001.npz`. Indices refer to the zero-based `im` array of the training build.

The two frames on the right show the LIBERO-Plus evaluation described above. The external camera recorded the can in transit at step 300 and in the basket after step 348. For display we flipped the 128 × 128 simulator images vertically and resized them. The training and evaluation panels depict separate runs.
