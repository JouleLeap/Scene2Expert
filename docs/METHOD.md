# From a calibrated workcell to a controller

![An agent models the scene, varies the simulation and trains the experts. The robot then acts on feedback.](pipeline.svg)

## What the program knows

The source simulator defines the robot, camera geometry, fixtures and objects. The builder inspects each of the 40 original tasks to obtain the instruction, goals, reference positions, articulation axes and the poses of supporting surfaces. The task catalog stores a sequence of operations and nominal geometry. It never contains a trajectory for a target variant.

The program encodes choices that depend on the task. Examples include moving a bowl out of the path of a drawer, grasping an object by its rim and guiding a book into a narrow compartment. A feedback loop converts each local target pose into a bounded end-effector command.

## How the system learns

The agent designed simulation programs that vary camera calibration, object placement, support geometry, clutter, visual appearance, gripper behavior and contact dynamics. Different generators address different decisions. Some render a scene from several camera poses. Others step the physics from one decision state with several grasp attempts. Successful and failed branches both contribute labels to the grasp classifier.

The [six groups of action outcomes](../libero_plus/training/README.md#what-each-action-teaches) train a single classifier. It scores the grasp after a test lift. The motion program combines its prediction with the measured finger gap, selects the next phase and computes the robot commands.

| Neural component | Networks | Parameters | Output |
| --- | ---: | ---: | --- |
| Suite-specific object locators | 4 | 4,702,012 | Image keypoint, height correction and confidence |
| Auxiliary close-range locator | 1 | 1,175,503 | Additional local estimate for Long |
| Alignment trigger | 1 | 516,703 | Whether the controller needs a new observation of the workcell |
| Working-frame estimator | 1 | 1,665,831 | Position and orientation correction with confidence |
| Orientation estimator | 1 | 578,614 | Object yaw and confidence |
| Multi-view fusion | 1 | 47,782 | Position, orientation and reliability |
| Mechanism estimator | 1 | 102,674 | State of an articulated fixture |
| Compartment locator | 1 | 5,570 | Horizontal adjustment for a narrow opening |
| Wrist correction | 1 | 1,084,740 | A local three-dimensional displacement and confidence |
| Grasp classifier | 1 | 29,569 | Probability of a successful grasp |
| **Total** | **13** | **9,908,998** | **11 visual networks and 2 MLPs** |

Parameter counts include every learned scalar once, across the complete controller. Only one of the four suite-specific locators can run in a given episode. The auxiliary locator is available for Long. Other experts are called when the program reaches the relevant decision.

## Active parameters per episode

We count each network’s learned parameters once in an episode if it ran at least once. A rejected prediction counts because the network still ran. Calling a network on more frames adds no parameters. Long uses both its suite locator and its close-range locator when it localizes an object. The two episodes with no language route contribute zero.

| Episodes | Mean | Median | 95th percentile | Maximum |
| ---: | ---: | ---: | ---: | ---: |
| 10,030 | 2,596,229 | 2,348,171 | 4,560,632 | 6,376,919 |

The mean rounds to **2.60M active parameters per episode**. This counts distinct weights used over the full episode. The complete controller contains 9,908,998 neural parameters.

[Networks called in each episode](../libero_plus/results/active_parameters.csv) · [Counting code](../libero_plus/active_parameters.py)

From `libero_plus/`, run `python active_parameters.py results/active_parameters.csv` to summarize the recorded counts. To compute them from a new evaluation, run `python active_parameters.py runs/native --out runs/report` with the weights used in that evaluation.

## Seeing without a depth sensor

The controller first checks whether the workcell appears displaced. A second observation can establish a corrected working frame. A wrist camera then sees a particular object from a known robot pose. The locator receives the image, target identity and a projection of the expected location. It predicts an image point and a correction to the expected height.

The predicted pixel defines a ray. Intersecting that ray with the estimated horizontal plane gives a position in the working frame. The system can combine up to three views. Predictions with weak evidence remain close to the prior. The implementation includes fixed offsets, confidence thresholds and fallback rules. A nominal location can therefore be enough when a perturbation leaves the object in place.

## Deciding whether to retry

If the approach is risky, the arm can pause approximately 74 mm above its provisional grasp. A wrist network examines three recent frames and predicts a displacement in tool coordinates. The controller rejects corrections below 0.45 confidence. It limits and scales accepted corrections before descending.

The arm closes the fingers and makes a short test lift. An MLP reads object identity, the proposed grasp offset, six finger-opening measurements and the change in wrist position. The controller combines its score with finger opening. A failed test can trigger another look and a second attempt. If the second attempt fails, the program may withdraw. Only the environment decides whether the complete task succeeded.

## How often the controller used feedback

During the full run the robot closed its fingers again after a recovery in **217 episodes**. Of those episodes, **10 ended in success**. A retry can be one step in a longer task. The table counts observed behavior and does not estimate the effect of removing recovery.

| Online decision | Times recorded | Episodes | Episodes ending in success |
| --- | ---: | ---: | ---: |
| Check workcell alignment | 10,028 | 10,028 | 9,484 |
| Estimate a new working frame | 832 | 832 | 701 |
| Fuse wrist observations | 10,995 | 7,228 | 6,745 |
| Estimate object orientation | 5,532 | 4,321 | 4,171 |
| Estimate a close-range grasp correction | 2,485 | 1,913 | 1,617 |
| Estimate mechanism state | 1,103 | 1,103 | 1,043 |
| Locate the compartment | 237 | 237 | 225 |
| Test a grasp | 11,197 | 9,261 | 8,890 |
| Begin grasp recovery | 230 | 220 | 10 |
| Close the fingers again after recovery | 219 | 217 | 10 |
| Withdraw after an unsuccessful grasp | 166 | 166 | 0 |

Each prediction counts once, including estimates rejected by a confidence gate. Motion phases count once on entry. A retry requires a new closure after entering recovery. An episode can contribute to several rows. The last column counts complete tasks, even when several experts act in one episode.

[Per-episode counts](../libero_plus/results/event_counts.csv) · [Aggregates](../libero_plus/results/activity.csv) · [Counting code](../libero_plus/activity.py)

[Control program](../libero_plus/controller/policy.py) · [Neural inference](../libero_plus/controller/predict.py) · [Training](../libero_plus/training/README.md) · [Worked example](TRACE.md)
