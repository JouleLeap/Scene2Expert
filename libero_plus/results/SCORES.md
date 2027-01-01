# LIBERO-Plus results

**9,484 of 10,030 variants succeeded (94.56%).** The pooled score weights each variant equally. Giving equal weight to each of the seven categories yields 94.32%.

## Suites

| Suite | Successes | Episodes | Success rate |
| --- | ---: | ---: | ---: |
| Spatial | 2,347 | 2,402 | 97.71% |
| Object | 2,471 | 2,518 | 98.13% |
| Goal | 2,249 | 2,591 | 86.80% |
| Long | 2,417 | 2,519 | 95.95% |
| **Overall** | **9,484** | **10,030** | **94.56%** |

## Perturbations

| Perturbation | Successes | Episodes | Success rate |
| --- | ---: | ---: | ---: |
| Background Textures | 925 | 1,076 | 85.97% |
| Camera Viewpoints | 1,550 | 1,599 | 96.94% |
| Language Instructions | 1,427 | 1,537 | 92.84% |
| Light Conditions | 1,137 | 1,142 | 99.56% |
| Objects Layout | 1,334 | 1,525 | 87.48% |
| Robot Initial States | 1,543 | 1,550 | 99.55% |
| Sensor Noise | 1,568 | 1,601 | 97.94% |
| **Overall** | **9,484** | **10,030** | **94.56%** |

## Episode records

The [episode file](episodes.csv) uses one-based IDs within each suite. Each row reports the perturbation category, native success (1 or 0), policy steps after settling, the language path and the stop condition. The [protocol](../../docs/PROTOCOL.md) describes the observations, initial state, 600-step allowance and scoring.

The language column records how the adapter interpreted the instruction. An exact match uses 'raw'. A match after normalization uses 'suffix'. A match through the phrase rules uses 'rules'. An unmatched instruction uses 'unrouted'. The stop column records 'environment' for a native success, 'horizon' for a timeout or 'unrouted' for an unmatched instruction.

[Scores by suite and perturbation](suite_category.csv) · [Summary](summary.json) · [Recompute the tables](../INSTALL.md)
